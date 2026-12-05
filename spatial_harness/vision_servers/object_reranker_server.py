"""Standalone Qwen3 object-label reranker MCP server.

Runs standalone on a GPU host for the Spatial Harness Perceiver. Exposes a
single MCP tool ``match_object_semantics`` backed by ``Qwen/Qwen3-Reranker-0.6B``.

Accepts raw inputs (plain query and candidate label lists) and
returns ``{schema_version, model_id, assignment, matches, scores}`` plus a ``score`` field
(1 on success, 0 on error) so the perceiver treats the result as valid.

A FastMCP server registered with an ``@mcp.tool`` decorator and served over
``transport="http"`` on ``/mcp``.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from fastmcp import FastMCP
from scipy.optimize import linear_sum_assignment  # required: one-to-one label matching

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("object_reranker_server")


DEFAULT_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_INSTRUCTION = (
    "Decide whether the query object label and the candidate object label "
    "refer to the same physical object category in an indoor scene. Match "
    "synonyms, plurals, abbreviations, and component spans inside compound "
    "labels. Reject different object types and conflicting attributes."
)

# Official Qwen3-Reranker prompt scaffolding. The model ships a custom
# chat_template.jinja that, under current transformers, drops the pre-formatted
# <Query>/<Document> content when routed through apply_chat_template (which makes
# every pair score identically). Build the raw prompt string directly, per the
# official Qwen3-Reranker usage, so the model actually conditions on the inputs.
RERANK_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Output contract, plus a top-level ``score`` field
# (1 on success, 0 on error) so the perceiver treats the result as valid.
MATCH_OBJECT_SEMANTICS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "schema_version": {"type": "string"},
        "model_id": {"type": "string"},
        "assignment": {"type": "string"},
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "candidate": {"type": "string"},
                    "candidate_span": {"type": "string"},
                    "score": {"type": "number"},
                    "matched": {"type": "boolean"},
                },
                "required": [
                    "query",
                    "candidate",
                    "candidate_span",
                    "score",
                    "matched",
                ],
                "additionalProperties": False,
            },
        },
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "candidate": {"type": "string"},
                    "candidate_span": {"type": "string"},
                    "score": {"type": "number"},
                },
                "required": ["query", "candidate", "candidate_span", "score"],
                "additionalProperties": False,
            },
        },
        "score": {"type": "integer"},
        "error": {"type": "string"},
    },
    "required": [
        "schema_version",
        "model_id",
        "assignment",
        "matches",
        "scores",
        "score",
    ],
    "additionalProperties": False,
}


def _normalize_space(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def _candidate_spans(candidate: str, *, split_compounds: bool) -> List[str]:
    text = _normalize_space(candidate)
    if not split_compounds:
        return [text]
    spans = [text]
    for part in re.split(r"\b(?:and|or)\b|[,/;+]", text, flags=re.IGNORECASE):
        span = _normalize_space(part)
        if span and span not in spans:
            spans.append(span)
    return spans


def _softmax_yes(logits: Any) -> List[float]:
    probs = logits.softmax(dim=-1)[:, 0]
    return [float(v) for v in probs.detach().cpu().tolist()]


@dataclass
class ObjectReranker:
    model_id: str = DEFAULT_MODEL_ID
    device: str = "cuda:0"
    dtype: str = "float16"

    _tokenizer: Any = None
    _model: Any = None
    _torch: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        logger.info("loading object reranker %s on %s", self.model_id, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._tokenizer.padding_side = "left"
        self._tokenizer.pad_token = self._tokenizer.eos_token
        torch_dtype = getattr(torch, self.dtype)
        if self.device == "cpu" or not torch.cuda.is_available():
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id).eval()
        else:
            self._model = (
                AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    torch_dtype=torch_dtype,
                )
                .to(self.device)
                .eval()
            )
        logger.info("object reranker loaded on %s", self.device)

    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        instruction: str,
        max_length: int,
    ) -> List[float]:
        if self._model is None or self._tokenizer is None or self._torch is None:
            raise RuntimeError("ObjectReranker.score_pairs called before load()")
        if not pairs:
            return []

        tokenizer = self._tokenizer
        torch = self._torch
        true_token = tokenizer("yes", add_special_tokens=False).input_ids[0]
        false_token = tokenizer("no", add_special_tokens=False).input_ids[0]
        prefix_tokens = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
        suffix_tokens = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
        budget = max(1, max_length - len(prefix_tokens) - len(suffix_tokens))

        prompts = []
        for query, candidate in pairs:
            body = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {candidate}"
            body_tokens = tokenizer.encode(body, add_special_tokens=False)
            prompts.append(prefix_tokens + body_tokens[:budget] + suffix_tokens)

        batch = tokenizer.pad(
            {"input_ids": prompts},
            padding=True,
            return_tensors="pt",
        )
        batch = {key: value.to(self._model.device) for key, value in batch.items()}
        with torch.no_grad():
            logits = self._model(**batch).logits[:, -1, [true_token, false_token]]
        return _softmax_yes(logits.float())


def _build_pair_grid(
    queries: Sequence[str],
    candidates: Sequence[str],
    *,
    split_compounds: bool,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    rows: List[Dict[str, Any]] = []
    pairs: List[Tuple[str, str]] = []
    for query_idx, query_raw in enumerate(queries):
        query = _normalize_space(query_raw)
        for cand_idx, cand_raw in enumerate(candidates):
            candidate = _normalize_space(cand_raw)
            for span in _candidate_spans(candidate, split_compounds=split_compounds):
                rows.append(
                    {
                        "query_idx": query_idx,
                        "candidate_idx": cand_idx,
                        "query": query,
                        "candidate": candidate,
                        "candidate_span": span,
                    }
                )
                pairs.append((query, span))
    return rows, pairs


def _best_by_pair(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for row in rows:
        key = (int(row["query_idx"]), int(row["candidate_idx"]))
        prev = best.get(key)
        if prev is None or float(row["score"]) > float(prev["score"]):
            best[key] = dict(row)
    return list(best.values())


def _best_per_query(
    rows: Sequence[Dict[str, Any]],
    *,
    min_score: float,
) -> List[Dict[str, Any]]:
    best: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        qidx = int(row["query_idx"])
        prev = best.get(qidx)
        if prev is None or float(row["score"]) > float(prev["score"]):
            best[qidx] = dict(row)
    return [_match_payload(row, min_score=min_score) for _qidx, row in sorted(best.items())]


def _one_to_one(
    rows: Sequence[Dict[str, Any]],
    *,
    query_count: int,
    candidate_count: int,
    min_score: float,
) -> List[Dict[str, Any]]:
    best_pairs = _best_by_pair(rows)
    if query_count == 0 or candidate_count == 0:
        return []
    matrix = np.full((query_count, candidate_count), -1.0, dtype=float)
    by_pair: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for row in best_pairs:
        qidx = int(row["query_idx"])
        cidx = int(row["candidate_idx"])
        matrix[qidx, cidx] = float(row["score"])
        by_pair[(qidx, cidx)] = row
    # An assignment failure is a tool failure (the caller reports it); it never falls back
    # to a different matching algorithm.
    query_indices, candidate_indices = linear_sum_assignment(-matrix)
    chosen = [
        by_pair[(int(qidx), int(cidx))]
        for qidx, cidx in zip(query_indices, candidate_indices)
        if matrix[int(qidx), int(cidx)] >= 0.0
    ]
    chosen.sort(key=lambda row: (int(row["query_idx"]), int(row["candidate_idx"])))
    return [_match_payload(row, min_score=min_score) for row in chosen]


def _match_payload(row: Dict[str, Any], *, min_score: float) -> Dict[str, Any]:
    score = float(row["score"])
    return {
        "query": row["query"],
        "candidate": row["candidate"],
        "candidate_span": row["candidate_span"],
        "score": round(score, 6),
        "matched": bool(score >= min_score),
    }


def _score_payload(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": row["query"],
        "candidate": row["candidate"],
        "candidate_span": row["candidate_span"],
        "score": round(float(row["score"]), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--port", type=int, default=19204)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    args = ap.parse_args()

    reranker = ObjectReranker(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
    )
    reranker.load()

    mcp = FastMCP("object-reranker-backend")

    @mcp.tool(
        name="match_object_semantics",
        description=(
            "Semantic object-label matcher backed by a Qwen3 reranker. "
            "Compares object text only; never reads positions or images."
        ),
        output_schema=MATCH_OBJECT_SEMANTICS_OUTPUT_SCHEMA,
    )
    def match_object_semantics(
        queries: list[str],
        candidates: list[str],
        min_score: float = 0.5,
        assignment: str = "best_per_query",
        split_compounds: bool = True,
        instruction: str = DEFAULT_INSTRUCTION,
        max_length: int = 1024,
        return_all_scores: bool = False,
    ) -> dict:
        try:
            rows, pairs = _build_pair_grid(
                queries,
                candidates,
                split_compounds=bool(split_compounds),
            )
            scores = reranker.score_pairs(
                pairs,
                instruction=instruction or DEFAULT_INSTRUCTION,
                max_length=int(max_length),
            )
            for row, score in zip(rows, scores):
                row["score"] = float(score)

            best_pairs = _best_by_pair(rows)
            if assignment == "all_pairs":
                matches = [
                    _match_payload(row, min_score=float(min_score))
                    for row in sorted(
                        best_pairs,
                        key=lambda r: (int(r["query_idx"]), -float(r["score"])),
                    )
                ]
            elif assignment == "one_to_one":
                matches = _one_to_one(
                    rows,
                    query_count=len(queries),
                    candidate_count=len(candidates),
                    min_score=float(min_score),
                )
            else:
                assignment = "best_per_query"
                matches = _best_per_query(rows, min_score=float(min_score))

            score_rows = rows if return_all_scores else best_pairs
            score_rows = sorted(score_rows, key=lambda r: float(r["score"]), reverse=True)
            return {
                "schema_version": "object_semantic_matcher.v1",
                "model_id": reranker.model_id,
                "assignment": assignment,
                "matches": matches,
                "scores": [_score_payload(row) for row in score_rows],
                "score": 1,
            }
        except Exception as exc:
            logger.exception("match_object_semantics failed")
            safe_assignment = (
                assignment if assignment in ("best_per_query", "one_to_one", "all_pairs") else "best_per_query"
            )
            return {
                "schema_version": "object_semantic_matcher.v1",
                "model_id": reranker.model_id,
                "assignment": safe_assignment,
                "matches": [],
                "scores": [],
                "error": f"{type(exc).__name__}: {exc}",
                "score": 0,
            }

    logger.info("serving match_object_semantics on http://%s:%s/mcp", args.host, args.port)
    mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
