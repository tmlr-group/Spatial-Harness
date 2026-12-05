"""Frozen query contract: the parsed question a perception run used, with input lineage.

Full perception writes one row per item (``<output>/query_contracts.jsonl``). The lineage
hashes bind a row to the original question and images it was parsed from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any

from alphaapollo.core.environments.spatial_reasoning.perception.text_parse import (
    ParsedQuery,
    parsed_query_to_dict,
)

QUERY_CONTRACT_SCHEMA = "spatial-harness-query-contract-v2"
QUERY_CONTRACT_PRODUCER_SEMANTICS = "text-pose-omitted-displacement-zero-v1"


def provenance() -> dict[str, str]:
    """Semantic compatibility, independent of a consumer's source revision."""
    return {"schema_version": QUERY_CONTRACT_SCHEMA, "producer_semantics": QUERY_CONTRACT_PRODUCER_SEMANTICS}


def config_sha256(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def task_contract(parsed: ParsedQuery, *, n_images: int) -> dict[str, Any]:
    return {
        "n_images": int(n_images),
        "query": parsed.query,
        "choices": list(parsed.choices),
        "entities": list(parsed.entities),
        "detect_aliases": dict(parsed.detect_aliases),
        "query_operator": parsed.query_operator,
        "required_info": list(parsed.required_info),
        "viewpoint_anchor": parsed.viewpoint_anchor,
    }


def text_scene_contract(parsed: ParsedQuery) -> dict[str, Any]:
    return {
        "text_relations": [asdict(relation) for relation in parsed.text_relations],
        "camera_poses": [dict(pose) for pose in parsed.camera_poses],
        "camera_pattern": parsed.camera_pattern,
    }


def original_images(problem: dict) -> list[str]:
    return [img["image"] for img in (problem.get("images") or []) if isinstance(img, dict) and img.get("image")]


def lineage(problem: dict, parsed: ParsedQuery) -> dict[str, Any]:
    """Hashes binding a parsed query to the original question and images (their records and,
    in order, their bytes: new pixels at the same path are other inputs)."""
    images = original_images(problem)
    return {
        "task_contract_sha256": config_sha256(task_contract(parsed, n_images=len(images))),
        "text_scene_receipt_sha256": config_sha256(text_scene_contract(parsed)),
        "original_question_sha256": config_sha256(problem.get("question")),
        "original_images_sha256": config_sha256(problem.get("images")),
        "original_image_bytes_sha256": config_sha256(
            [hashlib.sha256(open(path, "rb").read()).hexdigest() for path in images]
        ),
        "original_image_count": len(images),
    }


def contract_row(problem: dict, parsed: ParsedQuery | None) -> dict[str, Any]:
    """One output row; an item whose parse failed keeps an explicit null contract."""
    row = {
        **provenance(),
        "id": str(problem.get("id") or ""),
        "query_contract": parsed_query_to_dict(parsed) if parsed is not None else None,
    }
    if parsed is not None:
        row.update(lineage(problem, parsed))
    return row


__all__ = [
    "QUERY_CONTRACT_PRODUCER_SEMANTICS",
    "QUERY_CONTRACT_SCHEMA",
    "config_sha256",
    "contract_row",
    "lineage",
    "original_images",
    "provenance",
    "task_contract",
    "text_scene_contract",
]
