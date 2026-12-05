#!/usr/bin/env python3
"""Build MindCube `raw_qa` + `aug_cgmap_in` prompt JSONLs from the raw tinybench,
using the OFFICIAL MindCube data-generation modules (faithful to the paper).

The ground-truth cognitive map is generated deterministically from each record's
`meta_info` (category-specific layouts). Requires a local clone of the official repo:

    git clone https://github.com/mll-lab-nu/MindCube.git <official_dir>

Outputs (consumed by the spatial_reasoning env + the run_* drivers):
    <out_dir>/MindCube_tinybench_raw_qa.jsonl       (id, question, images, gt_answer, input_prompt, grounded_cogmap=None)
    <out_dir>/MindCube_tinybench_aug_cgmap_in.jsonl  (+ grounded_cogmap str, grounded_cogmap_description)

Example (both invocation forms work; paths default via the path resolver when omitted):
    python -m alphaapollo.data_preprocess.prepare_mindcube \
        --official_dir /path/to/MindCube \
        --raw <data_root>/data/raw/MindCube_tinybench.jsonl \
        --out_dir <data_root>/data/prompts/general
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import TypedDict

from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_record_fields


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


MAX_PIXELS = 480 * 480
DATA_SOURCE = "mindcube"


def mindcube_setting(item_id: str) -> str:
    """The setting a MindCube item is reported under, as the official evaluator assigns it
    (``src/evaluation/core/extractors.py:get_setting_from_id``, same order of checks).

    The raw record's own ``category`` is a list of multi-axis tags such as
    ``["perpendicular", "O-O", "meanwhile", "self"]``, not a setting; it is kept as
    ``category_tags``."""
    item_id = str(item_id or "").lower()
    for setting in ("around", "rotation", "translation", "among"):
        if setting in item_id:
            return setting
    return "other"


class EnvKwargs(TypedDict):
    """The env-ready payload emitted by :func:`build_env_kwargs`.

    This is the exact contract consumed by the spatial_reasoning dataset loader
    (``alphaapollo/core/environments/spatial_reasoning/utils/dataset_loader.py``)
    and, downstream, by ``SpatialReasoningEnv.reset``. Keys are identical for both
    conditions; only ``question`` and ``cognitive_map`` differ (raw_qa: no map;
    aug_cgmap_in: the given map in the prompt and in ``cognitive_map``).
    """

    question: str
    images: list[dict]
    ground_truth: str
    data_source: str
    id: str
    category: str
    original_question: str
    cognitive_map: str | None


def build_env_kwargs(
    rec: dict, input_prompt: str, cognitive_map: str | None, image_root: str, *, category: str, original_question: str
) -> EnvKwargs:
    """Build the env-ready payload consumed by ``SpatialReasoningEnv.reset``.

    ``question`` carries one
    ``<image>`` placeholder per image; ``images`` are absolute paths the env/agent can
    open directly.

    Args:
        rec: A raw MindCube record; must provide ``images`` (a list of relative or
            absolute image paths), ``gt_answer`` (the ground-truth answer), and ``id``.
        input_prompt: The rendered prompt text for this condition (raw_qa or
            aug_cgmap_in); the ``<image>`` placeholders are prepended to it.
        cognitive_map: The grounded cognitive map string for aug_cgmap_in, or ``None``
            for raw_qa (no map in the env payload).
        image_root: Root directory prepended to relative image paths so the emitted
            ``images`` entries are absolute.
        category: The reporting setting (:func:`mindcube_setting`).
        original_question: The raw_qa prompt. An image-only answer (the router's image
            route and the Reasoner's VLM fallback) uses it in both conditions, so that
            answer has exactly the raw_qa baseline input.

    Returns:
        An :class:`EnvKwargs` dict with these keys (the payload contract):

        - ``question`` (str): ``input_prompt`` prefixed by one ``"<image>\\n"``
          placeholder per image.
        - ``images`` (list[dict]): one dict per image with keys
          ``{"type", "image", "max_pixels"}``; ``image`` is an absolute path.
        - ``ground_truth`` (str): ``rec["gt_answer"]``.
        - ``data_source`` (str): the constant ``"mindcube"`` (``DATA_SOURCE``).
        - ``id`` (str): ``rec["id"]``.
        - ``category`` (str): the setting the item is reported under.
        - ``original_question`` (str): the raw_qa prompt, without image placeholders.
        - ``cognitive_map`` (str | None): ``None`` for raw_qa, the given map for
          aug_cgmap_in.
        - ``judge`` / ``judge_target``: the ``choice`` judge and the ground-truth option.
    """
    img_paths = [p if os.path.isabs(p) else os.path.abspath(os.path.join(image_root, p)) for p in rec["images"]]
    images = [{"type": "image", "image": p, "max_pixels": MAX_PIXELS} for p in img_paths]
    question = ("<image>\n" * len(images)) + input_prompt
    return {
        "question": question,
        "images": images,
        "ground_truth": rec["gt_answer"],
        "data_source": DATA_SOURCE,
        "id": rec["id"],
        "category": category,
        "original_question": original_question,
        "cognitive_map": cognitive_map,
        **judge_record_fields("choice", {"answer": str(rec["gt_answer"])}, question),
    }


def prepare_data(*, official_dir: str, raw: str, image_root: str, out_dir: str) -> dict:
    """Build the MindCube raw_qa + aug_cgmap_in prompt JSONLs and return their counts.

    Public, importable entry point: callable from a Python session without
    argparse. Performs the full build — inserts the official MindCube clone on
    ``sys.path``, imports its CogMap generator + prompt templates, bakes the env-ready
    payload via :func:`build_env_kwargs`, and writes the two condition JSONLs under
    ``out_dir``.

    Args:
        official_dir: Local clone of github.com/mll-lab-nu/MindCube (provides
            ``src/scaffold_curation`` + ``src/prompt_generation``); inserted on
            ``sys.path`` so its modules import (operator-supplied trusted local path).
        raw: Path to the raw ``MindCube_tinybench.jsonl`` input.
        image_root: Root dir prepended to relative image paths when baking
            ``env_kwargs.images`` so emitted image paths are absolute.
        out_dir: Output directory for the two condition JSONLs.

    Returns:
        A summary dict: ``{"raw_qa": n, "aug_cgmap_in": n, "cogmap_failures": k,
        "out_dir": out_dir}``.
    """
    sys.path.insert(0, official_dir)
    from src.prompt_generation.templates import AugCGMapInTemplate, RawQATemplate
    from src.scaffold_curation.cogmap.generators import CogMapGenerator

    os.makedirs(out_dir, exist_ok=True)
    rows = load_jsonl(raw)
    print(f"loaded {len(rows)} raw items from {raw}")

    cog = CogMapGenerator(format_type="full", suppress_warnings=True)
    raw_tmpl, aug_tmpl = RawQATemplate(), AugCGMapInTemplate()

    raw_out, aug_out, fail = [], [], []
    by_cat = collections.Counter()
    for r in rows:
        setting = mindcube_setting(r["id"])
        by_cat[setting] += 1
        item = dict(r)
        item.setdefault("answer", r.get("gt_answer", ""))
        item = cog.add_cogmap_to_item(item)  # adds grounded_cogmap + _description
        cogmap = item.get("grounded_cogmap")
        if not cogmap:
            fail.append(r["id"])
            continue
        base = {
            "id": r["id"],
            "question": r["question"],
            "images": r["images"],
            "gt_answer": r["gt_answer"],
            "category": setting,
            "category_tags": r.get("category"),
            "type": r.get("type"),
        }
        raw_prompt = raw_tmpl.generate_prompt(item)
        aug_prompt = aug_tmpl.generate_prompt(item)
        # raw_qa: no map in the env payload; aug_cgmap_in: the GIVEN annotated map.
        env = {"category": setting, "original_question": raw_prompt}
        raw_out.append(
            {
                **base,
                "input_prompt": raw_prompt,
                "grounded_cogmap": None,
                "env_kwargs": build_env_kwargs(r, raw_prompt, None, image_root, **env),
            }
        )
        aug_out.append(
            {
                **base,
                "input_prompt": aug_prompt,
                "grounded_cogmap": cogmap,
                "grounded_cogmap_description": item.get("grounded_cogmap_description"),
                "env_kwargs": build_env_kwargs(r, aug_prompt, cogmap, image_root, **env),
            }
        )

    if fail:
        sample = ", ".join(str(x) for x in fail[:5])
        suffix = "..." if len(fail) > 5 else ""
        raise RuntimeError(
            "CogMapGenerator did not produce grounded_cogmap for "
            f"{len(fail)} item(s): {sample}{suffix}. "
            "Refusing to write aug_cgmap_in rows without the GIVEN map."
        )

    for name, data in [("raw_qa", raw_out), ("aug_cgmap_in", aug_out)]:
        path = os.path.join(out_dir, f"MindCube_tinybench_{name}.jsonl")
        with open(path, "w") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} -> {path}")
    print(f"category counts: {dict(by_cat)} | cogmap failures: {len(fail)}")
    return {"raw_qa": len(raw_out), "aug_cgmap_in": len(aug_out), "cogmap_failures": len(fail), "out_dir": out_dir}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--official_dir",
        default=None,
        help="local clone of github.com/mll-lab-nu/MindCube (provides src/scaffold_curation + src/prompt_generation)",
    )
    ap.add_argument("--raw", default=None)
    ap.add_argument(
        "--image_root", default=None, help="root dir prepended to relative image paths when baking env_kwargs.images"
    )
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    from alphaapollo.core.environments.spatial_reasoning.utils.path_resolver import data_root, prompt_dir
    from alphaapollo.core.environments.spatial_reasoning.utils.path_resolver import image_root as resolve_image_root

    official_dir = args.official_dir or os.path.join(data_root(), "mindcube_official")
    raw = args.raw or os.path.join(data_root(), "data", "raw", "MindCube_tinybench.jsonl")
    image_root = args.image_root or resolve_image_root()
    out_dir = args.out_dir or prompt_dir()
    return prepare_data(official_dir=official_dir, raw=raw, image_root=image_root, out_dir=out_dir)


if __name__ == "__main__":
    main()
