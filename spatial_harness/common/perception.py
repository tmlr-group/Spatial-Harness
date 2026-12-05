"""Run perception on one prepared item and route it for the Reasoner."""

import json
from pathlib import Path
from .tool_integrity import assert_tool_integrity


def validate_profile(problem):
    if problem.get("metric_scene"):
        if (
            not problem.get("visual_references")
            or len(problem.get("perception_images") or problem.get("images") or []) != 1
        ):
            raise ValueError("Continuous metric perception requires one image and explicit region references")


def perceive(config, case, problem, *, routed, query_contract_out, **backend):
    """Write the routed record to ``routed``: the perceived map, or the image-only fallback."""
    from spatial_harness.pipeline import run_perceiver, run_router

    case = Path(case)
    validate_profile(problem)
    run_perceiver.run_perceiver(
        data_path=str(case / "input.jsonl"),
        out=str(case / "perceiver.jsonl"),
        max_workers=1,
        temperature=0,
        max_tokens=1024,
        enable_thinking="false",
        endpoints=config["tool_endpoints"],
        query_contract_out=query_contract_out,
        **backend,
    )
    from alphaapollo.utils.json_extract import UNREADABLE_REPLIES
    from alphaapollo.core.environments.spatial_reasoning.perception.vision import INVALID_BOXES

    if UNREADABLE_REPLIES:  # perception replies read as empty (their defaults applied)
        (case / "unreadable_replies.json").write_text(json.dumps(UNREADABLE_REPLIES, ensure_ascii=False, indent=1))
    if INVALID_BOXES:  # detector boxes dropped before measurement
        (case / "invalid_boxes.json").write_text(json.dumps(INVALID_BOXES, ensure_ascii=False, indent=1))
    assert_tool_integrity(json.loads((case / "perceiver.jsonl").read_text()))
    run_router.run_router(perc=str(case / "perceiver.jsonl"), subset=str(case / "input.jsonl"), out=str(routed))
