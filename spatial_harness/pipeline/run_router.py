"""Capability router over a run_perceiver JSONL — the perceiver→reasoner routing step.

``route_query`` checks the parsed ``required_info``; a map route also needs a
map the engine can load, every query entity on the map and the camera poses the answer
depends on. Items routed "img" get the pristine question back (no map, ``cognitive_map``
None) and are answered from the original images by the independent VLM; items routed "map"
pass through unchanged. A continuous metric scene keeps the Perceiver's metric route. Full
calls :func:`run_router` once per case, between perception and the Reasoner
(``spatial_harness/common/perception.py``); there is no command line here.

A question with no extracted requirements keeps the map route (the default of
``route_query``); the checks on the map itself still apply.
"""

from __future__ import annotations

import json
from collections import Counter

from alphaapollo.core.environments.spatial_reasoning.perception.router import (
    route_query,
    RouteDecision,
)
from alphaapollo.core.environments.spatial_reasoning.utils.dataset_loader import (
    load_spatial_problems,
)


def _load_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _record_ids(rows: list[dict], *, label: str, nested: bool = False) -> list[str | int]:
    ids: list[str | int] = []
    seen: set[str | int] = set()
    for index, row in enumerate(rows):
        payload = row.get("env_kwargs") if nested else row
        if not isinstance(payload, dict):
            raise ValueError(f"{label} row {index} has no env_kwargs object")
        rid = payload.get("id")
        if not isinstance(rid, (str, int)) or isinstance(rid, bool):
            raise ValueError(f"{label} row {index} has invalid id {rid!r}")
        if rid in seen:
            raise ValueError(f"{label} contains duplicate id {rid!r}")
        seen.add(rid)
        ids.append(rid)
    return ids


def _validate_alignment(perceiver_ids: list[str | int], subset_ids: list[str | int]) -> None:
    if perceiver_ids == subset_ids:
        return
    mismatch = next(
        (index for index, pair in enumerate(zip(perceiver_ids, subset_ids)) if pair[0] != pair[1]),
        min(len(perceiver_ids), len(subset_ids)),
    )
    perc_id = perceiver_ids[mismatch] if mismatch < len(perceiver_ids) else "<missing>"
    subset_id = subset_ids[mismatch] if mismatch < len(subset_ids) else "<missing>"
    raise ValueError(
        "perceiver/subset ID sequence mismatch at index "
        f"{mismatch}: perceiver={perc_id!r}, subset={subset_id!r}; "
        f"lengths={len(perceiver_ids)}/{len(subset_ids)}"
    )


def _missing_pose_requirements(cmap: dict, capabilities: tuple[str, ...]) -> list[dict]:
    """Conservatively require supported view poses for pose-dependent answers.

    Contracts do not identify every camera used by a transformation, so all
    supplied views must support the requested operation. This is independent
    of labels, dataset categories, option text, and the scored ground truth.
    """
    from alphaapollo.core.environments.spatial_reasoning.worldstate import view_pose_known

    capabilities = set(capabilities)
    need_heading = bool(
        capabilities & {"camera_motion", "perspective_transform", "directional_visibility", "metric_geometry"}
    )
    need_position = need_heading or "distance_order" in capabilities
    if not need_position:
        return []
    views = list(cmap.get("views") or [])
    minimum_views = 2 if "camera_motion" in capabilities else (1 if need_heading else 0)
    if len(views) < minimum_views:
        return [{"view": None, "components": ["required_view_pose_absent"]}]
    missing = []
    for view in views:
        known = view_pose_known(view)
        components = [
            name
            for name, ok, needed in zip(("x", "y", "facing"), known, (need_position, need_position, need_heading))
            if needed and not ok
        ]
        if components:
            missing.append({"view": view.get("name"), "components": components})
    return missing


def _engine_map_problem(cmap) -> str | None:
    """Why the Reasoner engine cannot load ``cmap`` (its reset would fail), or None."""
    from alphaapollo.core.environments.spatial_reasoning.reasoner.env import SpatialReasoningEnv

    _, reason = SpatialReasoningEnv._normalize_cognitive_map(cmap)
    return reason


def _check_metric_record(rec: dict, source: dict) -> None:
    """A continuous metric scene is routed by the Perceiver itself; it must be intact."""
    env = rec["env_kwargs"]
    if not isinstance(env.get("metric_scene"), dict) or not env["metric_scene"]:
        raise ValueError("Continuous metric perception produced no scene")
    for field in ("images", "perception_images", "visual_references"):
        if env.get(field) != source.get(field):
            raise ValueError(f"Continuous metric perception changed {field}")


def _map_route(rec: dict) -> RouteDecision:
    """The route for a BEV map: the capability contract, then the map's own evidence."""
    from alphaapollo.core.environments.spatial_reasoning.perception.semantic_evidence import missing_query_entities

    dbg = rec.get("perceiver_debug") or {}
    d = route_query(dbg.get("required_info"))
    if not d.use_perceiver:
        return d
    cmap = rec["env_kwargs"].get("cognitive_map")
    if isinstance(cmap, str):
        cmap = json.loads(cmap)
    problem = _engine_map_problem(cmap)
    dbg["map_engine_check"] = {"usable": problem is None, "reason": problem}
    if problem is not None:
        return RouteDecision(False, "evidence", f"map cannot drive the engine: {problem}", d.required_capabilities)
    contract = dbg.get("query_contract") or {}
    missing = missing_query_entities(contract.get("entities") or [], cmap)
    dbg["map_entity_coverage"] = {"missing": missing, "complete": not missing}
    if missing:
        return RouteDecision(
            False, "evidence", "query entities missing from map: " + ", ".join(missing), d.required_capabilities
        )
    missing_pose = _missing_pose_requirements(cmap, d.required_capabilities)
    dbg["map_pose_coverage"] = {"missing": missing_pose, "complete": not missing_pose}
    if missing_pose:
        return RouteDecision(
            False, "evidence", "required camera pose components are unmeasured", d.required_capabilities
        )
    return d


def run_router(*, perc: str, subset: str, out: str) -> dict:
    """Apply the deterministic router and write reasoner-ready JSONL.

    The subset supplies the pristine ``original_question`` on both routes; an ``img`` item
    is answered from it. Explicit source provenance takes priority over source question
    text. Exact ID/order parity is mandatory so an ``img`` decision can never silently
    retain a map-injected question.
    """
    subset_rows = load_spatial_problems(subset)
    source_rows = _load_jsonl(subset)
    perceiver_rows = _load_jsonl(perc)
    subset_ids = _record_ids(subset_rows, label="subset")
    perceiver_ids = _record_ids(perceiver_rows, label="perceiver", nested=True)
    _validate_alignment(perceiver_ids, subset_ids)
    sources = {row["id"]: row for row in subset_rows}
    pristine = {}
    for raw in source_rows:
        source = raw.get("env_kwargs") if isinstance(raw.get("env_kwargs"), dict) else raw
        pristine[source["id"]] = (
            raw.get("original_question")
            or source.get("original_question")
            or source.get("question")
            or source.get("input_prompt")
            or ""
        )

    stats = Counter()
    reasons = Counter()
    rows_out = []
    for rec in perceiver_rows:
        ek = rec["env_kwargs"]
        rid = ek.get("id")
        original_question = pristine[rid]
        for value in (rec.get("original_question"), ek.get("original_question")):
            if value is not None and value != original_question:
                raise ValueError(f"{rid!r}: conflicting pristine-question provenance")
        rec["original_question"] = original_question
        rec.setdefault("perceiver_debug", {})
        prior = rec["perceiver_debug"].get("route") or {}
        if sources[rid].get("metric_scene") or prior.get("layer") == "metric_scene":
            if prior.get("layer") != "metric_scene" or prior.get("use_perceiver") is not True:
                raise ValueError("Continuous metric perception lost its native route")
            _check_metric_record(rec, sources[rid])
            d = RouteDecision(True, "metric_scene", prior["reason"], tuple(prior.get("required_capabilities") or ()))
        else:
            d = _map_route(rec)
        route = "map" if d.use_perceiver else "img"
        stats[f"{route}/{d.layer}"] += 1
        reasons[d.reason.split("'")[0].strip()[:60]] += 1
        rec["perceiver_debug"]["route"] = d.as_dict()
        if not d.use_perceiver:
            # The independent VLM answers from the original images and question.
            ek.update(question=original_question, cognitive_map=None, metric_scene=None)
        rows_out.append(rec)

    with open(out, "w", encoding="utf-8") as f:
        for rec in rows_out:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    report = {"n": len(rows_out), "routes": dict(stats), "top_reasons": reasons.most_common(8)}
    stats_path = (out[: -len(".jsonl")] if out.endswith(".jsonl") else out) + "_route_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
