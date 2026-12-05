"""Perceiver pass — route, build, and emit one final JSONL.

For each problem, the text channel first extracts the required spatial capabilities. A
deterministic table decides whether the current perceiver can preserve them end to end. Unsupported
questions bypass the visual tools and retain the original image input. Supported questions run the
image-parser tools, build a frame-anchored WorldState, and compile it to BEV (or, for a continuous
metric scene, measure the supplied regions). Every output row includes the capability decision
under ``route``; fallback rows have ``cognitive_map=None``. Every tool and VLM call is recorded
under ``perceiver_debug.tool_trace``.

``query_contract_out`` writes the parsed query of every item.

There is no command line here: the Full entry calls :func:`run_perceiver`
once per case (``spatial_harness/common/perception.py``). It needs the five image-tool
services and a multimodal VLM endpoint.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

_IMAGE_TAG_RE = re.compile(r"<image>\s*", re.IGNORECASE)


def build_toolgroup(endpoints: dict, vlm=None):
    """Perceiver-side ToolGroup: image-parser vision tools + LLM-backed text-extraction tools.

    No MuJoCo engine here (that's the reasoner side). Passing ``vlm`` registers the
    ``extract_entities`` + ``extract_relations`` tools that the text-parse step calls.
    """
    from alphaapollo.core.tools import SpatialReasoningToolGroup

    image_parser_cfg = {"enabled": True, "endpoints": endpoints}
    return SpatialReasoningToolGroup(
        enable_mujoco=False,
        tool_config={"enable_image_parser_tools": True, "image_parser_tools": image_parser_cfg},
        text_extract_llm=vlm,
    )


def _question_text(problem: dict) -> str:
    return _IMAGE_TAG_RE.sub("", problem.get("question") or "").strip()


def _image_paths(problem: dict) -> list[str]:
    images = problem.get("perception_images") or problem.get("images") or []
    return [img["image"] for img in images if isinstance(img, dict) and img.get("image")]


_MAP_LABELS = {0.0: "right", 90.0: "up", 180.0: "left", 270.0: "down"}

_MAP_FORMAT_BLOCK = """[Cognitive Map Format]
We provide you a 2D grid map of the scene that is related to the question you should answer. Below is the description of the map:
- The map uses a 10x10 grid where [0,0] is at the top-left corner and [9,9] is at the bottom-right corner
- The map is shown in the bird's view
- Directions are defined as:
  * up = towards the top of the grid (decreasing y-value)
  * right = towards the right of the grid (increasing x-value)
  * down = towards the bottom of the grid (increasing y-value)
  * left = towards the left of the grid (decreasing x-value)
- "objects" lists all important items in the scene with their positions
- "facing" indicates which direction an object is oriented towards (when applicable)
- "views" represents the different camera viewpoints in the scene
- Camera "facing" is an absolute heading. Initialize set_camera with the reference view's position and facing exactly as supplied, preserving continuous angles. A question's left/right turn by an angle is relative to that reference heading: initialize the reference pose, then apply rotate_left(angle) or rotate_right(angle) once. Never substitute the turn angle for the absolute facing. Moving to a marked position alone does not change heading unless the question specifies a change.
- Direction terms relative to a viewpoint: "X is behind Y" means X is FARTHER than Y along that viewpoint's facing direction (lateral offset is allowed, exact alignment is NOT required); "in front of" means nearer along the facing direction. "X to the left/right of Y" is X on the viewpoint's own left/right side of Y, set by the viewpoint's facing: facing up -> right = larger-x, left = smaller-x; facing right -> right = larger-y, left = smaller-y; facing down -> right = smaller-x, left = larger-x; facing left -> right = smaller-y, left = larger-y.

Below is the cognitive map of the scene related to the question. Please use it to reason and answer the question.
"""

_MAP_TASK_NOTE = " Also, we provide you a cognitive map that shows the general layout for the scene. Please use the cognitive map to reason and answer the question."


def _facing_label(f):
    if f is None:
        return None
    if isinstance(f, str):
        return f
    return _MAP_LABELS.get(round(float(f) / 90.0) * 90.0 % 360.0)


def _format_map_for_prompt(cm: dict) -> str:
    objs = []
    for o in cm.get("objects") or []:
        e = {"name": o.get("name"), "position": list(o.get("position") or [])}
        lab = _facing_label(o.get("facing"))
        if lab:
            e["facing"] = lab
        objs.append(json.dumps(e, ensure_ascii=False))
    from alphaapollo.core.environments.spatial_reasoning.worldstate import view_pose_known, coerce_facing_degrees

    views = []
    for v in cm.get("views") or []:
        x_known, y_known, facing_known = view_pose_known(v)
        position = list(v.get("position") or [])
        for axis, known in enumerate((x_known, y_known)):
            if not known and axis < len(position):
                position[axis] = None
        entry = {
            "name": v.get("name"),
            "position": position,
            "facing": _MAP_LABELS.get(
                coerce_facing_degrees(v.get("facing", "up")), coerce_facing_degrees(v.get("facing", "up"))
            )
            if facing_known
            else None,
        }
        if not all((x_known, y_known, facing_known)):
            entry.update(x_known=x_known, y_known=y_known, facing_known=facing_known)
        views.append(json.dumps(entry, ensure_ascii=False))
    return (
        '{\n  "objects": [\n    '
        + ",\n    ".join(objs)
        + '\n  ],\n  "views": [\n    '
        + ",\n    ".join(views)
        + "\n  ]\n}"
    )


def _inject_map_into_question(question: str, cognitive_map: str | None, evidence: str = "") -> str:
    """Put the compiled map inside the question text.

    The policy prompt expects a map there ("The question may include a cognitive map"), a
    given map is supplied the same way, and the policy needs to read the coordinates it
    passes to the engine. ``evidence`` (relations / motion / per-view rows / trust) goes in
    the same block.
    """
    if not question or not cognitive_map:
        return question
    try:
        cm = json.loads(cognitive_map) if isinstance(cognitive_map, str) else cognitive_map
    except (TypeError, ValueError):
        return question
    if not isinstance(cm, dict) or not (cm.get("objects") or cm.get("views")):
        return question
    block = _MAP_FORMAT_BLOCK + _format_map_for_prompt(cm) + "\n\n"
    from alphaapollo.core.environments.spatial_reasoning.worldstate import view_pose_known

    if any(not all(view_pose_known(v)) for v in cm.get("views", [])):
        block += (
            "Some view pose components are unknown (null). Rendering may use numerical chart "
            "defaults for those components; they are not measured camera positions or headings. "
            "Do not infer co-location, lack of motion, or relative directions from those defaults. "
            "Use the original images for the missing evidence.\n\n"
        )
    if evidence:
        block += evidence.rstrip() + "\n\n"
    if "[Question]" in question:
        head, tail = question.split("[Question]", 1)
        if "[Answer Instruction]" in head and _MAP_TASK_NOTE not in head:
            head = head.replace("\n[Answer Instruction]", _MAP_TASK_NOTE + "\n[Answer Instruction]", 1)
        return head + block + "[Question]" + tail
    return question + "\n\n" + block


def _cogmap_record(
    problem: dict,
    cognitive_map: str | None,
    evidence: str = "",
    *,
    metric_scene: dict | None = None,
    metric_context_value: str | None = None,
) -> dict:
    """Re-pack a loaded problem into an env_kwargs record the reasoner loader reads."""
    question = _inject_map_into_question(problem.get("question"), cognitive_map, evidence)
    if metric_context_value:
        question = _inject_metric_context_into_question(question, metric_context_value)
    env_kwargs = {
        "question": question,
        "images": problem.get("images"),
        "ground_truth": problem.get("ground_truth"),
        "data_source": problem.get("data_source"),
        "id": problem.get("id"),
        "cognitive_map": cognitive_map,
    }
    for field in ("category", "visual_references", "perception_images", "judge", "judge_target"):
        if problem.get(field) is not None:
            env_kwargs[field] = problem[field]
    if metric_scene is not None:
        env_kwargs["metric_scene"] = metric_scene
    if metric_context_value is not None:
        env_kwargs["metric_context"] = metric_context_value
    return {"env_kwargs": env_kwargs, "original_question": problem.get("original_question") or problem.get("question")}


def _inject_metric_context_into_question(question: str, metric_context_value: str) -> str:
    """Attach the continuous WorldState without changing the generic text parser."""
    return (
        f"{question}\n\n[Continuous World State]\n"
        "The following measurements are the current WorldState in metres. "
        "For a generic distance between two objects, use center_distance_m. "
        "surface_clearance_m is the minimum separation between observed surface samples, not a mean distance "
        "or a guarantee about hidden surfaces; use it only when the question asks for a surface-to-surface "
        "clearance or gap. horizontal_distance_m and vertical_distance_m are center separations along "
        "those axes. For an object's height use height_m, its extent along gravity; for its width use "
        "width_m, the longer side of its horizontal footprint. Use the supplied MuJoCo metric-scene render as grounded feedback; "
        "camera-to-object measurements do not replace a pair measurement. Do not round these "
        "values to a grid.\n"
        f"{metric_context_value}\n"
    )


# ---------------------------------------------------------------- call recording
def _response_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    values = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
        if type(value) is int and value >= 0:
            values[field] = value
    return values


def _install_response_usage_capture(agent: Any, trace) -> None:
    create = agent.client.chat.completions.create

    def create_with_usage(*args, **kwargs):
        trace.set_response_usage(None)
        response = create(*args, **kwargs)
        trace.set_response_usage(_response_usage(response))
        return response

    agent.client.chat.completions.create = create_with_usage


def _token_usage(calls: list[dict] | None) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for call in calls or []:
        totals.update(call.get("response_usage") or {})
    return dict(totals)


def _token_usage_by_stage(calls: list[dict] | None) -> dict[str, dict[str, int]]:
    totals: dict[str, Counter[str]] = {}
    for call in calls or []:
        usage = call.get("response_usage") or {}
        if usage:
            stage = call.get("usage_stage") or call.get("stage") or "unknown"
            totals.setdefault(str(stage), Counter()).update(usage)
    return {stage: dict(sorted(values.items())) for stage, values in sorted(totals.items())}


def _trace_failure_counts(calls: list[dict] | None) -> tuple[int, int]:
    errors = score_zero = 0
    for call in calls or []:
        errors += bool(call.get("error"))
        result = call.get("result")
        if isinstance(result, dict) and "score" in result:
            score = result["score"]
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score)):
                errors += 1
            else:
                score_zero += score <= 0
    return errors, score_zero


def run_perceiver(
    *,
    data_path: str,
    out: str,
    base_url: str,
    model: str,
    max_workers: int,
    temperature: float,
    max_tokens: int,
    enable_thinking: str,
    request_timeout: float,
    endpoints: dict,
    api_key: str | None = None,
    provider_extra_body: dict | None = None,
    request_controller,
    query_contract_out: str | None = None,
) -> dict:
    """Build a WorldState per problem; write a cogmap-injected JSONL; return a summary dict.

    ``data_path`` is a raw_qa env-ready JSONL (cognitive_map None); the produced cogmaps
    replace it. Every setting that defines the experiment is a required argument.

    The frame-anchored pipeline builds the frame graph (written per record as
    ``frame_state``); ``cognitive_map`` carries its compiled BEV for the Reasoner.
    """
    from alphaapollo.core.environments.spatial_reasoning.perception import (
        Perceiver,
        compile_frame_state,
        compile_metric_scene,
        compile_world_layout,
        metric_context,
    )
    from alphaapollo.core.environments.spatial_reasoning.perception.compile import compile_evidence_text
    from alphaapollo.core.environments.spatial_reasoning.perception.router import (
        RouteDecision,
        route_query,
    )
    from alphaapollo.core.environments.spatial_reasoning.perception.text_parse import parsed_query_to_dict
    from alphaapollo.core.environments.spatial_reasoning.perception.trace import (
        RecordingToolGroup,
        RecordingVLM,
        ToolTrace,
    )
    from alphaapollo.core.environments.spatial_reasoning.utils.dataset_loader import load_spatial_problems
    from alphaapollo.core.generation.multimodal_agent import MultimodalAgent
    from spatial_harness.pipeline.query_contract import contract_row

    items = load_spatial_problems(data_path)
    enable_thinking_flag = {"none": None, "true": True, "false": False}[enable_thinking]
    grid_range = (0, 9)  # the Perceiver's BEV grid
    print(f"[perceiver] n={len(items)} model={model} grid={grid_range} thinking={enable_thinking_flag}")

    def worker(problem):
        t0 = time.time()
        sink: dict = {}
        decision = None
        parsed = None
        trace = ToolTrace()
        try:
            # every tool/VLM call is recorded verbatim (inputs, outputs, latency) into
            # sink["tool_trace"] — the per-stage review record the pipeline always keeps
            inner_agent = MultimodalAgent(
                base_url=base_url,
                model_name=model,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking_flag,
                api_key=api_key,
                provider_extra_body=provider_extra_body,
                request_controller=request_controller,
                timeout=request_timeout,
            )
            _install_response_usage_capture(inner_agent, trace)
            agent = RecordingVLM(inner_agent, trace)
            toolgroup = RecordingToolGroup(build_toolgroup(endpoints, vlm=agent), trace)
            sink["tool_trace"] = trace.calls  # live list — filled as the pipeline runs
            perceiver = Perceiver(agent, toolgroup, debug=sink)
            image_paths = _image_paths(problem)
            question = _question_text(problem)
            visual_references = problem.get("visual_references") or []
            metric_scene_mode = bool(problem.get("metric_scene"))
            explicit_handles = [
                str(reference.get("entity") or "") for reference in visual_references if isinstance(reference, dict)
            ]
            parsed = perceiver.parse_query(image_paths, question, [], explicit_entity_handles=explicit_handles)
            sink.setdefault("query_contract", parsed_query_to_dict(parsed))
            if metric_scene_mode:
                required = tuple(
                    str(item.get("class"))
                    for item in parsed.required_info
                    if isinstance(item, dict) and item.get("class")
                )
                decision = RouteDecision(
                    True,
                    "metric_scene",
                    "explicit region plus continuous MoGe WorldState profile",
                    required,
                )
            else:
                decision = route_query(parsed.required_info)
            sink.update(
                {
                    "query": parsed.query,
                    "required_info": list(parsed.required_info),
                    "entities": list(parsed.entities),
                    "viewpoint_anchor": parsed.viewpoint_anchor,
                    "camera_poses_text": list(parsed.camera_poses),
                    "route": decision.as_dict(),
                }
            )

            fs = None
            ws = None
            frame_state_json = None
            world_layout = None
            evidence = ""
            metric_scene_payload = None
            metric_context_value = None
            if decision.use_perceiver:
                build = perceiver.build_metric if metric_scene_mode else perceiver.build
                fs = build(image_paths, question, parsed_query=parsed, visual_references=visual_references)
                frame_state_json = fs.model_dump_json()
                if metric_scene_mode:
                    metric_scene_payload = compile_metric_scene(fs)
                    metric_context_value = metric_context(fs)
                else:
                    ws = compile_frame_state(fs)
                    world_layout = compile_world_layout(fs)
                    evidence = compile_evidence_text(fs, camera_motions=sink.get("motions"))
            cognitive_map = ws.model_dump_json() if ws is not None and decision.use_perceiver else None
            return {
                "id": problem.get("id"),
                "cognitive_map": cognitive_map,
                "frame_state": frame_state_json,
                "world_layout": world_layout,
                "evidence": evidence,
                "metric_scene": metric_scene_payload,
                "metric_context": metric_context_value,
                "n_objects": len(fs.objects) if fs else 0,
                "n_views": len(fs.frames) if fs else 0,
                "n_relations": len(ws.critical_relations) if ws else len(fs.metric_pairs) if fs else 0,
                "route": decision.as_dict(),
                "error": None,
                "latency": round(time.time() - t0, 2),
                "_problem": problem,
                "_debug": sink,
                "_parsed": parsed,
            }
        except Exception as e:  # noqa: BLE001 — one bad problem must not abort the pass
            if decision is None:
                decision = RouteDecision(
                    False,
                    "error",
                    f"capability extraction failed: {type(e).__name__}",
                    (),
                )
            sink["route"] = decision.as_dict()
            sink["perception_error"] = f"{type(e).__name__}: {e}"
            return {
                "id": problem.get("id"),
                "cognitive_map": None,
                "n_objects": 0,
                "_debug": sink,
                "route": decision.as_dict(),
                "error": f"{type(e).__name__}: {e}",
                "latency": round(time.time() - t0, 2),
                "_problem": problem,
                "_parsed": parsed,
            }

    records = [None] * len(items)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(worker, it): i for i, it in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            records[futs[fut]] = fut.result()
            done += 1
            if done % 10 == 0 or done == len(items):
                print(f"  perceiver {done}/{len(items)}  ({time.time() - t0:.0f}s)")
    errs = [r for r in records if r.get("error")]
    if errs:
        print(f"  WARN {len(errs)} errors; first: {errs[0]['error']}")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            calls = (r.get("_debug") or {}).get("tool_trace")
            rec = _cogmap_record(
                r["_problem"],
                r["cognitive_map"],
                r.get("evidence") or "",
                metric_scene=r.get("metric_scene"),
                metric_context_value=r.get("metric_context"),
            )
            if r.get("frame_state"):
                rec["frame_state"] = r["frame_state"]  # the state itself; cognitive_map is its compiled BEV
            if r.get("world_layout"):
                rec["world_layout"] = r["world_layout"]  # compiled 3D chart for LLM readers
            rec["route"] = r["route"]
            rec["perceiver_evidence"] = r.get("evidence") or ""
            rec["perceiver_latency_s"] = r.get("latency")
            rec["perceiver_token_usage"] = _token_usage(calls)
            rec["perceiver_token_usage_by_stage"] = _token_usage_by_stage(calls)
            if r.get("_debug"):
                rec["perceiver_debug"] = r["_debug"]
            if r.get("error"):
                rec["perceiver_error"] = r["error"]
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    if query_contract_out:
        os.makedirs(os.path.dirname(query_contract_out) or ".", exist_ok=True)
        with open(query_contract_out, "w", encoding="utf-8") as handle:
            for r in records:
                handle.write(json.dumps(contract_row(r["_problem"], r.get("_parsed")), ensure_ascii=False) + "\n")

    trace_errors = trace_score_zero = 0
    token_usage: Counter[str] = Counter()
    for r in records:
        calls = (r.get("_debug") or {}).get("tool_trace")
        errors, score_zero = _trace_failure_counts(calls)
        trace_errors += errors
        trace_score_zero += score_zero
        token_usage.update(_token_usage(calls))
    summary = {
        "n": len(records),
        "n_errors": len(errs),
        "n_trace_errors": trace_errors,
        "n_trace_score_zero": trace_score_zero,
        "n_empty_cogmap": sum(1 for r in records if not r.get("cognitive_map") and not r.get("metric_scene")),
        "n_metric_scene": sum(1 for r in records if r.get("metric_scene")),
        "n_use_perceiver": sum(1 for r in records if (r.get("route") or {}).get("use_perceiver") is True),
        "n_fallback": sum(1 for r in records if (r.get("route") or {}).get("use_perceiver") is False),
        "avg_objects": round(sum(r.get("n_objects", 0) for r in records) / len(records), 2) if records else 0,
        "token_usage": dict(token_usage),
        "model": model,
        "grid_range": list(grid_range),
        "out": out,
        "query_contract_out": query_contract_out,
    }
    # str.replace silently no-ops when `out` lacks the .jsonl suffix — the summary would
    # then OVERWRITE the results file itself
    summary_path = (out[: -len(".jsonl")] if out.endswith(".jsonl") else out) + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {out}\n[saved] {summary_path}")
    return summary
