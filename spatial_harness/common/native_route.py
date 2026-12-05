"""Run one routed case with the actor its route names.

A map-routed record goes to the Reasoner; an image-only record goes to the independent
VLM with the original question and images. When a map-routed question asks for a distance
ordering, reference distances computed from the map are appended to the policy input; that
derived input and its evidence are written as separate files and the routed record is left
unchanged.
"""

from pathlib import Path
import hashlib
import json


def route_kind(record):
    flag = ((record.get("perceiver_debug") or {}).get("route") or {}).get("use_perceiver")
    if type(flag) is not bool:
        raise ValueError("Missing explicit native route")
    env = record["env_kwargs"]
    if flag:
        if not env.get("cognitive_map") and not (isinstance(env.get("metric_scene"), dict) and env["metric_scene"]):
            raise ValueError("Map route lacks a cognitive map or continuous metric scene")
        return "reasoner"
    if (
        env.get("cognitive_map") is not None
        or env.get("metric_scene") is not None
        or "[Cognitive Map Format]" in env["question"]
    ):
        raise ValueError("Image-only route still contains map evidence")
    return "router_vlm"


def pristine_input(record):
    if route_kind(record) != "router_vlm":
        raise ValueError("Only existing image-only routes can use pristine input")
    env = record["env_kwargs"]
    question = record.get("original_question") or env["question"]
    if "[Cognitive Map Format]" in question:
        raise ValueError("Pristine provenance contains map evidence")
    return {
        **{k: env[k] for k in ("id", "images", "ground_truth", "data_source")},
        "category": env.get("category") or env["id"].split("_")[0],
        "question": question,
        "input_prompt": question,
        "judge": env.get("judge"),
        "judge_target": env.get("judge_target"),
    }


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def run_routed_native(input_path, run, *, base_url, model, api_key, extra, controller, judge):
    from spatial_harness.pipeline import run_baselines, run_reasoner
    from alphaapollo.core.generation.multimodal_agent import MultimodalAgent

    input_path, run = Path(input_path), Path(run)
    record = json.loads(input_path.read_text())
    actor = route_kind(record)
    result_path = run / "result.jsonl"
    policy_input = input_path
    derived_evidence = None
    if actor == "reasoner":
        from alphaapollo.core.environments.spatial_reasoning.reasoner.reference_distances import (
            append_reference_distances,
        )

        derived, derived_evidence = append_reference_distances(record)
        if derived_evidence is not None:
            policy_input = run / "distance-reference-input.jsonl"
            write(policy_input, derived)
            write(run / "DISTANCE_REFERENCE_EVIDENCE.json", derived_evidence)
    if actor == "reasoner":
        run_reasoner.run_reasoner(
            data_path=str(policy_input),
            base_url=base_url,
            model=model,
            max_workers=1,
            judge_workers=1,
            max_steps=5,
            history_length=8,
            temperature=0.0,
            max_tokens=8192,
            enable_thinking="false",
            api_key=api_key,
            provider_extra_body=extra,
            request_controller=controller,
            mujoco_out=str(run / "captures"),
            out=str(result_path),
            vlm_fallback=True,
            request_timeout=1800.0,
            judge=judge,
        )
        result = json.loads(result_path.read_text())
        if result.get("fallback_trigger"):
            actor = "reasoner_fallback"
    else:
        agent = MultimodalAgent(
            base_url=base_url,
            model_name=model,
            api_key=api_key,
            temperature=0.0,
            max_tokens=8192,
            enable_thinking=False,
            provider_extra_body=extra,
            request_controller=controller,
            timeout=1800.0,
        )
        try:
            result = run_baselines.run_one(agent, pristine_input(record), "")
        finally:
            cleanup_error = run_baselines.close_agent(agent)
        if cleanup_error:
            result["cleanup_error"] = cleanup_error
        write(run / "policy.raw.json", result)
        from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import apply_verdict

        apply_verdict(result, judge(result))
        write(result_path, result)
    write(
        run / "route-receipt.json",
        {
            "actor": actor,
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "native_route_preserved": True,
            "distance_reference_evidence": derived_evidence is not None,
            "policy_input_sha256": hashlib.sha256(policy_input.read_bytes()).hexdigest(),
        },
    )
    return result
