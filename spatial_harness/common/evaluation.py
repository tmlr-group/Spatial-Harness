"""Score every record with the LLM judge its data names; never re-answer a saved prediction."""

import os
from pathlib import Path
import json


def backend_key(backend):
    name = backend.get("api_key_env")
    if name:
        if not os.environ.get(name):
            raise ValueError(f"Credential environment variable is unset: {name}")
        return os.environ[name]
    return "EMPTY"


def freeze_prediction(record, directory):
    prediction = {key: str(record[key]) for key in ("question", "gt_answer", "final_answer_text")}
    path = Path(directory) / "PREDICTION.json"
    if path.exists():
        if json.loads(path.read_text()) != prediction:
            raise ValueError("Saved final prediction changed; refusing to rejudge")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(prediction, stream, ensure_ascii=False)


def evaluate(record, backend, controller, directory):
    from . import transport
    from openai import OpenAI
    from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import apply_verdict, judge_one

    freeze_prediction(record, directory)
    previous_role = transport.ROLE
    transport.ROLE = "judge"
    try:
        with OpenAI(base_url=backend["base_url"], api_key=backend_key(backend), max_retries=0, timeout=1800) as client:
            verdict = judge_one(
                client,
                backend["model"],
                record,
                provider_extra_body=backend.get("extra_body"),
                request_controller=controller,
            )
    finally:
        transport.ROLE = previous_role
    apply_verdict(record, verdict)
    record.pop("judge_error", None)
    return record


JUDGE_INPUT_FIELDS = ("question", "gt_answer", "final_answer_text", "judge", "judge_target")


def judge_override(backend, controller, directory):
    """The judge of one case's routed answer; the Reasoner calls it only after persisting
    its rollout."""

    def judge(source):
        record = {key: source.get(key) for key in JUDGE_INPUT_FIELDS}
        path = Path(directory) / "judge-input.json"
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        result = evaluate(record, backend, controller, directory)
        return dict(
            verdict=result["judge_verdict"],
            method=result["judge_method"],
            judge_response=result.get("judge_response"),
            judge_extracted=result.get("judge_extracted"),
        )

    return judge


def validate(record):
    # A final reply without one usable answer is a model outcome; any other error is technical.
    from spatial_harness.pipeline.final_answer import MODEL_OUTCOME_ERRORS as invalid

    for key in (
        "judge_error",
        "cleanup_error",
        "agent_cleanup_error",
        "fallback_agent_cleanup_error",
        "fallback_error",
    ):
        if record.get(key) and not (key == "fallback_error" and record[key] in invalid):
            raise RuntimeError(f"Unresolved {key}")
    for item in (record, record.get("reasoner_result") or {}):
        from alphaapollo.core.tools.failures import infrastructure_failure

        if item.get("infrastructure_error"):
            raise RuntimeError("Unresolved tool infrastructure failure")
        for step in item.get("steps_trace") or []:
            text = str(step.get("tool_observation_text") or "")
            if "Execution error:" in text and infrastructure_failure(RuntimeError(text)):
                raise RuntimeError("Unresolved tool infrastructure failure in saved trace")
        if item.get("error") and item["error"] not in invalid:
            raise RuntimeError("Technical inference error; result is not completed")
    if record.get("final_choice_valid") not in (True, False, None):
        raise ValueError("Malformed choice validity")
    if record.get("judge_score") not in (0, 1):
        raise ValueError("Missing judge score")
