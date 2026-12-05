"""Single-shot image baselines (trainer-free): one multimodal VLM call per item, no tools.

Recovery adds at most one original-image final-choice request when the reply selects
no available option; a request error is never retried. Every record is then
scored by the LLM judge its prepared data names (``judge`` / ``judge_target``).
Conditions:
  raw_qa        -> Base (w/o map)
  aug_cgmap_in  -> Base (w/ map)   (annotated cognitive map serialized in the prompt)

There is no command line here: the baseline entry (``examples/run_baseline.sh``),
the router's image route and the Reasoner's VLM fallback call :func:`run_one` per case.
"""

from __future__ import annotations

import json
import os
import re
import time

from alphaapollo.core.environments.spatial_reasoning.utils.compute_score import extract_answer_text
from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_fields
from alphaapollo.core.environments.spatial_reasoning.utils.visible_text import visible_text
from alphaapollo.core.generation.multimodal_agent import ensure_image_placeholders, MultimodalAgent

_SPATIALRGPT_OUTPUT_INSTRUCTION = """
Return exactly one final answer inside <answer> tags.
For a clock-direction question use:
<answer>{"clock_hour": 3}</answer>
For every numeric size or distance question convert the result to metres and use:
<answer>{"value": 1.25, "unit": "m"}</answer>
Do not include another number inside the answer tags.
""".strip()


def load_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def abs_images(images, img_root):
    out = []
    for ip in images:
        if isinstance(ip, dict):
            ip = ip["image"]
        if not isinstance(ip, str):
            raise ValueError(f"image entry must be a path or image mapping, got {type(ip).__name__}")
        out.append(ip if os.path.isabs(ip) else os.path.join(img_root, ip))
    return out


def derive_final_answer_text(response: str) -> str:
    """What the LLM judge sees: last visible <answer>, else response without <think>."""
    visible = visible_text(response).strip()
    answer = extract_answer_text(visible)
    return answer if answer is not None else visible


def _normalize_item(item: dict, img_root: str) -> dict:
    """Adapt a prepared row to one baseline input shape."""
    env_kwargs = item.get("env_kwargs")
    payload = env_kwargs if isinstance(env_kwargs, dict) else item
    identifier = payload.get("id") or item.get("id")
    if identifier is None:
        raise ValueError("baseline item is missing id")
    ground_truth = payload.get("ground_truth")
    if ground_truth is None:
        ground_truth = item.get("ground_truth", item.get("gt_answer"))
    if ground_truth is None:
        raise ValueError(f"{identifier}: baseline item is missing ground truth")

    data_source = payload.get("data_source") or item.get("data_source")
    if data_source is None:
        data_source = "spatialrgpt" if item.get("marked_image") else "mindcube"
    data_source = str(data_source).lower()
    category = (
        payload.get("category")
        or payload.get("task_type")
        or item.get("category")
        or item.get("task_type")
        or str(identifier).split("_")[0]
    )
    question = item.get("question") or payload.get("question")
    if not question:
        raise ValueError(f"{identifier}: baseline item is missing question")
    prompt = payload.get("question") if isinstance(env_kwargs, dict) else item.get("input_prompt")
    prompt = prompt or question

    image_entries = payload.get("images") or item.get("images") or []
    marked_images = item.get("marked_images") or payload.get("marked_images")
    marked_image = item.get("marked_image") or payload.get("marked_image")
    if marked_image:
        image_entries = [marked_image]
    elif marked_images:
        image_entries = marked_images
    images = abs_images(image_entries, img_root)
    if not images:
        raise ValueError(f"{identifier}: baseline item has no images")
    judge, judge_target = judge_fields(item)
    return {
        "id": str(identifier),
        "category": str(category),
        "data_source": data_source,
        "ground_truth": str(ground_truth),
        "question": str(question),
        "prompt": str(prompt),
        # MindCube: the raw_qa prompt, which every image-only answer uses.
        "original_question": payload.get("original_question") or item.get("original_question"),
        "images": images,
        "judge": judge,
        "judge_target": judge_target,
    }


def _image_prompt(prompt: str, image_count: int) -> str:
    return ensure_image_placeholders(prompt, image_count)


def _spatialrgpt_prompt(question: str, image_count: int) -> str:
    question = re.sub(r"<image>\s*", "", question).strip()
    return (
        ("<image>\n" * image_count)
        + "You are answering a fine-grained spatial question from a marked real image. The\n"
        + "colored outlines and labels identify the queried regions; they do not provide\n"
        + "depth or scale. Estimate the requested physical quantity from the image.\n\n"
        + f"Question: {question}\n\n{_SPATIALRGPT_OUTPUT_INSTRUCTION}\n"
    )


def _vlm_request(agent, prompt: str, images: list[str], *, trigger: str) -> dict:
    """Retain telemetry for exactly one independent, tool-free VLM request."""
    trace = {
        "actor": "independent_vlm",
        "trigger": trigger,
        "prompt": prompt,
        "images": list(images),
        "model_request": None,
        "model_generation": None,
        "model_action_raw": "",
        "error": None,
    }
    agent.last_generation_result = None
    agent.last_request_trace = None
    try:
        trace["model_action_raw"] = agent.get_action_from_gpt(prompt, images=images)
    except Exception as exc:  # noqa
        trace["error"] = f"{type(exc).__name__}: {exc}"
    trace["model_request"] = agent.last_request_trace
    if agent.last_generation_result is not None:
        trace["model_generation"] = agent.last_generation_result.to_dict()
    return trace


def close_agent(agent) -> str | None:
    """Release an owned agent's HTTP client without losing generation evidence."""
    close = getattr(getattr(agent, "client", None), "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:  # noqa
            return f"{type(exc).__name__}: {exc}"
    return None


def run_one(agent: MultimodalAgent, item: dict, img_root: str) -> dict:
    """Single-shot baseline with at most one original-image final-choice recovery.

    Recovery answers a reply that selects no available option. A request error is a
    technical failure: it is returned as the record's error and never re-asked."""
    item = _normalize_item(item, img_root)
    images = item["images"]
    obs = (
        _spatialrgpt_prompt(item["question"], len(images))
        if item["data_source"] == "spatialrgpt"
        else _image_prompt(item["prompt"], len(images))
    )
    t0 = time.time()
    primary_trace = _vlm_request(agent, obs, images, trigger="initial_request")
    response = primary_trace["model_action_raw"]
    primary_error = primary_trace["error"]
    err = primary_error
    recovery_trace = None
    valid_final = None
    if item["data_source"] != "spatialrgpt" and primary_error is None:
        # Preserve recognized primary choices; require strict recovery identity.
        from alphaapollo.core.environments.spatial_reasoning.utils.compute_score import parse_choice_options
        from spatial_harness.pipeline.final_answer import (
            INVALID_RECOVERY_CHOICE,
            _recognized_final_choice,
            _valid_final_choice,
        )

        # The recovery is an image-only answer, so it uses the prepared original question
        # (MindCube: the raw_qa prompt) like the Reasoner fallback and the image route.
        question = item["original_question"] or item["question"]
        valid_final = _recognized_final_choice(response, question)
        if not valid_final:
            labels = ", ".join(parse_choice_options(question))
            prompt = _image_prompt(question.replace("<image>", "").strip(), len(images))
            prompt += (
                "\nSelect exactly one available option ("
                + labels
                + "). Return only <answer>LETTER</answer>. Do not call tools or provide reasoning."
            )
            recovery_trace = _vlm_request(
                agent,
                prompt,
                images,
                trigger="invalid_final_choice",
            )
            response = recovery_trace["model_action_raw"]
            valid_final = _valid_final_choice(response, question)
            err = recovery_trace["error"]
            if err is None and not valid_final:
                err = INVALID_RECOVERY_CHOICE
                recovery_trace["error"] = err
    return {
        "id": item["id"],
        "category": item["category"],
        "data_source": item["data_source"],
        "gt_answer": item["ground_truth"],
        "question": item["question"],
        "judge": item.get("judge"),
        "judge_target": item.get("judge_target"),
        "response": response,
        "primary_trace": primary_trace,
        "primary_error": primary_error,
        "recovery_trace": recovery_trace,
        "recovery_error": recovery_trace["error"] if recovery_trace else None,
        "n_recovery_requests": int(recovery_trace is not None),
        "final_choice_valid": valid_final,
        "final_answer_text": derive_final_answer_text(response),
        "latency": round(time.time() - t0, 2),
        "error": err,
    }
