"""Final-answer handling shared by the Reasoner and the independent VLM.

Recognizes whether a reply commits to an answer the question allows (an option letter, a
length or a clock hour), states the final-answer rule given to the model, and runs the
answer check that reads a forced final reply.
"""

from __future__ import annotations

import re

from alphaapollo.core.environments.spatial_reasoning.utils.compute_score import (
    _mindcube_option_text_choice,
    _mindcube_terminal_payload,
    _normalize_mindcube_text,
    _parse_spatialrgpt_answer,
    extract_mindcube_final_answer,
    parse_choice_options,
)
from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import to_metres
from alphaapollo.core.environments.spatial_reasoning.utils.visible_text import has_unclosed_thought, visible_text
from alphaapollo.core.generation.multimodal_agent import MultimodalAgent
from alphaapollo.utils.json_extract import ReplyParseError, extract_json


def has_answer(text: str) -> bool:
    return bool(re.search(r"<answer>.*?</answer>", visible_text(text), re.IGNORECASE | re.DOTALL))


def _recognized_final_choice(text: str, question: str) -> bool:
    """Preserve an existing definite terminal choice, including a wrong one."""
    options = parse_choice_options(question)
    choice = extract_mindcube_final_answer(text)
    if choice is None:
        candidate, declared = _mindcube_terminal_payload(text)
        choice = _mindcube_option_text_choice(candidate, declared, options)
    return choice is not None and choice in options


def _valid_final_choice(text: str, question: str) -> bool:
    """Validate selection identity independently of the ground truth."""
    stripped = visible_text(text).strip()
    if _re_has_tool(stripped) or "```" in stripped or has_unclosed_thought(text):
        return False
    openings = re.findall(r"<answer>", stripped, re.IGNORECASE)
    closings = re.findall(r"</answer>", stripped, re.IGNORECASE)
    if openings and (
        len(openings) != 1 or len(closings) != 1 or not re.search(r"</answer>\s*$", stripped, re.IGNORECASE)
    ):
        return False
    options = parse_choice_options(question)
    candidate, declared = _mindcube_terminal_payload(stripped)
    choice = extract_mindcube_final_answer(stripped)
    if choice is not None:
        if choice not in options:
            return False
        suffix = re.sub(r"^[A-E][.)]?\s*", "", candidate, flags=re.IGNORECASE).strip()
        return not suffix or (
            choice in options and _normalize_mindcube_text(suffix) == _normalize_mindcube_text(options[choice])
        )
    choice = _mindcube_option_text_choice(candidate, declared, options)
    return choice is not None and _normalize_mindcube_text(candidate) == _normalize_mindcube_text(options[choice])


def _generation_trace(agent) -> dict | None:
    result = getattr(agent, "last_generation_result", None)
    if result is None:
        return None
    return {
        key: getattr(result, key, None)
        for key in (
            "text",
            "finish_reason",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "response_id",
            "request_id",
            "latency_seconds",
            "attempts",
        )
    }


# A final reply without one usable answer is a model outcome, not a technical failure: the
# case completes (through the VLM fallback when enabled) and is judged.
INVALID_FORCED_CHOICE = "InvalidFinalChoice: bounded final request did not select one available option"


INVALID_FORCED_ANSWER = "InvalidFinalAnswer: bounded final request did not state one answer value"


INVALID_RECOVERY_CHOICE = "InvalidFinalChoice: independent VLM recovery did not select one available option"


MODEL_OUTCOME_ERRORS = frozenset({INVALID_FORCED_CHOICE, INVALID_FORCED_ANSWER, INVALID_RECOVERY_CHOICE})


_CHECK_INTRO = (
    "Read only the model reply below and report the final answer it commits to: the content of "
    "its final <answer> tags when present; values mentioned only in an explanation are not the answer. "
    "Do not solve the question yourself.\n\n"
)


FINAL_CHOICE_CHECK_PROMPT = (
    "A model was asked to answer a multiple-choice question by selecting exactly one option. "
    + _CHECK_INTRO
    + "Options:\n{options}\n\nReply:\n{reply}\n\n"
    'Return only JSON: {{"choice": "<letter>"}} with one of {labels}, or {{"choice": "none"}} if the reply '
    "commits to no option, commits to more than one option, or contradicts itself."
)


FINAL_LENGTH_CHECK_PROMPT = (
    "A model was asked to answer a quantitative spatial question with one length. "
    + _CHECK_INTRO
    + "Reply:\n{reply}\n\n"
    'Return only JSON: {{"value": NUMBER, "unit": "UNIT"}} exactly as stated (do not convert units; unit null '
    'when none is stated), or {{"value": null, "unit": null}} if its final answer states no length, several '
    'different lengths, only a range, a negated length (such as "not 2 m"), or is otherwise ambiguous.'
)


FINAL_CLOCK_CHECK_PROMPT = (
    "A model was asked to answer a direction question with one clock hour. " + _CHECK_INTRO + "Reply:\n{reply}\n\n"
    'Return only JSON: {{"clock_hour": INTEGER}} with an integer from 1 to 12, or {{"clock_hour": null}} if its '
    "final answer states no clock hour, several clock hours, a negated clock hour, or is ambiguous."
)


def _choice_task(problem: dict) -> bool:
    return str(problem.get("data_source") or "mindcube") != "spatialrgpt"


def _numeric_category(problem: dict) -> str:
    return str(problem.get("category") or problem.get("task_type") or "")


def recognized_final_answer(text: str, problem: dict) -> bool:
    """Rule recognizer for a self-given final answer (never consults the ground truth):
    exactly one available option, or one numeric answer for a quantitative question."""
    if _choice_task(problem):
        return _recognized_final_choice(text, problem["question"])
    try:
        _parse_spatialrgpt_answer(text, _numeric_category(problem))
    except (ValueError, TypeError):  # the reply's own content (e.g. a null value) is not an answer
        return False
    return True


def _committed_answer(parsed: dict, problem: dict, options: dict):
    """The answer a check reply reports (None = no usable answer); a reply outside the
    declared schema raises."""
    if _choice_task(problem):
        choice = parsed.get("choice")
        value = choice.strip().upper() if isinstance(choice, str) else None
        if value == "NONE":
            return None
        if value in options:
            return value
    elif _numeric_category(problem) == "direction":
        hour = parsed.get("clock_hour", "missing")
        if hour is None:
            return None
        if isinstance(hour, int) and not isinstance(hour, bool) and 1 <= hour <= 12:
            return hour
    elif set(parsed) == {"value", "unit"} and (parsed["unit"] is None or isinstance(parsed["unit"], str)):
        value, unit = parsed["value"], parsed["unit"]
        if value is None:
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                to_metres(value, unit)
            except ValueError:
                return None  # stated, but not a usable length (unknown unit, negative, non-finite)
            return {"value": value, "unit": unit}
    raise ReplyParseError(f"final answer check reply is outside its schema: {parsed!r}"[:300])


def final_answer_rule(problem: dict) -> str:
    """The answer format the final request asks for (never the ground truth)."""
    if _choice_task(problem):
        labels = ", ".join(parse_choice_options(problem["question"]))
        return f"Put exactly one option letter ({labels}) inside the answer tags: <answer>LETTER</answer>."
    if _numeric_category(problem) == "direction":
        return (
            'Put the clock hour inside the answer tags: <answer>{"clock_hour": INTEGER}</answer>, '
            "an integer from 1 to 12."
        )
    return 'Put the length in metres inside the answer tags: <answer>{"value": NUMBER, "unit": "m"}</answer>.'


def check_final_answer(agent: MultimodalAgent, reply: str, problem: dict, sink: dict) -> bool:
    """Whether a final reply commits to one usable answer, read by the policy model WITHOUT
    the ground truth. The call is recorded in ``sink``; an unreadable check reply raises (a
    technical failure, never a silent "no answer")."""
    options = parse_choice_options(problem["question"]) if _choice_task(problem) else {}
    reply_text = visible_text(reply or "").strip()
    if options:
        prompt = FINAL_CHOICE_CHECK_PROMPT.format(
            options="\n".join(f"{label}. {text}" for label, text in options.items()),
            reply=reply_text,
            labels=", ".join(options),
        )
    elif _choice_task(problem):
        raise ValueError("final answer check: the question lists no options")
    elif _numeric_category(problem) == "direction":
        prompt = FINAL_CLOCK_CHECK_PROMPT.format(reply=reply_text)
    else:
        prompt = FINAL_LENGTH_CHECK_PROMPT.format(reply=reply_text)
    sink.update(prompt=prompt, model_request=None, model_action_raw=None, model_generation=None, answer=None)
    agent.last_generation_result = None
    agent.last_request_trace = None
    try:
        raw = agent.get_action_from_gpt(prompt)
    finally:
        sink["model_request"] = getattr(agent, "last_request_trace", None)
        sink["model_generation"] = _generation_trace(agent)
    sink["model_action_raw"] = raw
    sink["answer"] = _committed_answer(extract_json(raw), problem, options)
    return sink["answer"] is not None


def _re_has_tool(text: str) -> bool:
    return bool(re.search(r"<\s*(mujoco_code|python_code)\b", visible_text(text), re.IGNORECASE))
