"""Answer parsing and deterministic scoring for the spatial_reasoning environment.

The parsers recognize a final answer in a model reply (choice letter, length, clock hour);
the scorers compare a parsed answer with the ground truth for the environment reward.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

from .visible_text import visible_text


_SPATIALRGPT_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_SPATIALRGPT_METRIC_RE = re.compile(
    r"(?<![\w.,])([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r"(kilometers?|kilometres?|km|millimeters?|millimetres?|mm|meters?|metres?|centimeters?|centimetres?|cm|inches?|inch|in|feet|foot|ft|m)\b",
    re.IGNORECASE,
)
_SPATIALRGPT_UNIT_FACTORS = {
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "kilometre": 1000.0,
    "kilometres": 1000.0,
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "centimetre": 0.01,
    "centimetres": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "millimetre": 0.001,
    "millimetres": 0.001,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}


_MINDCUBE_DECLARATION_RE = re.compile(
    r"(?:^|(?<=[.!?;])\s+)(?:therefore,?\s+|thus,?\s+|so,?\s+)?"
    r"(?:(?:(?:the|my|correct|final)\s+)*answer\s*(?::|is\b)|conclusion\s*:)\s*",
    re.IGNORECASE,
)


def _mindcube_terminal_payload(text: str) -> tuple[str, bool]:
    """Accept a final-line declaration or an entire single-line answer payload.

    The last answer tag is authoritative, including an empty one. Forced tags
    can contain unfinished analysis, so tags alone do not license prose matching.
    Never search backward into reasoning for a choice or an option mention.
    """
    if not text:
        return "", False
    text = visible_text(text)
    answer = extract_answer_text(text)
    payload = answer if answer is not None else text
    if re.search(r"</?(?:mujoco_code|tool_call)\b", payload, re.IGNORECASE):
        return "", False
    lines = [line.strip() for line in payload.strip().splitlines() if line.strip()]
    if not lines:
        return "", False
    final_line = lines[-1].replace("**", "").replace("`", "").strip()
    declarations = list(_MINDCUBE_DECLARATION_RE.finditer(final_line))
    if declarations:
        candidate = final_line[declarations[-1].end() :].strip()
        # In "B. No", the first period separates the label, not sentences.
        body = re.sub(r"^[A-E][.)]\s*", "", candidate)
        if re.search(r"[.!?]\s+\S", body):
            return "", False
        return candidate, True
    if len(lines) == 1:
        return final_line, False
    return "", False


def extract_mindcube_final_answer(text: str) -> Optional[str]:
    """Extract only a terminal A-E choice, never an incidental reasoning letter."""
    candidate, declared = _mindcube_terminal_payload(text)
    # An option enumeration is not a selection, even on one line. Explicit
    # declarations may use lowercase labels; ordinary prose "a ..." may not.
    if len(re.findall(r"\b[A-E][.)]\s+", candidate)) > 1 or len(re.findall(r"\(\s*[A-Ea-e]\s*\)", candidate)) > 1:
        return None
    # A parenthesized label "(B)" / "(b) No" or a lone label "b" is an explicit selection.
    labelled = re.fullmatch(r"\(\s*([A-Ea-e])\s*\)(?:[.:]?\s+[^\n]*|[.:]?)|([a-e])\.?", candidate.strip())
    if labelled:
        return (labelled.group(1) or labelled.group(2)).upper()
    match = re.fullmatch(
        r"([A-E])(?:[.)]\s*[^\n]*|\s*)",
        candidate,
        flags=re.IGNORECASE if declared else 0,
    )
    return match.group(1).upper() if match else None


def _normalize_mindcube_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")).strip().rstrip(".!?").strip().casefold()


def _mindcube_option_text_choice(candidate: str, declared: bool, options: dict) -> Optional[str]:
    normalized = _normalize_mindcube_text(candidate)
    if not normalized:
        return None
    exact = [letter for letter, option in options.items() if _normalize_mindcube_text(option) == normalized]
    if exact:
        return exact[0] if len(exact) == 1 else None
    if not declared:
        return None
    # Abstain on negation/alternatives instead of interpreting their semantics.
    if re.search(r"\b(?:not|no|neither|nor|or|maybe|perhaps|if|might|could)\b|n't\b|[;?]", normalized):
        return None
    matches = []
    for letter, option in options.items():
        option = _normalize_mindcube_text(option)
        if option and re.search(r"(?<!\w)" + re.escape(option) + r"(?!\w)", normalized):
            matches.append(letter)
    return matches[0] if len(matches) == 1 else None


_TOOL_BLOCK_RE = re.compile(
    r"<\s*(mujoco_code|python_code|tool_call)\b[^>]*>.*?(?:<\s*/\s*\1\s*>|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def extract_answer_text(prediction: str) -> Optional[str]:
    """Read the last opening answer tag, including empty or unfinished payloads.

    An earlier literal tag in prose must not consume the actual final answer, and a tag
    inside a tool action (e.g. ``print("<answer>B</answer>")`` in code) is not an answer.
    """
    prediction = _TOOL_BLOCK_RE.sub("", visible_text(prediction))
    openings = list(re.finditer(r"<answer>", prediction, re.IGNORECASE))
    if not openings:
        return None
    payload = prediction[openings[-1].end() :]
    return re.split(r"</answer>", payload, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def parse_choice_options(question: str) -> dict:
    """Parse the actual question's options, excluding template examples and map blocks.

    Empty/malformed blocks remain empty; callers must not invent A-E choices.
    """
    body = str(question or "")
    question_headers = list(re.finditer(r"(?im)^\s*\[Question\]\s*", body))
    if question_headers:
        body = body[question_headers[-1].end() :]
    # Prepared prompts may append map/evidence sections after the actual question.
    body = re.split(r"\n\s*\[[^\n]+\]", body, maxsplit=1)[0]
    header = re.search(r"(?im)^\s*Options\s*:\s*", body)
    if header:
        body = body[header.end() :]
    else:
        start = re.search(r"(?:^|\n|[?:]\s+)((?:\([A-E]\)|[A-E][.):])\s+)", body)
        if not start:
            return {}
        body = body[start.start(1) :]
    body = body.split("\n\n", 1)[0]
    markers = list(re.finditer(r"(?<!\w)(?:\(([A-E])\)|([A-E])[.):])\s+", body))
    if len(markers) < 2:
        return {}
    options = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
        # An option is one line: the text after the last option's line is the
        # question's answer instruction (SAT, MMSI), not part of that option.
        text = body[marker.end() : end].strip().split("\n", 1)[0].strip().rstrip(",;").strip()
        label = marker.group(1) or marker.group(2)
        if label in options or not text:
            return {}
        options[label] = text
    return options


def _parse_options_from_question(question: str) -> dict:
    """Options of the question, lowercased and without a trailing period."""
    return {label: text.rstrip(".").strip().lower() for label, text in parse_choice_options(question).items()}


def compute_score_mindcube(prediction: str, ground_truth: str, question: Optional[str] = None) -> float:
    """1.0 if the extracted answer letter matches GT letter, else 0.0 (letter GT path)."""
    if prediction is None or len(str(prediction).strip()) == 0:
        return 0.0
    prediction_str = str(prediction)
    gt = str(ground_truth).strip()
    gt_is_letter = len(gt) == 1 and gt.upper() in "ABCDE"

    candidate, declared = _mindcube_terminal_payload(prediction_str)
    if gt_is_letter:
        extracted = extract_mindcube_final_answer(prediction_str)
        if extracted is None and question:
            extracted = _mindcube_option_text_choice(candidate, declared, _parse_options_from_question(question))
        return 1.0 if extracted is not None and extracted.upper() == gt.upper() else 0.0
    # Text GT shares the terminal boundary and requires exact normalized text.
    candidate = re.sub(r"^[A-E][.)]\s*", "", candidate)
    return float(_normalize_mindcube_text(candidate) == _normalize_mindcube_text(gt))


def compute_score_spatialrgpt(prediction: str, ground_truth: str, category: str) -> float:
    """Score released SpatialRGPT quantitative answers without an LLM judge."""
    try:
        gt = _parse_spatialrgpt_answer(ground_truth, category)
        pred = _parse_spatialrgpt_answer(prediction, category)
    except (TypeError, ValueError):
        return 0.0

    if category == "direction":
        hour_error = min(abs(int(gt) - int(pred)), 12 - abs(int(gt) - int(pred)))
        return 1.0 if hour_error <= 1 else 0.0
    return 1.0 if 0.75 * float(gt) <= float(pred) <= 1.25 * float(gt) else 0.0


def _parse_spatialrgpt_answer(text: str, category: str) -> float | int:
    """Prefer explicit answers, then stated conclusions; never consult GT.

    The last explicit conclusion supersedes prior reasoning. Without such a
    declaration, multiple distinct quantities are ambiguous (including clock
    reference axes) and must not be scored by taking the first mention.
    """
    payload = _spatialrgpt_answer_payload(text)
    cleaned = payload.replace("**", "").replace("`", "")
    # A standalone answer JSON is authoritative. Do not mine arbitrary nested
    # WorldState fields; the strict value parser requires an answer field.
    parsed = _spatialrgpt_json(payload)
    keys = ("clock_hour", "hour", "value", "answer") if category == "direction" else ("value_m", "value", "answer")
    if isinstance(parsed, dict) and any(key in parsed for key in keys):
        return _parse_spatialrgpt_value(payload, category)
    noun = (
        "clock[ _]hour"
        if category == "direction"
        else "height"
        if "height" in category
        else "width"
        if "width" in category
        else "(?:distance|clearance)"
    )
    marker = re.compile(
        r"\b(?P<label>final\s+answer|answer|conclusion|" + noun + r")[\"']*\s*(?:is\b|:|=|with\b|of\b)\s*",
        re.IGNORECASE,
    )
    declarations = list(marker.finditer(cleaned))
    for index in range(len(declarations) - 1, -1, -1):
        declaration = declarations[index]
        end = cleaned.find("\n", declaration.end())
        if end < 0:
            end = len(cleaned)
        if index + 1 < len(declarations):
            end = min(end, declarations[index + 1].start())
        candidate = cleaned[declaration.end() : end].strip()
        label = declaration.group("label").casefold()
        # Type descriptions ("answer is a clock hour") are not commitments.
        if "final" not in label and not _SPATIALRGPT_NUMBER_RE.search(candidate):
            continue
        if re.search(r"\b(?:not|either|neither|or)\b", candidate, re.IGNORECASE):
            raise ValueError("Unresolved numeric answer declaration")
        # The latest numeric declaration is authoritative even when invalid:
        # never rescue clock_hour99 with an earlier clock_hour3.
        return _parse_spatialrgpt_value(candidate, category)
    return _parse_spatialrgpt_value(payload, category)


def _unique_spatial_value(values):
    if not values:
        raise ValueError("No unambiguous numeric answer")
    first = values[0]
    if not all(math.isclose(float(first), float(value), rel_tol=1e-9, abs_tol=1e-12) for value in values[1:]):
        raise ValueError("Conflicting numeric answer values")
    return first


def _parse_spatialrgpt_value(text: str, category: str) -> float | int:
    payload = _spatialrgpt_answer_payload(text)
    parsed_json = _spatialrgpt_json(payload)
    if parsed_json is None:
        # Region identifiers are labels, never candidate lengths or clock hours.
        payload = re.sub(r"\bRegion\s*(?:\[\s*\d+\s*\]|\d+)(?!\w)", "", payload, flags=re.IGNORECASE)

        def grouped(match):
            token = match.group()
            if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?", token):
                raise ValueError("Malformed grouped numeric token")
            return token.replace(",", "")

        payload = re.sub(r"[+-]?\d+(?:,\d+)+(?:\.\d+)?(?:[eE][+-]?\d+)?", grouped, payload)
    if category == "direction":
        if isinstance(parsed_json, dict):
            for key in ("clock_hour", "hour", "value", "answer"):
                if key in parsed_json:
                    return _spatialrgpt_clock_hour(parsed_json[key])
        hours = re.findall(r"(?<![\w.])([+-]?\d+)\s*(?:o[' ]?clock|clock)", payload, re.IGNORECASE)
        if hours:
            return _unique_spatial_value([_spatialrgpt_clock_hour(hour) for hour in hours])
        numbers = _SPATIALRGPT_NUMBER_RE.findall(payload)
        if len(numbers) == 1:
            return _spatialrgpt_clock_hour(numbers[0])
        raise ValueError(f"could not parse clock direction from {text!r}")

    if isinstance(parsed_json, dict):
        value = next(
            (parsed_json[key] for key in ("value_m", "value", "answer") if key in parsed_json),
            None,
        )
        if value is not None:
            return _spatialrgpt_to_metres(value, str(parsed_json.get("unit", "m")))

    metric_matches = list(_SPATIALRGPT_METRIC_RE.finditer(payload))
    if metric_matches:
        # Do not silently ignore unsupported quantities beside supported ones
        # (e.g. "2 m and 3 km") and score only the convenient supported value.
        for number in _SPATIALRGPT_NUMBER_RE.finditer(payload):
            if any(match.start() <= number.start() < match.end() for match in metric_matches):
                continue
            if re.match(r"\s*[A-Za-z]", payload[number.end() :]):
                raise ValueError("Unsupported length unit beside a metric answer")
        return _unique_spatial_value(
            [_spatialrgpt_to_metres(match.group(1), match.group(2)) for match in metric_matches]
        )
    without_regions = re.sub(r"Region\s*\[\s*\d+\s*\]", "", payload, flags=re.IGNORECASE)
    number_matches = list(_SPATIALRGPT_NUMBER_RE.finditer(without_regions))
    numbers = [match.group() for match in number_matches]
    if any(re.match(r"\s*[A-Za-z]", without_regions[match.end() :]) for match in number_matches):
        raise ValueError("Unsupported or missing explicit length unit")
    if len(numbers) != 1:
        raise ValueError(f"could not parse metric value from {text!r}")
    return _spatialrgpt_to_metres(numbers[0], "m")


def _spatialrgpt_answer_payload(text: str) -> str:
    raw = visible_text("" if text is None else str(text))
    if re.search(r"</?\s*(?:mujoco_code|python_code|tool_call)\b", raw, re.IGNORECASE):
        raise ValueError("Tool actions are not numeric final answers")
    answer = extract_answer_text(raw)
    return (answer if answer is not None else raw).strip()


def _spatialrgpt_json(text: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None


def _spatialrgpt_to_metres(value: Any, unit: str) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a metric answer")
    number = float(value)
    factor = _SPATIALRGPT_UNIT_FACTORS.get(unit.strip().lower().rstrip("."))
    if factor is None or not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid metric answer value={value!r}, unit={unit!r}")
    return number * factor


def _spatialrgpt_clock_hour(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a clock answer")
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"clock hour must be an integer, got {value!r}")
    hour = int(number)
    if hour == 0:
        hour = 12
    if not 1 <= hour <= 12:
        raise ValueError(f"clock hour must be in [1, 12], got {value!r}")
    return hour


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    *,
    task_type: str = "binary",
    scene: Optional[str] = None,
    question: Optional[str] = None,
) -> float:
    """Environment reward only (RL); evaluation scores use the LLM judge in llm_judge.py."""
    if data_source == "spatialrgpt":
        return compute_score_spatialrgpt(solution_str, ground_truth, task_type)
    return compute_score_mindcube(solution_str, ground_truth, question=question)
