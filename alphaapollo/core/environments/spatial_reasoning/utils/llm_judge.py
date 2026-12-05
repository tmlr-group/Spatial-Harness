"""Configurable LLM-as-judge.

Each record names a judge configuration (``record["judge"]``) from
``alphaapollo/core/environments/prompts/judges/<name>.yaml`` and carries the
structured ground truth that configuration needs (``record["judge_target"]``).
A configuration declares the judge prompt, the exact JSON fields the judge must
return (their types and, for numbers, optional bounds), and a dataset-independent check that turns those fields into a verdict.
Requests use temperature 0 and a JSON response; an empty final answer is
incorrect without a judge call. A judge reply outside the declared JSON fields,
after every attempt, is a technical failure (``JudgeReplyError``), never a
verdict.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

from alphaapollo.core.generation.multimodal_agent import completion_request_options

from .compute_score import _SPATIALRGPT_UNIT_FACTORS as LENGTH_UNITS_TO_METRES
from .compute_score import parse_choice_options

JUDGE_DIR = Path(__file__).resolve().parents[2] / "prompts" / "judges"


class JudgeReplyError(ValueError):
    """The judge never returned its declared JSON fields."""


# ---------------------------------------------------------------- checks
def _verdict(extracted: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
    return extracted.get("verdict") == "correct"


def to_metres(value: Any, unit: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a length")
    number = float(value)
    factor = LENGTH_UNITS_TO_METRES.get(str(unit or "m").strip().lower().rstrip("."))
    if factor is None or not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid length value={value!r}, unit={unit!r}")
    return number * factor


def _relative_length_tolerance(extracted, target, *, field: str, tolerance: float) -> bool:
    if extracted.get("value") is None:
        return False
    try:
        predicted = to_metres(extracted["value"], extracted.get("unit"))
    except (TypeError, ValueError):
        return False
    expected = float(target[field])
    return (1 - tolerance) * expected <= predicted <= (1 + tolerance) * expected


def _circular_tolerance(extracted, target, *, field: str, period: float, tolerance: float) -> bool:
    value = extracted.get(field)
    if value is None or isinstance(value, bool):
        return False
    try:
        difference = abs(float(value) - float(target[field])) % period
    except (TypeError, ValueError):
        return False
    return math.isfinite(difference) and min(difference, period - difference) <= tolerance


CHECKS = {
    "verdict": _verdict,
    "relative_length_tolerance": _relative_length_tolerance,
    "circular_tolerance": _circular_tolerance,
}


# ---------------------------------------------------------------- targets
def _option(value, question):
    if not isinstance(value, str) or not value.strip():
        return False
    # Without a question only presence is checked; preparation checks membership.
    return question is None or value.strip().upper() in parse_choice_options(question)


TARGET_TYPES = {
    "option": _option,
    "number": lambda value, _q: isinstance(value, (int, float))
    and not isinstance(value, bool)
    and math.isfinite(value),
    "integer": lambda value, _q: isinstance(value, int) and not isinstance(value, bool),
}


# ---------------------------------------------------------------- configuration
@lru_cache(maxsize=None)
def load_judge(name: str) -> dict:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"Invalid judge name: {name!r}")
    path = JUDGE_DIR / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"Unknown judge configuration: {name!r} ({path})")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("prompt", "output", "target", "check"):
        if key not in spec:
            raise ValueError(f"Judge {name!r} is missing {key!r}")
    if spec["check"]["name"] not in CHECKS:
        raise ValueError(f"Judge {name!r} uses unknown check {spec['check']['name']!r}")
    if set(spec["target"].values()) - set(TARGET_TYPES):
        raise ValueError(f"Judge {name!r} declares an unknown target type")
    if not all(_declared_output(kind) for kind in spec["output"].values()):
        raise ValueError(f"Judge {name!r} declares an unknown output type")
    spec.setdefault("max_tokens", 100)
    return spec


def judge_fields(source: Mapping[str, Any]) -> tuple[str, dict]:
    """Return (judge name, target) from a record or its env_kwargs."""
    nested = source.get("env_kwargs") if isinstance(source.get("env_kwargs"), Mapping) else {}
    name = nested.get("judge", source.get("judge"))
    target = nested.get("judge_target", source.get("judge_target"))
    return name, target


def validate_judge(name: Any, target: Any, question: str | None = None) -> None:
    """Fail loudly when a record lacks a usable judge configuration or target."""
    if name is None:
        raise ValueError("Record has no judge; re-run dataset preparation")
    spec = load_judge(name)
    if not isinstance(target, Mapping):
        raise ValueError(f"Judge {name!r} requires a judge_target mapping")
    for field, kind in spec["target"].items():
        if not TARGET_TYPES[kind](target.get(field), question):
            raise ValueError(f"Judge {name!r}: judge_target[{field!r}]={target.get(field)!r} is not a valid {kind}")


def judge_record_fields(name: str, target: Mapping[str, Any], question: str) -> dict:
    """Fields a dataset preparer writes into each record."""
    validate_judge(name, target, question)
    return {"judge": name, "judge_target": dict(target)}


# ---------------------------------------------------------------- judging
def _integer(value) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and value.is_integer())


# Declared judge output types; null is the judge's "no answer" for every typed field.
OUTPUT_TYPES = {
    "number": lambda value: value is None
    or (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)),
    "integer": lambda value: value is None or _integer(value),
    "string": lambda value: value is None or isinstance(value, str),
}


def _declared_output(kind) -> bool:
    """An output field is a type name, a list of allowed strings, or a bounded number
    ``{type: number|integer, min: .., max: ..}``."""
    if isinstance(kind, list):
        return True
    if isinstance(kind, dict):
        bounds = [kind[key] for key in ("min", "max") if key in kind]
        return (
            kind.get("type") in ("number", "integer")
            and set(kind) <= {"type", "min", "max"}
            and all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds)
        )
    return kind in OUTPUT_TYPES


def _output_ok(kind, value) -> bool:
    if isinstance(kind, dict):
        if not OUTPUT_TYPES[kind["type"]](value):
            return False
        return value is None or kind.get("min", -math.inf) <= value <= kind.get("max", math.inf)
    return OUTPUT_TYPES[kind](value)


def _parse(text: str, spec: dict) -> dict | None:
    """The judge reply's declared fields, or None when it is outside the schema."""
    try:
        parsed = json.loads((text or "").strip())
    except Exception:
        return None
    if not isinstance(parsed, dict) or set(parsed) != set(spec["output"]):
        return None
    out = {}
    for field, allowed in spec["output"].items():
        value = parsed[field]
        if isinstance(allowed, list):
            value = str(value or "").strip().lower()
            if value not in allowed:
                return None
        elif not _output_ok(allowed, value):
            return None
        out[field] = value
    return out


def judge_one(
    client,
    model: str,
    record: Mapping[str, Any],
    max_attempts: int = 5,
    *,
    provider_extra_body: Mapping[str, Any] | None = None,
    request_controller,
) -> dict:
    """Judge one record. Returns {'verdict', 'method', 'judge_response', 'judge_extracted'}.

    Raises ``JudgeReplyError`` when no attempt returns the declared JSON fields."""
    name, target = judge_fields(record)
    validate_judge(name, target)
    spec = load_judge(name)
    answer = (record.get("final_answer_text") or "").strip()
    if not answer:
        return {"verdict": "incorrect", "method": "empty", "judge_response": "", "judge_extracted": None}

    prompt = spec["prompt"].format(
        question=record.get("question"), ground_truth=str(record.get("gt_answer")), final_answer_text=answer
    )
    last_text = ""
    for _ in range(max_attempts):
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        kwargs.update(
            completion_request_options(
                model,
                spec["max_tokens"],
                enable_thinking=False,
                base_url=str(client.base_url),
                provider_extra_body=provider_extra_body,
            )
        )
        response, _, _ = request_controller.call(lambda: client.chat.completions.create(**kwargs))
        last_text = response.choices[0].message.content or ""
        extracted = _parse(last_text, spec)
        if extracted is not None:
            break
    else:
        raise JudgeReplyError(
            f"judge {name!r} returned no valid JSON after {max_attempts} attempts: {last_text[:200]!r}"
        )
    check = dict(spec["check"])
    correct = CHECKS[check.pop("name")](extracted, target, **check)
    return {
        "verdict": "correct" if correct else "incorrect",
        "method": "json",
        "judge_response": last_text,
        "judge_extracted": extracted,
    }


def apply_verdict(record: dict, verdict: Mapping[str, Any]) -> dict:
    """Write one judge verdict into a result record."""
    record.update(
        judge_verdict=verdict["verdict"],
        judge_method=verdict.get("method"),
        judge_response=verdict.get("judge_response"),
        judge_extracted=verdict.get("judge_extracted"),
        judge_score=int(verdict["verdict"] == "correct"),
    )
    return record
