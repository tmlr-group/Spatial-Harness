"""Reference distances computed from the supplied map for questions that ask for a distance
ordering. They are appended to the policy input and never select an answer."""

from __future__ import annotations
import json
import math
from collections.abc import Mapping
from ..worldstate import view_pose_known

REFERENCE_DISTANCE_NOTE = (
    "[Computed reference distances from the supplied map]\n"
    "These are planar distances computed from the same estimated map, not additional image evidence. "
    "Distances under each named view refer to that view's camera position. Object-pair distances "
    "refer to the two named positions. For a stated relocation, identify the original reference "
    "view and destination before comparing measurements. A rotation at a fixed position does "
    "not change any distance. Coordinates and distances use map grid units. "
    "Unmapped entities have no measurements here; check the original images if the map is incomplete."
)


def needs_distance_measurements(required_info) -> bool:
    """Decide from the parsed query contract, never dataset/category/GT/option text."""
    return isinstance(required_info, list) and any(
        isinstance(atom, Mapping)
        and str(atom.get("class") or "").strip().casefold() == "distance_order"
        and atom.get("role") == "answer_condition"
        and bool(str(atom.get("span") or "").strip())
        for atom in required_info
    )


def reference_distance_evidence(cognitive_map, required_info):
    if not needs_distance_measurements(required_info):
        return None
    if isinstance(cognitive_map, str):
        try:
            cognitive_map = json.loads(cognitive_map)
        except (ValueError, TypeError):
            return None
    if not isinstance(cognitive_map, Mapping):
        return None

    omitted_views = []

    def points(key):
        out = []
        seen = set()
        for item in cognitive_map.get(key) or []:
            if not isinstance(item, Mapping):
                return None
            name = str(item.get("name") or "").strip()
            pos = item.get("position")
            if not name or name.casefold() in seen:
                return None
            seen.add(name.casefold())
            if key == "views" and not all(view_pose_known(item)[:2]):
                omitted_views.append(name)
                continue
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                return None
            if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in pos):
                return None
            out.append((name, list(pos)))
        return out

    objects, views = points("objects"), points("views")
    if objects is None or views is None or not objects or (not views and len(objects) < 2):
        return None
    distance = lambda a, b: round(math.hypot(a[0] - b[0], a[1] - b[1]), 3)
    return {
        "units": "cognitive-map grid units; planar XY",
        "source": "computed_from_supplied_map",
        **(
            {"omitted_reference_views": omitted_views, "omission_reason": "view position has unmeasured components"}
            if omitted_views
            else {}
        ),
        "reference_views": [
            {"name": name, "position": pos, "to_objects": {obj: distance(pos, p) for obj, p in objects}}
            for name, pos in views
        ],
        "object_pairs": [
            {"a": an, "b": bn, "distance": distance(a, b)}
            for i, (an, a) in enumerate(objects)
            for bn, b in objects[i + 1 :]
        ],
    }


def append_reference_distances(record):
    """Return a policy-only derived input and audit evidence, preserving pristine provenance."""
    env = record["env_kwargs"]
    # Metric-scene coordinates use a different contract; avoid mixing units.
    if env.get("metric_scene") is not None:
        return record, None
    evidence = reference_distance_evidence(
        env.get("cognitive_map"), (record.get("perceiver_debug") or {}).get("required_info")
    )
    if evidence is None:
        return record, None
    derived = dict(record, env_kwargs=dict(env))
    derived["env_kwargs"]["question"] = (
        env["question"] + "\n\n" + REFERENCE_DISTANCE_NOTE + "\n" + json.dumps(evidence, ensure_ascii=False)
    )
    return derived, evidence
