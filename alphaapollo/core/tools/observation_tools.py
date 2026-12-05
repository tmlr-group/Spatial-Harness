"""Per-view qualitative observation + two-view camera-motion logic (LLM-with-image tools).

The general perceiver's vision evidence is QUALITATIVE per-view statements (visible? which
image third? nearer or farther? left-of/behind within this view?) made by the VLM looking at
one image — not metric point estimates. Cross-view geometry is assembled later in code
(perception.factories → compile). The detector and depth services supply the geometric
measurements: their bearings and measured depth take precedence over the VLM's bins and
ranks, and a detector box the VLM scan did not confirm is down-weighted.
"""

from __future__ import annotations

from alphaapollo.utils.json_extract import extract_json_or_empty

BEARINGS = ("left", "center", "right")
PAIR_RELS = ("left_of", "right_of", "in_front_of", "behind", "near")
TURNS = ("none", "left", "right", "around")
MOVES = (
    "none",
    "forward",
    "backward",
    "left",
    "right",
    "forward_left",
    "forward_right",
    "backward_left",
    "backward_right",
)

OBSERVE_VIEW_PROMPT = """<image>
You are looking at ONE photo. Report ONLY what is actually visible in it, as strict JSON.

Entities of interest: {entities}

For EACH entity: is it visible in THIS photo (be strict — do not guess from plausibility)?
If visible: "bearing" = which third of the image it occupies (left/center/right), and
"depth_rank" = its rank by distance from the camera among the VISIBLE entities (1 = nearest), and
"facing" = which way the object's FRONT points as seen in this photo: toward (faces the camera),
away, left, or right — null if the object has no clear front (walls, balls, bottles).
Also report obvious pairwise relations BETWEEN VISIBLE entities as seen from this camera:
left_of / right_of / in_front_of (nearer) / behind (farther) / near.
{landmarks_clause}{attributes_clause}{scene_note_clause}
Return ONLY:
{{"observations": [{{"entity": str, "visible": bool, "bearing": "left|center|right", "depth_rank": int, "facing": "toward|away|left|right|null"}}],
  "pairwise": [{{"a": str, "rel": "left_of|right_of|in_front_of|behind|near", "b": str}}],
  "landmarks": [{{"name": str, "bearing": "left|center|right"}}]{attrs_shape}{scene_note_shape}}}
Output the JSON object and nothing else."""

_SCENE_NOTE_CLAUSE = """
Also give "scene_note": ONE short clause stating the momentary state of any ongoing action or
arrangement this photo shows (e.g. "cup held above the container", "drawer half open") —
empty string if nothing is in progress."""
_SCENE_NOTE_SHAPE = ',\n  "scene_note": str'

_ATTRIBUTES_CLAUSE = """For each VISIBLE entity also report these attributes as short literal strings, exactly as seen:
{attrs}."""
_ATTRS_SHAPE = ',\n  "attrs": {{"<entity>": {{"<attribute>": str}}}}'

_LANDMARKS_CLAUSE = """Additionally name up to {k} salient, distinctive landmark objects visible in this photo
(each a short COMMON category noun phrase a visual detector can ground — "sofa", "ceiling fan",
"floor lamp" — at most one distinguishing word; prefer unique, static objects useful for
recognizing this place again), each with its bearing."""

VIEW_MOTION_PROMPT = """<image>
<image>
These two photos show the SAME scene: photo A (first) then photo B (second), taken after the
camera possibly turned and/or moved. Work it out step by step, then answer as strict JSON:
1. Pick 2-3 distinctive objects visible in BOTH photos — include at least one NEAR object and
   one FAR object if possible.
2. For each, compare its horizontal position (left/center/right) and its apparent size/closeness
   between A and B.
3. Distinguish TURN from sideways MOVE — they are different and can co-occur:
   - TURN (rotation): near and far objects shift by the SAME amount, new content appears at one
     edge; objects shifting right means the camera turned LEFT (and vice versa); if almost
     everything changed to a new wall/side of the room, the camera likely turned "around".
   - SIDEWAYS MOVE (translation): NEAR objects shift noticeably MORE than far ones (parallax);
     near objects shifting right means the camera moved LEFT.
   - FORWARD/BACKWARD: everything larger/closer means forward; smaller/farther means backward.
   A diagonal step (e.g. forward_left) shows both the size change and the parallax shift —
   report the diagonal, not just the stronger component.
Report turn and move INDEPENDENTLY:
- "turn": none | left | right | around   (around = roughly 180 degrees)
- "move": none | forward | backward | left | right | forward_left | forward_right | backward_left | backward_right
Judge only from visual evidence; if genuinely no change, use "none". If a component is unknown, omit it or use null; missing evidence is NOT "none".
Keep the reasoning to AT MOST 5 short bullet points — no second-guessing, no re-analysis.
End with ONLY the JSON object on its own line: {"turn": "...", "move": "..."}"""


def observe_view(
    image_ref: str, entities, llm, *, propose_landmarks: int = 0, attributes=(), scene_note: bool = False
) -> dict:
    """One VLM call on one image → coerced qualitative observations (empty dict shape on failure).

    ``attributes`` is the query-conditioned appearance ask ("color", "open or closed", …) —
    the VLM is looking at the image anyway, so the asked attribute rides along for free.
    ``scene_note`` additionally asks for one clause of momentary action/arrangement state
    (the temporal-ordering evidence multi-frame sequences need).
    """
    ents = [str(e).strip() for e in (entities or []) if str(e).strip()]
    attrs = [str(a).strip() for a in (attributes or []) if str(a).strip()]
    clause = _LANDMARKS_CLAUSE.format(k=int(propose_landmarks)) if propose_landmarks else ""
    attr_clause = ("\n" + _ATTRIBUTES_CLAUSE.format(attrs=", ".join(attrs))) if attrs else ""
    prompt = OBSERVE_VIEW_PROMPT.format(
        entities=", ".join(ents) or "(none)",
        landmarks_clause=clause,
        attributes_clause=attr_clause,
        attrs_shape=_ATTRS_SHAPE if attrs else "",
        scene_note_clause=_SCENE_NOTE_CLAUSE if scene_note else "",
        scene_note_shape=_SCENE_NOTE_SHAPE if scene_note else "",
    )
    raw = extract_json_or_empty(llm.get_action_from_gpt(prompt, images=[image_ref]))
    out = coerce_view_observation(raw, ents, attributes=attrs)
    if scene_note and isinstance(raw, dict):
        note = str(raw.get("scene_note") or "").strip()
        if note and note.lower() not in ("null", "none"):
            out["scene_note"] = note[:160]
    return out


def coerce_view_observation(raw, entities, attributes=()) -> dict:
    """Validate the VLM reply; unknown entities/bearings/relations are dropped, not guessed."""
    known = {str(e).strip().lower(): str(e).strip() for e in (entities or [])}
    obs, seen = [], set()
    for item in (raw.get("observations") or []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict):
            continue
        name = known.get(str(item.get("entity") or "").strip().lower())
        if not name or name in seen:
            continue
        seen.add(name)
        # Only a JSON boolean makes a visibility statement. Missing/null or a
        # malformed value is unknown, never a fabricated positive or negative.
        value = item.get("visible")
        visible = value if isinstance(value, bool) else None
        bearing = str(item.get("bearing") or "").strip().lower()
        try:
            rank = int(item.get("depth_rank"))
        except (TypeError, ValueError):
            rank = 0
        facing = str(item.get("facing") or "").strip().lower()
        obs.append(
            {
                "entity": name,
                "visible": visible,
                "bearing": bearing if bearing in BEARINGS else None,
                "depth_rank": rank if rank >= 1 else 0,
                "facing": facing if facing in ("toward", "away", "left", "right") else None,
            }
        )
    pairwise = []
    vis = {o["entity"] for o in obs if o["visible"]}
    for item in (raw.get("pairwise") or []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict):
            continue
        a = known.get(str(item.get("a") or "").strip().lower())
        b = known.get(str(item.get("b") or "").strip().lower())
        rel = str(item.get("rel") or "").strip().lower()
        if a and b and a != b and rel in PAIR_RELS and a in vis and b in vis:
            pairwise.append({"a": a, "rel": rel, "b": b})
    landmarks = []
    for item in (raw.get("landmarks") or []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        bearing = str(item.get("bearing") or "").strip().lower()
        if name and name.lower() not in known:
            landmarks.append({"name": name, "bearing": bearing if bearing in BEARINGS else None})
    asked = bool([a for a in (attributes or []) if str(a).strip()])
    attrs: dict = {}
    for ent_name, vals in (raw.get("attrs") or {}).items() if isinstance(raw, dict) else []:
        name = known.get(str(ent_name or "").strip().lower())
        if not asked or not name or name not in vis or not isinstance(vals, dict):
            continue  # attrs only ride along when requested, only for visible known entities
        # keep whatever keys the VLM used ("color", not the verbatim asked span) — the ask
        # defined the scope; filtering by span text drops valid answers
        kept = {
            str(k).strip().lower(): str(v).strip()
            for k, v in vals.items()
            if isinstance(v, (str, int, float)) and str(v).strip()
        }
        if kept:
            attrs[name] = kept
    return {"observations": obs, "pairwise": pairwise, "landmarks": landmarks, "attrs": attrs}


PROBE_PAIRS_PROMPT = """<image>
You are looking at ONE photo. For each pair of objects listed below, judge their relative
placement AS SEEN IN THIS PHOTO. Be strict: if either object is not clearly visible, or the
relation is genuinely ambiguous, answer "unclear" — never guess.

Pairs: {pairs}

For each pair report:
- "lateral": is A left_of or right_of B in the photo? (left_of | right_of | unclear)
- "depth":   is A in_front_of (nearer to the camera) or behind (farther) B? (in_front_of | behind | unclear)
Return ONLY:
{{"pairs": [{{"a": str, "b": str, "lateral": "left_of|right_of|unclear", "depth": "in_front_of|behind|unclear"}}]}}
Output the JSON object and nothing else."""

PROBE_PAIR_CROSS_PROMPT = """<image>
<image>
These two photos show the SAME scene from different viewpoints. {hint}
Object A = "{a}" (clearly visible in the FIRST photo). Object B = "{b}" (clearly visible in
the SECOND photo). Using the FIRST photo's camera as the reference viewpoint, work out where
B sits in the scene relative to A:
1. Locate A in the first photo; locate B in the second photo.
2. Use shared landmarks visible in both photos to relate the two viewpoints.
3. Express B's position relative to A in the FIRST photo's frame.
Be strict: if the viewpoints cannot be related from visual evidence, answer "unclear".
Keep reasoning to AT MOST 4 short bullets, then end with ONLY the JSON object:
{{"lateral": "left_of|right_of|unclear", "depth": "in_front_of|behind|unclear"}}
(lateral/depth describe B relative to A, e.g. lateral="left_of" means B is left of A.)"""

_PAIR_LATERALS = ("left_of", "right_of", "unclear")
_PAIR_DEPTHS = ("in_front_of", "behind", "unclear")


def probe_pairs(image_ref: str, pairs, llm) -> dict:
    """One VLM call on one image → {"pairs": forced-choice lateral/depth verdicts} with an
    explicit "unclear" escape. Unknown pairs are dropped."""
    want = [(str(a).strip(), str(b).strip()) for a, b in (pairs or []) if str(a).strip() and str(b).strip()]
    if not want:
        return {"pairs": []}
    listing = "; ".join(f'A="{a}" vs B="{b}"' for a, b in want)
    raw = extract_json_or_empty(llm.get_action_from_gpt(PROBE_PAIRS_PROMPT.format(pairs=listing), images=[image_ref]))
    return {"pairs": coerce_pair_probes(raw, want)}


def coerce_pair_probes(raw, want) -> list[dict]:
    lookup = {(a.lower(), b.lower()): (a, b) for a, b in want}
    out = []
    for item in (raw.get("pairs") or []) if isinstance(raw, dict) else []:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("a") or "").strip().lower(), str(item.get("b") or "").strip().lower())
        pair = lookup.get(key)
        if pair is None:
            continue
        lat = str(item.get("lateral") or "").strip().lower()
        dep = str(item.get("depth") or "").strip().lower()
        out.append(
            {
                "a": pair[0],
                "b": pair[1],
                "lateral": lat if lat in _PAIR_LATERALS else "unclear",
                "depth": dep if dep in _PAIR_DEPTHS else "unclear",
            }
        )
    return out


def probe_pair_cross(image_ref_a: str, image_ref_b: str, a: str, b: str, llm, hint: str = "") -> dict:
    """One VLM call on an (A-view, B-view) image pair → B's scene placement relative to A
    in the first photo's frame ({'lateral','depth'}, "unclear" escapes)."""
    prompt = PROBE_PAIR_CROSS_PROMPT.format(a=str(a).strip(), b=str(b).strip(), hint=str(hint or "").strip())
    raw = extract_json_or_empty(llm.get_action_from_gpt(prompt, images=[image_ref_a, image_ref_b]))
    lat = str(raw.get("lateral") or "").strip().lower() if isinstance(raw, dict) else ""
    dep = str(raw.get("depth") or "").strip().lower() if isinstance(raw, dict) else ""
    return {"lateral": lat if lat in _PAIR_LATERALS else "unclear", "depth": dep if dep in _PAIR_DEPTHS else "unclear"}


def estimate_view_motion(image_ref_a: str, image_ref_b: str, llm) -> dict:
    """One VLM call on an (A, B) image pair → coerced camera motion ({'turn','move'})."""
    raw = extract_json_or_empty(llm.get_action_from_gpt(VIEW_MOTION_PROMPT, images=[image_ref_a, image_ref_b]))
    return coerce_view_motion(raw)


def coerce_view_motion(raw) -> dict:
    turn = str(raw.get("turn") or "").strip().lower() if isinstance(raw, dict) else ""
    move = str(raw.get("move") or "").strip().lower() if isinstance(raw, dict) else ""
    # "stated" records whether the VLM actually made a motion statement. A reply in which
    # neither field parsed still yields none/none, but that is a protocol default, not
    # evidence: consumers must not read it as "the camera did not move".
    return {
        "turn": turn if turn in TURNS else "none",
        "move": move if move in MOVES else "none",
        "stated": turn in TURNS or move in MOVES,
        "turn_stated": turn in TURNS,
        "move_stated": move in MOVES,
    }


__all__ = [
    "BEARINGS",
    "MOVES",
    "OBSERVE_VIEW_PROMPT",
    "PAIR_RELS",
    "PROBE_PAIRS_PROMPT",
    "PROBE_PAIR_CROSS_PROMPT",
    "TURNS",
    "VIEW_MOTION_PROMPT",
    "coerce_pair_probes",
    "coerce_view_motion",
    "coerce_view_observation",
    "estimate_view_motion",
    "observe_view",
    "probe_pair_cross",
    "probe_pairs",
]
