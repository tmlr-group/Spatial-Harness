"""Camera-pose-from-text logic for the ``extract_camera_poses`` tool.

Pure functions behind ``SpatialReasoningToolGroup.extract_camera_poses``. Text is the reliable
source for camera pose in spatial-reasoning scenes: stated turns/viewpoints are trusted wherever
the text provides them, and vision-derived poses supplement individual components the
text does not state (see ``factories.build_pose_hypotheses``). Extraction itself is one dedicated LLM
call — no regex/text heuristics here; the only code around the call is schema validation
(``coerce_camera_poses``). Everything is expressed RELATIVE to image 0, which is the anchor
(faces "up", sits at the origin).
"""

from __future__ import annotations

import math
import re

from alphaapollo.utils.json_extract import UNREADABLE_REPLIES, extract_json_or_empty

# Orbit-viewpoint convention (that of the dataset's annotated cognitive maps): a stated
# "front/left/back/right view" puts the camera on that side of the object, looking at it.
# Facing yaw right=0 CCW-positive; offset is the camera cell relative to the object centre
# (+x right, +y down). These tables are convention constants applied to what the LLM
# transcribes: the LLM reads the language, the code does the arithmetic.
_VIEW_FACING = {"front": 90.0, "back": 270.0, "left": 0.0, "right": 180.0}
_VIEW_OFFSET = {"front": (0.0, 1.0), "back": (0.0, -1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}


def _poses_from_viewpoints(words, n_images: int) -> list[dict]:
    ws = [str(w).strip().lower() for w in (words or [])]
    if len(ws) != n_images or any(w not in _VIEW_FACING for w in ws):
        return []
    f0, (ox0, oy0) = _VIEW_FACING[ws[0]], _VIEW_OFFSET[ws[0]]
    # Re-express BOTH displacement and heading in the anchor chart (frame 0
    # faces up). Subtracting the origin alone leaves positions in object axes.
    angle = math.radians(90.0 - f0)
    c, s = math.cos(angle), math.sin(angle)
    poses = []
    for i in range(1, n_images):
        dx, dy = _VIEW_OFFSET[ws[i]][0] - ox0, _VIEW_OFFSET[ws[i]][1] - oy0
        poses.append(
            {
                "view_idx": i,
                "yaw_deg": (_VIEW_FACING[ws[i]] - f0) % 360.0,
                "dx": round(c * dx + s * dy, 12),
                "dy": round(-s * dx + c * dy, 12),
            }
        )
    return poses


def _finite_number(value):
    """Unknown, nonfinite and booleans are never measured pose components."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _poses_from_turns(turns) -> list[dict]:
    """Accumulate consecutive turns; only explicit all-prefix in-place means origin."""
    poses, cumulative = [], 0.0
    stationary_prefix = True
    for i, turn in enumerate(turns if isinstance(turns, list) else [], 1):
        t = turn if isinstance(turn, dict) else {}
        stationary_prefix = stationary_prefix and t.get("in_place") is True
        deg = _finite_number(t.get("deg"))
        direction = str(t.get("dir") or "").strip().lower()
        valid = (
            deg is not None
            and deg >= 0
            and direction in ("left", "counterclockwise", "ccw", "right", "clockwise", "cw")
        )
        if not valid:
            cumulative = None
        elif cumulative is not None:
            cumulative += -deg if direction in ("right", "clockwise", "cw") else deg
        entry = {"view_idx": i}
        if cumulative is not None:
            entry["yaw_deg"] = cumulative % 360.0
        if stationary_prefix:
            entry.update(dx=0.0, dy=0.0)
        elif t.get("in_place") is True:
            # This step states equality with the preceding camera position,
            # not equality with the unknown frame-0 origin.
            entry["in_place"] = True
        if len(entry) > 1:
            poses.append(entry)
    return poses


CAMERA_PATTERN_PROMPT = """Read the text and decide which ONE pattern it uses to state how the images/cameras were taken. Reply with a single letter.

There are {n_images} images.

Text:
{text}

A: one viewpoint word is named for EVERY image, e.g. "showing the bottle from different viewpoints (front, left, back, and right)" — a per-image list with exactly {n_images} words. A phrase like "three different viewpoints" WITHOUT such a list is NOT A.
B: the text states consecutive camera turns without stated translation (turn alone does NOT imply in-place), e.g. "image 2 was taken after turning the camera 90 degrees right; for image 3 it was turned another 90 degrees right".
C: the text gives explicit camera positions/rotations in some other form, including ANY mixed sequence of translation and turns. Preserve cumulative position relative to image 0.
D: the text says nothing about how the images were taken. (A hypothetical move inside the question being asked — "If I am standing ... then I turn right and move forward" — is NOT camera information.)

Reply with exactly one letter: A, B, C or D."""

VIEWPOINTS_PROMPT = """The text names one viewpoint word per image. TRANSCRIBE them in image order — no arithmetic, no interpretation.

There are {n_images} images.

Text:
{text}

Return ONLY: {{"viewpoints": ["front", "left", "back", "right"]}}  (example shape; use the words the text states, one per image, chosen from front/left/back/right)
Output the JSON object and nothing else."""

TURNS_PROMPT = """The text states how the camera turned between consecutive images. TRANSCRIBE each stated turn, in the order stated — "turned ANOTHER N degrees" is an additional entry. A hypothetical turn inside the question being asked ("If I am standing... then I turn ...") is NOT a camera turn; never include it.

There are {n_images} images, so there are at most {n_images} - 1 turns.

Text:
{text}

Return ONLY: {{"turns": [{{"deg": 90, "dir": "right"}}, {{"deg": 90, "dir": "right"}}]}}  (example shape; one entry per stated turn, in order)
Add "in_place": true to a turn ONLY when the text explicitly says that transition did not change camera position; otherwise omit it. A turn alone does not state translation. Keep every consecutive transition in order; unknown degrees/direction may be null.
Output the JSON object and nothing else."""

POSES_PROMPT = """Extract each camera's pose RELATIVE to the first image (image 0) from the text.

There are {n_images} images, indexed from 0 in the order written.

Text:
{text}

Per non-first image: "yaw_deg" (counter-clockwise positive — a left turn adds, a right turn subtracts), "dx","dy" (grid cells, +dx right, +dy down). Omit EACH component not stated or derivable from the text; never guess zero. Explicit same position AS IMAGE 0 gives dx=dy=0. An in-place turn relative to the PREVIOUS image preserves its accumulated position, which may be nonzero or unknown; it does NOT reset to image 0. Mixed translation/turn sequences must retain accumulated position. Also set "in_place": true whenever the text explicitly states this camera stayed at the PREVIOUS image position, even if that accumulated position is unknown.
Return ONLY: {{"poses": [{{"view_idx": int, "yaw_deg": number, "dx": number, "dy": number}}]}}
Omit image 0 and images the text does not describe. Output the JSON object and nothing else."""


def coerce_camera_poses(items, n_images: int) -> list[dict]:
    """Keep well-formed per-image pose hints for images 1..n-1 (image 0 is the fixed anchor).

    Only fields the text actually stated survive — an absent or unparseable field stays
    ABSENT instead of being backfilled to 0.0 (a missing value is not a measured zero). Downstream
    consumers must preserve these partial measurements."""
    out: list[dict] = []
    seen: set[int] = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        index = _finite_number(item.get("view_idx"))
        if index is None or not index.is_integer():
            continue
        idx = int(index)
        if not (1 <= idx < n_images) or idx in seen:
            continue
        entry: dict = {"view_idx": idx}
        for key in ("yaw_deg", "dx", "dy"):
            if key in item:
                value = _finite_number(item[key])
                if value is not None:
                    entry[key] = value
        if item.get("in_place") is True:
            entry["in_place"] = True
        if len(entry) > 1:
            seen.add(idx)
            out.append(entry)
    return out


def _pattern_letter(reply: str) -> str:
    """The A-D letter of a classification reply.

    Letters are matched case-sensitively, so the article in "B (a turn sequence)" is not
    read as pattern A. A reply that opens with a letter gives that letter (unless it is the
    article of "A turn ..."); otherwise the last standalone one (the conclusion of a
    reasoned reply). A reply that names no letter reads as pattern D (no camera
    information) and is recorded in ``UNREADABLE_REPLIES``."""
    reply = re.sub(r"<think>.*?</think>", "", str(reply or ""), flags=re.DOTALL).strip()
    opening = re.match(r"[\s\"'(*]*([ABCD])(?![A-Za-z])(?!\s+[a-z])", reply)
    if opening:
        return opening.group(1)
    letters = re.findall(r"\b([ABCD])\b", reply)
    if not letters:
        UNREADABLE_REPLIES.append(f"camera pattern reply names no letter A-D: {reply[:200]!r}")
        return "D"
    return letters[-1]


def extract_camera_poses(text: str, n_images: int, llm) -> tuple[list[dict], str | None]:
    """Text → (per-image camera pose hints relative to image 0, classified pattern letter).

    Two LLM calls, classify then transcribe, so that each call is one simple language
    task: call 1 classifies the stated pattern (viewpoint list / turn sequence /
    explicit poses / nothing); call 2 transcribes with the pattern-specific prompt. All
    convention arithmetic (word→facing/offset tables, cumulative turns) is code, behind the
    schema. The pattern letter (A|B|C|D, None when extraction was skipped) feeds the
    capture-semantics adapter — every classified pattern describes camera placement around
    ONE scene, so A/B/C imply a declared-static world.
    """
    n = int(n_images or 0)
    if not text or not text.strip() or n <= 1:
        return [], None
    kind = str(llm.get_action_from_gpt(CAMERA_PATTERN_PROMPT.format(text=text, n_images=n)) or "")
    letter = _pattern_letter(kind)
    if letter == "D":
        return [], "D"
    if letter == "A":
        raw = extract_json_or_empty(llm.get_action_from_gpt(VIEWPOINTS_PROMPT.format(text=text, n_images=n)))
        return coerce_camera_poses(_poses_from_viewpoints(raw.get("viewpoints"), n), n), "A"
    if letter == "B":
        raw = extract_json_or_empty(llm.get_action_from_gpt(TURNS_PROMPT.format(text=text, n_images=n)))
        return coerce_camera_poses(_poses_from_turns(raw.get("turns")), n), "B"
    raw = extract_json_or_empty(llm.get_action_from_gpt(POSES_PROMPT.format(text=text, n_images=n)))
    return coerce_camera_poses(raw.get("poses", []), n), "C"


__all__ = [
    "CAMERA_PATTERN_PROMPT",
    "POSES_PROMPT",
    "TURNS_PROMPT",
    "VIEWPOINTS_PROMPT",
    "coerce_camera_poses",
    "extract_camera_poses",
]
