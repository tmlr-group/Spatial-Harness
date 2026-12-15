"""Five authentic MindCube TinyBench multi-view spatial reasoning cases.

Each case pairs real RGB multi-view photos from MindCube (MIT License, MLL-Lab/MindCube)
with its official grounded cognitive map (`objects` + `views`) and the stateful
`MuJoCoSpatialExecutor` Python tool sequence used by Spatial Harness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

IMG_ROOT = Path(__file__).resolve().parent / "sample_images"


def _view_paths(folder: str, count: int) -> list[tuple[str, str]]:
    return [(str(IMG_ROOT / folder / f"view_{i}.jpg"), f"Image {i}") for i in range(1, count + 1)]


PRESET_CASES: list[dict[str, Any]] = [
    {
        "id": "case1_among_classroom",
        "short_label": "1. Classroom (Behind)",
        "mindcube_id": "among_35122ec333dc84cf223ea366c3ad968dfece8ca02e57a8c241819837583f76f0_q2_2_1",
        "title": "Case 1: Classroom Behind-Observer (MindCube Among)",
        "setting": "Among · 4 Real Views",
        "question": (
            "Four images show the table with black clothes from front, left, back, and right. "
            "If you stand at the same spot and facing the same direction as Image 3, what is behind you?"
        ),
        "choices": ["A. Classroom seating area", "B. Lectern", "C. White board", "D. Door"],
        "answer": "C. White board",
        "naive_failure": (
            "Without an explicit 3D frame, VLMs frequently confuse Image 1 and Image 3's opposite "
            "headings and answer 'Classroom seating area' (what is *in front* of Image 3)."
        ),
        "input_images": _view_paths("case4_among_classroom", 4),
        "cognitive_map": {
            "objects": [
                {"name": "table with black clothes", "position": [5, 5]},
                {"name": "classroom seating area", "position": [5, 8]},
                {"name": "lectern", "position": [2, 5]},
                {"name": "white board", "position": [5, 2]},
                {"name": "door", "position": [8, 5]},
            ],
            "views": [
                {"name": "Image 1", "position": [5, 6], "facing": "up"},
                {"name": "Image 2", "position": [4, 5], "facing": "right"},
                {"name": "Image 3", "position": [5, 4], "facing": "down"},
                {"name": "Image 4", "position": [6, 5], "facing": "left"},
            ],
        },
        "turns": [
            {
                "label": "Turn 1 · Align Virtual Camera with Image 3",
                "thought": "Place the MuJoCo camera at Image 3's pose ([5, 4], facing down) to verify our starting view matches Image 3.",
                "code": (
                    'mujoco_sim.set_camera([5, 4], "down")\n'
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("set_camera", ([5, 4], "down")),
                ],
                "reasoning": (
                    "Confirmed: looking down from `[5, 4]` renders **table with black clothes** and "
                    "**classroom seating area** ahead — matching real photo Image 3."
                ),
            },
            {
                "label": "Turn 2 · Turn 180° to Inspect Behind (State Persists)",
                "thought": "Camera state persists across calls — rotate 180° in place and capture what is directly behind Image 3.",
                "code": (
                    "mujoco_sim.turn_around()\n"
                    "img = mujoco_sim.capture_image()\n"
                    "dists = mujoco_sim.get_distances()"
                ),
                "actions": [
                    ("turn_around", ()),
                ],
                "reasoning": (
                    "MuJoCo renders **white board** dead-center at `2.00m`. "
                    "Grounded answer verified: **C. White board**."
                ),
            },
        ],
    },
    {
        "id": "case2_among_pink_bottle",
        "short_label": "2. Bedroom (Walk+Dist)",
        "mindcube_id": "among_group458_q0_2_3",
        "title": "Case 2: Turn Right & Walk Forward — Distance Check (MindCube Among)",
        "setting": "Among · 4 Real Views",
        "question": (
            "Four images show the pink bottle from front, left, back, and right. "
            "Standing at Image 1, if you turn right and move forward, will you get closer to the pink plush toy and headboard?"
        ),
        "choices": ["A. Yes", "B. No"],
        "answer": "A. Yes",
        "naive_failure": (
            "Pure VLM reasoning has to mentally track both a 90° rotation and a forward translation "
            "across 4 cluttered bedroom views, often guessing near 50% chance."
        ),
        "input_images": _view_paths("case2_among_pink_bottle", 4),
        "cognitive_map": {
            "objects": [
                {"name": "pink bottle", "position": [5, 5]},
                {"name": "closet and door", "position": [5, 8]},
                {"name": "white wall", "position": [2, 5]},
                {"name": "window and blue curtain", "position": [5, 2]},
                {"name": "pink plush toy and headboard", "position": [8, 5]},
            ],
            "views": [
                {"name": "Image 1", "position": [5, 6], "facing": "up"},
                {"name": "Image 2", "position": [4, 5], "facing": "right"},
                {"name": "Image 3", "position": [5, 4], "facing": "down"},
                {"name": "Image 4", "position": [6, 5], "facing": "left"},
            ],
        },
        "turns": [
            {
                "label": "Turn 1 · Measure Initial Distance at Image 1",
                "thought": "Align camera with Image 1 ([5, 6], facing up) and query the exact metric distance to the pink plush toy and headboard.",
                "code": (
                    'mujoco_sim.set_camera([5, 6], "up")\n'
                    'd_before = mujoco_sim.get_distances()["pink plush toy and headboard"]\n'
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("set_camera", ([5, 6], "up")),
                ],
                "reasoning": (
                    "Exact initial distance to **pink plush toy and headboard** at `[5, 6]` is **`3.16m`**."
                ),
            },
            {
                "label": "Turn 2 · Execute Turn Right + Walk Forward & Re-Measure",
                "thought": "Execute turn_right() and move_forward(1.0) in MuJoCo, then compare the updated distance.",
                "code": (
                    "mujoco_sim.turn_right()\n"
                    "mujoco_sim.move_forward(1.0)\n"
                    'd_after = mujoco_sim.get_distances()["pink plush toy and headboard"]\n'
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("turn_right", ()),
                    ("move_forward", (1.0,)),
                ],
                "reasoning": (
                    "Distance drops **`3.16m → 2.24m`** and **pink plush toy and headboard** enters direct view. "
                    "Verified answer: **A. Yes**."
                ),
            },
        ],
    },
    {
        "id": "case3_rotation_door",
        "short_label": "3. Office (180°+Right)",
        "mindcube_id": "rotation_group000_q3_6",
        "title": "Case 3: Compound 180° + Right-Hand Query (MindCube Rotation)",
        "setting": "Rotation · 3 Real Views",
        "question": (
            "Image 2 is 90° clockwise from Image 1; Image 3 is another 90° clockwise. "
            "Standing at Image 3 and turning 180° around, what is to your right?"
        ),
        "choices": ["A. Door", "B. Two chairs", "C. Chair and white board"],
        "answer": "A. Door",
        "naive_failure": (
            "Chaining 'Image 3 → turn 180° → look right' frequently causes left/right sign-flip errors "
            "in text-only CoT, picking 'Two chairs' or 'Chair and white board'."
        ),
        "input_images": _view_paths("case1_rotation_door", 3),
        "cognitive_map": {
            "objects": [
                {"name": "chair and white board", "position": [3, 5]},
                {"name": "door", "position": [5, 3]},
                {"name": "two chairs", "position": [7, 5]},
            ],
            "views": [
                {"name": "Image 1", "position": [5, 5], "facing": "left"},
                {"name": "Image 2", "position": [5, 5], "facing": "up"},
                {"name": "Image 3", "position": [5, 5], "facing": "right"},
            ],
        },
        "turns": [
            {
                "label": "Turn 1 · Start at Image 3 & Turn 180° Around",
                "thought": "Set camera to Image 3 ([5, 5], facing right) and execute turn_around() to face the opposite direction.",
                "code": (
                    'mujoco_sim.set_camera([5, 5], "right")\n'
                    "mujoco_sim.turn_around()\n"
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("set_camera", ([5, 5], "right")),
                    ("turn_around", ()),
                ],
                "reasoning": (
                    "After turning 180°, camera faces `left` (`yaw=180°`) directly at **chair and white board**."
                ),
            },
            {
                "label": "Turn 2 · Turn Right 90° to Inspect Right-Hand Side",
                "thought": "From the persisted facing='left' pose, turn right 90° so whatever was on our right is now centered in view.",
                "code": (
                    "mujoco_sim.turn_right()\n"
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("turn_right", ()),
                ],
                "reasoning": (
                    "Turning right faces `up` (`yaw=90°`), placing **door** dead-center at `2.00m`. "
                    "Verified answer: **A. Door**."
                ),
            },
        ],
    },
    {
        "id": "case4_among_camera_motion",
        "short_label": "4. Living Room (Motion)",
        "mindcube_id": "among_group603_q1_1_2",
        "title": "Case 4: Cross-View Camera Trajectory (MindCube Among)",
        "setting": "Among · 2 Real Views",
        "question": (
            "Based on these two views showing the same scene around the red bottle: "
            "in which direction did the camera move from View 1 to View 2?"
        ),
        "choices": [
            "A. Directly left",
            "B. Diagonally forward and right",
            "C. Directly right",
            "D. Diagonally forward and left",
        ],
        "answer": "B. Diagonally forward and right",
        "naive_failure": (
            "VLMs often confuse object-centric rotation with camera translation and answer "
            "'Diagonally forward and left' (the opposite lateral direction)."
        ),
        "input_images": _view_paths("case3_among_camera_motion", 2),
        "cognitive_map": {
            "objects": [
                {"name": "red bottle", "position": [5, 5]},
                {"name": "gray-green tufted backrest", "position": [5, 8]},
                {"name": "curtain", "position": [2, 5]},
                {"name": "TV and electric fan", "position": [5, 2]},
                {"name": "wall and door", "position": [8, 5]},
            ],
            "views": [
                {"name": "View 1", "position": [4, 5], "facing": "right"},
                {"name": "View 2", "position": [5, 6], "facing": "up"},
            ],
        },
        "turns": [
            {
                "label": "Turn 1 · Query Relative Camera Motion & Render View 1",
                "thought": "Call describe_camera_motion('View 1', 'View 2') to compute exact displacement in View 1's local frame.",
                "code": (
                    'motion = mujoco_sim.describe_camera_motion("View 1", "View 2")\n'
                    'mujoco_sim.set_camera([4, 5], "right")\n'
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("describe_camera_motion", ("View 1", "View 2")),
                    ("set_camera", ([4, 5], "right")),
                ],
                "reasoning": (
                    "`describe_camera_motion` returns exact local translation: **Diagonally forward and right**."
                ),
            },
            {
                "label": "Turn 2 · Jump to View 2 to Verify Target Perspective",
                "thought": "Move the MuJoCo camera to View 2 ([5, 6], facing up) to visually confirm it matches real Image 2.",
                "code": (
                    'mujoco_sim.set_camera([5, 6], "up")\n'
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("set_camera", ([5, 6], "up")),
                ],
                "reasoning": (
                    "View 2 shows **red bottle** in front of **TV and electric fan**, matching Image 2. "
                    "Verified answer: **B. Diagonally forward and right**."
                ),
            },
        ],
    },
    {
        "id": "case5_rotation_double_left",
        "short_label": "5. Bathroom (Double Left)",
        "mindcube_id": "rotation_group025_q1_4",
        "title": "Case 5: Double 90° Left Mental Rotation (MindCube Rotation)",
        "setting": "Rotation · 3 Real Views",
        "question": (
            "Image 2 is 90° clockwise from Image 1; Image 3 is another 90° clockwise. "
            "Standing at Image 1, turn 90° left — what is now to your left?"
        ),
        "choices": ["A. sink", "B. wooden frame mirror", "C. door"],
        "answer": "C. door",
        "naive_failure": (
            "Turning left from Image 1 faces the *unobserved* fourth wall, causing pure VLMs to lose "
            "orientation before applying the second 'to your left' check."
        ),
        "input_images": _view_paths("case5_rotation_double_left", 3),
        "cognitive_map": {
            "objects": [
                {"name": "sink", "position": [3, 5]},
                {"name": "wooden frame mirror", "position": [5, 3]},
                {"name": "door", "position": [7, 5]},
            ],
            "views": [
                {"name": "Image 1", "position": [5, 5], "facing": "left"},
                {"name": "Image 2", "position": [5, 5], "facing": "up"},
                {"name": "Image 3", "position": [5, 5], "facing": "right"},
            ],
        },
        "turns": [
            {
                "label": "Turn 1 · Align with Image 1 & Turn 90° Left",
                "thought": "Start at Image 1 ([5, 5], facing left) and execute the first 90° left turn.",
                "code": (
                    'mujoco_sim.set_camera([5, 5], "left")\n'
                    "mujoco_sim.turn_left()\n"
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("set_camera", ([5, 5], "left")),
                    ("turn_left", ()),
                ],
                "reasoning": (
                    "Camera now faces `down` (`yaw=270°`) toward the unobserved wall (zero objects in view, "
                    "yet MuJoCo preserves exact heading)."
                ),
            },
            {
                "label": "Turn 2 · Turn 90° Left Again to Inspect What Lies Left",
                "thought": "Turn left 90° once more from the persisted heading to view whatever is on our left.",
                "code": (
                    "mujoco_sim.turn_left()\n"
                    "img = mujoco_sim.capture_image()"
                ),
                "actions": [
                    ("turn_left", ()),
                ],
                "reasoning": (
                    "Turning left again aligns camera to `right` (`yaw=0°`), revealing **door** dead-center at `2.00m`. "
                    "Verified answer: **C. door**."
                ),
            },
        ],
    },
]
