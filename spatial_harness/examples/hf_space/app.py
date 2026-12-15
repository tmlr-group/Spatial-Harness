"""Spatial Harness (NeurIPS 2026) — Interactive MuJoCo Demo.

Single-page 1 -> 2 -> 3 walkthrough on 5 authentic MindCube multi-view scenes:
  1. Real Photos -> Compiled 3D World State (mapping every Image 1..N camera pose)
  2. Agent Closed-Loop Execution (Turn 1 -> Turn 2 Python code + MuJoCo renders)
  3. Try It Yourself on the exact same scene (D-Pad + Live Python Spatial REPL)
"""

from __future__ import annotations

import inspect
import io
import json
import math
import os
import re
import sys
import tempfile
import traceback
import types as _types
from pathlib import Path
from typing import Any

# Auto-select offscreen OpenGL backend before importing MuJoCo.
os.environ.setdefault(
    "MUJOCO_GL",
    "glfw"
    if sys.platform == "darwin"
    else ("egl" if os.path.exists("/dev/nvidia0") or os.path.exists("/dev/dri/renderD128") else "osmesa"),
)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR if (THIS_DIR / "alphaapollo").exists() else THIS_DIR.parents[2]
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Lightweight package stubs so MuJoCoSpatialExecutor runs without ray/torch/omegaconf.
for _pkg in (
    "alphaapollo",
    "alphaapollo.core",
    "alphaapollo.core.tools",
    "alphaapollo.core.environments",
    "alphaapollo.core.environments.spatial_reasoning",
):
    if _pkg not in sys.modules:
        _m = _types.ModuleType(_pkg)
        _m.__path__ = [str(REPO_ROOT / Path(*_pkg.split(".")))]
        sys.modules[_pkg] = _m

import cv2
import gradio as gr
import numpy as np
from PIL import Image

from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor
from presets import IMG_ROOT, PRESET_CASES

CASE_BY_LABEL = {c["short_label"]: c for c in PRESET_CASES}
OUT_ROOT = Path(tempfile.mkdtemp(prefix="spatial_harness_demo_"))
_FACING_YAW = {"right": 0.0, "up": 90.0, "left": 180.0, "down": 270.0}
_ROLLOUT_CACHE: dict[str, dict[str, Any]] = {}

APP_CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.section-hdr {
  margin-top: 14px !important;
  padding: 8px 14px;
  border-left: 4px solid #3b82f6;
  background: rgba(59, 130, 246, 0.10);
  border-radius: 0 8px 8px 0;
  font-weight: 600;
  font-size: 1.05rem;
}
.qa-banner {
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 10px;
  padding: 12px 16px;
  background: rgba(30, 41, 59, 0.38);
  margin-bottom: 6px;
}
.turn-box {
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 10px;
  padding: 12px 14px;
  background: rgba(15, 23, 42, 0.35);
}
.verdict-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; }
.verdict-card { border-radius: 10px; padding: 12px 14px; font-size: 0.94rem; line-height: 1.5; }
.verdict-vlm { background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.38); }
.verdict-sh  { background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(34, 197, 94, 0.42); }
.dpad-row { flex-wrap: nowrap !important; gap: 6px !important; }
.dpad-row > button { min-width: 0 !important; flex: 1 1 0 !important; padding: 7px 4px !important; white-space: nowrap !important; }
"""


def _facing_to_yaw(facing: str | float) -> float:
    if isinstance(facing, (int, float)):
        return float(facing)
    return _FACING_YAW.get(str(facing).strip().lower(), 90.0)


def _draw_world_map(
    cogmap: dict[str, Any],
    *,
    show_views: bool = True,
    trail: list[tuple[float, float, float, str]] | None = None,
) -> Image.Image:
    """Render a crisp 2D world-state map with MuJoCo-matched object colors, camera views, and FOV cone."""
    size = 560
    pad = 44
    img = np.full((size, size, 3), 248, dtype=np.uint8)
    scale = (size - 2 * pad) / 9.0

    def to_px(gx: float, gy: float) -> tuple[int, int]:
        return int(pad + gx * scale), int(pad + gy * scale)

    # Subtle grid (0..9)
    for g in range(10):
        x0, y0 = to_px(g, 0)
        x1, y1 = to_px(g, 9)
        cv2.line(img, (x0, y0), (x1, y1), (229, 234, 240), 1)
        x0, y0 = to_px(0, g)
        x1, y1 = to_px(9, g)
        cv2.line(img, (x0, y0), (x1, y1), (229, 234, 240), 1)
        cv2.putText(img, str(g), (to_px(g, 9)[0] - 4, size - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (135, 145, 160), 1)
        cv2.putText(img, str(g), (14, to_px(0, g)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (135, 145, 160), 1)

    # Active camera 60-deg FOV cone (if trail provided)
    if trail:
        cx, cy, yaw_deg, _ = trail[-1]
        px, py = to_px(cx, cy)
        cone_len = int(2.8 * scale)
        pts = [(px, py)]
        for deg in np.linspace(yaw_deg - 30.0, yaw_deg + 30.0, 18):
            rad = math.radians(deg)
            pts.append((int(px + cone_len * math.cos(rad)), int(py - cone_len * math.sin(rad))))
        overlay = img.copy()
        cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], (56, 152, 236))
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)

    # Draw compiled camera viewpoints (Img 1, Img 2, ...) so users see how photos map to 3D poses!
    if show_views:
        views = cogmap.get("views", [])
        # If multiple views share the exact same spot (Rotation), label at arrow tips; otherwise label at arrow tails!
        unique_pos = {(v["position"][0], v["position"][1]) for v in views}
        shared_origin = len(views) > 1 and len(unique_pos) == 1
        v_col = (110, 88, 215) if not trail else (175, 175, 200)
        for v in views:
            vx, vy = v["position"]
            yaw = _facing_to_yaw(v.get("facing", "up"))
            px, py = to_px(vx, vy)
            rad = math.radians(yaw)
            alen = 36 if not trail else 24
            dx, dy = int(alen * math.cos(rad)), int(-alen * math.sin(rad))
            cv2.arrowedLine(img, (px, py), (px + dx, py + dy), v_col, 2, tipLength=0.35)
            cv2.circle(img, (px, py), 5 if not trail else 3, v_col, -1)
            if not trail:
                short_v = v["name"].replace("Image ", "Img ").replace("View ", "V")
                (tw, th), _ = cv2.getTextSize(short_v, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                if shared_origin:
                    tx = int(px + 1.35 * dx) - tw // 2
                    ty = int(py + 1.35 * dy) + th // 2
                else:
                    # Place cleanly behind camera tail so inward-pointing cameras never collide at center!
                    tx = int(px - 0.72 * dx) - tw // 2
                    ty = int(py - 0.72 * dy) + th // 2
                tx = max(pad, min(tx, size - tw - 10))
                ty = max(22, min(ty, size - 22))
                cv2.rectangle(img, (tx - 3, ty - th - 2), (tx + tw + 3, ty + 3), (240, 236, 255), -1)
                cv2.putText(img, short_v, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (82, 58, 195), 1, cv2.LINE_AA)

    # Plot objects with EXACT MuJoCo 3D cylinder colors!
    for obj in cogmap.get("objects", []):
        gx, gy = obj["position"]
        px, py = to_px(gx, gy)
        r, g, b = MuJoCoSpatialExecutor._color_for(obj["name"])
        col = (int(r * 255), int(g * 255), int(b * 255))
        cv2.circle(img, (px, py), 12, col, -1)
        cv2.circle(img, (px, py), 12, (35, 42, 54), 2)

        words = obj["name"].split()
        lines, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > 15:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            lines.append(cur)
        max_tw = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)[0][0] for ln in lines)

        if 3 <= gx <= 6 and 3 <= gy <= 6:
            lx = px + 15 if gx <= 5 else max(pad, px - max_tw - 15)
            ly0 = py - 8 if len(lines) > 1 else py + 4
        else:
            lx = px + 15 if px + 18 + max_tw < size - 10 else max(pad, px - max_tw - 15)
            ly0 = py - 14 - (len(lines) - 1) * 14 if gy >= 8 else (py + 22 if gy <= 1 else py + 4)

        for li, ln in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)
            ly = ly0 + li * 15
            cv2.rectangle(img, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 3), (248, 248, 248), -1)
            cv2.putText(img, ln, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (28, 34, 46), 1, cv2.LINE_AA)

    # Plot live sandbox camera trajectory if provided
    if trail:
        for idx, (cx, cy, yaw_deg, tag) in enumerate(trail):
            px, py = to_px(cx, cy)
            rad = math.radians(yaw_deg)
            dx, dy = int(34 * math.cos(rad)), int(-34 * math.sin(rad))
            is_last = idx == len(trail) - 1
            color = (22, 114, 196) if is_last else (160, 174, 190)
            if idx > 0:
                ppx, ppy = to_px(trail[idx - 1][0], trail[idx - 1][1])
                if (ppx, ppy) != (px, py):
                    cv2.line(img, (ppx, ppy), (px, py), (165, 184, 205), 2, cv2.LINE_AA)
            cv2.arrowedLine(img, (px, py), (px + dx, py + dy), color, 3 if is_last else 2, tipLength=0.35)
            cv2.circle(img, (px, py), 6 if is_last else 4, color, -1)
            if is_last:
                tx = max(pad, min(int(px + 1.25 * dx) - 14, size - 48))
                ty = max(24, min(int(py + 1.25 * dy) + 5, size - 24))
                cv2.putText(img, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)

    return Image.fromarray(img)


def _compute_case_data(short_label: str) -> dict[str, Any]:
    """Run all turns for a preset case once in MuJoCo and cache renders + metadata."""
    if short_label in _ROLLOUT_CACHE:
        return _ROLLOUT_CACHE[short_label]

    case = CASE_BY_LABEL[short_label]
    case_out = OUT_ROOT / case["id"]
    case_out.mkdir(parents=True, exist_ok=True)
    sim = MuJoCoSpatialExecutor({"output_dir": str(case_out)})

    turn_results: list[dict[str, Any]] = []
    try:
        sim.set_cognitive_map(case["cognitive_map"])
        for turn in case["turns"]:
            motion_str = None
            for fn_name, args in turn["actions"]:
                res = getattr(sim, fn_name)(*args)
                if fn_name == "describe_camera_motion":
                    motion_str = str(res)
            img_path = sim.capture_image()
            pose = sim.get_current_view()
            meta = dict(getattr(sim, "_last_capture_metadata", {}) or {})
            dists = sim.get_distances()
            turn_results.append(
                {
                    "label": turn["label"],
                    "thought": turn["thought"],
                    "code": turn["code"],
                    "reasoning": turn["reasoning"],
                    "img_path": img_path,
                    "pose": pose,
                    "objects_in_view": meta.get("objects_in_view", []),
                    "distances": dists,
                    "motion": motion_str,
                }
            )
    finally:
        sim.disconnect()

    data = {
        "case": case,
        "overview_map": _draw_world_map(case["cognitive_map"], show_views=True, trail=None),
        "turns": turn_results,
    }
    _ROLLOUT_CACHE[short_label] = data
    return data


def _format_turn_md(t: dict[str, Any]) -> str:
    visible = ", ".join(f"**{o['name']}** (`{o['distance']:.1f}m`)" for o in t["objects_in_view"]) or "_none (empty wall)_"
    motion_line = f"- **`describe_camera_motion`:** **{t['motion']}**\n" if t["motion"] else ""
    dists_str = ", ".join(f"`{k}`: {v:.2f}m" for k, v in sorted(t["distances"].items(), key=lambda kv: kv[1]))
    return (
        f"#### {t['label']}\n"
        f"**Thought:** _{t['thought']}_\n\n"
        f"- **Camera Pose:** `[{t['pose']['location'][0]:.1f}, {t['pose']['location'][1]:.1f}]`, `yaw={t['pose']['rotation'][1]:.0f}°`\n"
        f"- **Objects in View:** {visible}\n"
        f"{motion_line}"
        f"- **Exact Distances:** {dists_str}\n"
        f"- **Observation:** {t['reasoning']}"
    )


# --- Live Interactive Sandbox (Section 3 — synced to selected scene) ---
_sb_sim: MuJoCoSpatialExecutor | None = None
_sb_cogmap: dict[str, Any] = PRESET_CASES[0]["cognitive_map"]
_sb_trail: list[tuple[float, float, float, str]] = []

DEFAULT_REPL_CODE = """# Drive the MuJoCo camera directly on this scene!
mujoco_sim.turn_around()
mujoco_sim.move_forward(1.0)
print("Pose:", mujoco_sim.get_current_view())
print("Distances:", mujoco_sim.get_distances())
"""


def _get_sb_sim() -> MuJoCoSpatialExecutor:
    global _sb_sim
    if _sb_sim is None:
        _sb_sim = MuJoCoSpatialExecutor({"output_dir": str(OUT_ROOT / "sandbox")})
    return _sb_sim


def _sb_render(action_note: str, stdout_text: str = ""):
    sim = _get_sb_sim()
    img_path = sim.capture_image()
    pose = sim.get_current_view()
    meta = dict(getattr(sim, "_last_capture_metadata", {}) or {})
    dists = sim.get_distances()
    map_img = _draw_world_map(_sb_cogmap, show_views=True, trail=_sb_trail[-4:])
    visible = ", ".join(f"{o['name']} ({o['distance']:.1f}m)" for o in meta.get("objects_in_view", [])) or "none"
    dists_str = ", ".join(f"{k}: {v:.2f}m" for k, v in sorted(dists.items(), key=lambda kv: kv[1]))
    status = (
        f"**Action:** `{action_note}` &nbsp;|&nbsp; "
        f"**Pose:** `[{pose['location'][0]:.1f}, {pose['location'][1]:.1f}] yaw={pose['rotation'][1]:.0f}°` &nbsp;|&nbsp; "
        f"**In View:** `{visible}`  \n"
        f"**Exact Distances:** {dists_str}"
    )
    return img_path, map_img, status, stdout_text


def sb_load_cogmap(cogmap: dict[str, Any], note_prefix: str = "Synced scene"):
    global _sb_cogmap, _sb_trail
    _sb_cogmap = cogmap
    sim = _get_sb_sim()
    sim.set_cognitive_map(cogmap)
    v0 = cogmap["views"][0]
    sim.set_camera(v0["position"], v0["facing"])
    pose = sim.get_current_view()
    _sb_trail = [(pose["location"][0], pose["location"][1], pose["rotation"][1], "Cam")]
    return _sb_render(
        f'{note_prefix} ({v0["name"]} at {v0["position"]}, facing "{v0["facing"]}")',
        f"Scene ready: {len(cogmap['objects'])} objects, {len(cogmap['views'])} camera views.",
    )


def on_select_case(short_label: str):
    data = _compute_case_data(short_label)
    case = data["case"]
    t1, t2 = data["turns"][0], data["turns"][1]

    choices_html = " &nbsp; ".join(
        f"<code style='padding:2px 6px;border-radius:4px;background:rgba(148,163,184,0.18)'>{c}</code>"
        for c in case["choices"]
    )
    question_html = (
        f"<div class='qa-banner'>"
        f"<div style='font-size:0.84rem;opacity:0.75;margin-bottom:3px'>{case['setting']} · MindCube Benchmark Sample</div>"
        f"<div style='font-size:1.05rem;font-weight:600;margin-bottom:6px'>{case['question']}</div>"
        f"<div style='font-size:0.9rem'><b>Choices:</b> {choices_html}</div>"
        f"</div>"
    )

    naive_html = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", case["naive_failure"])
    verdict_html = (
        f"<div class='verdict-grid'>"
        f"<div class='verdict-card verdict-vlm'>"
        f"<b>❌ Without Physics Engine (Pure VLM Mental Rotation):</b><br/>{naive_html}"
        f"</div>"
        f"<div class='verdict-card verdict-sh'>"
        f"<b>✅ With Spatial Harness (MuJoCo Physically Verified):</b> "
        f"<code style='padding:2px 7px;border-radius:4px;white-space:nowrap;background:rgba(34,197,94,0.22)'>{case['answer']}</code><br/>"
        f"Zero mental-rotation guesswork — camera transformations executed deterministically in <b>2 Python turns</b>."
        f"</div></div>"
    )

    world_json = json.dumps(case["cognitive_map"], indent=2)
    sb_img, sb_map, sb_status, sb_out = sb_load_cogmap(case["cognitive_map"], f"Loaded {case['short_label']}")

    return (
        question_html,
        case["input_images"],
        data["overview_map"],
        world_json,
        _format_turn_md(t1),
        t1["code"],
        t1["img_path"],
        _format_turn_md(t2),
        t2["code"],
        t2["img_path"],
        verdict_html,
        sb_img,
        sb_map,
        sb_status,
        sb_out,
        world_json,
    )


def sb_step(action: str):
    sim = _get_sb_sim()
    if sim.mj_map is None:
        sb_load_cogmap(PRESET_CASES[0]["cognitive_map"])
    actions = {
        "turn_left": lambda: sim.turn_left(),
        "turn_right": lambda: sim.turn_right(),
        "turn_around": lambda: sim.turn_around(),
        "rotate_left_45": lambda: sim.rotate_left(45),
        "rotate_right_45": lambda: sim.rotate_right(45),
        "move_forward": lambda: sim.move_forward(1.0),
        "move_backward": lambda: sim.move_backward(1.0),
        "move_left": lambda: sim.move_left(1.0),
        "move_right": lambda: sim.move_right(1.0),
    }
    actions[action]()
    pose = sim.get_current_view()
    _sb_trail.append((pose["location"][0], pose["location"][1], pose["rotation"][1], "Cam"))
    return _sb_render(f"mujoco_sim.{action}()", f"Executed mujoco_sim.{action}() -> pose={pose}")


def sb_apply_json(custom_json: str):
    try:
        cogmap = json.loads(custom_json)
    except json.JSONDecodeError as exc:
        return gr.update(), gr.update(), f"**JSON Error:** `{exc}`", f"JSONDecodeError: {exc}"
    return sb_load_cogmap(cogmap, "Applied custom JSON")


def sb_run_python(code: str):
    sim = _get_sb_sim()
    if sim.mj_map is None:
        sb_load_cogmap(PRESET_CASES[0]["cognitive_map"])
    buf = io.StringIO()
    safe_builtins = {
        "print": lambda *a, **kw: print(*a, file=buf, **kw),
        "len": len,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "sum": sum,
        "sorted": sorted,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "dict": dict,
        "list": list,
        "tuple": tuple,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
    }
    sandbox = {"__builtins__": safe_builtins, "mujoco_sim": sim, "math": math, "json": json}
    try:
        exec(compile(code, "<spatial_repl>", "exec"), sandbox, sandbox)
        out = buf.getvalue().strip() or "(Executed cleanly — no stdout)"
    except Exception:
        out = traceback.format_exc(limit=3)
    pose = sim.get_current_view()
    _sb_trail.append((pose["location"][0], pose["location"][1], pose["rotation"][1], "Cam"))
    return _sb_render("Python REPL execution", out)


def build_demo() -> gr.Blocks:
    blocks_kwargs: dict[str, Any] = {
        "title": "Spatial Harness (NeurIPS 2026) — Interactive MuJoCo Demo",
        "fill_width": True,
    }
    if "css" not in inspect.signature(gr.Blocks.launch).parameters:
        blocks_kwargs["css"] = APP_CSS
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# 🧭 Spatial Harness (NeurIPS 2026) — Executable World States in MuJoCo\n"
            "> **\"Python REPL solved math reasoning; Physics Engines solve spatial reasoning.\"**  \n"
            "MindCube: **52.70% → 71.14% (+18.44%)** with Qwen3.5-27B · "
            "[Paper (arXiv)](https://arxiv.org/abs/2611.11344) · "
            "[GitHub (Apache 2.0)](https://github.com/tmlr-group/Spatial-Harness) · "
            "[Project Page](https://spatial-harness.github.io/)"
        )

        case_radio = gr.Radio(
            choices=[c["short_label"] for c in PRESET_CASES],
            value=PRESET_CASES[0]["short_label"],
            label="Pick an Authentic MindCube Benchmark Scene (1-Click Switch)",
        )

        # ==================== STEP 1: INPUT PHOTOS -> COMPILED 3D WORLD STATE ====================
        gr.HTML("<div class='section-hdr'>① Input Photos → Compiled 3D World State (Every Photo Maps to a Camera Pose)</div>")
        question_html = gr.HTML()
        with gr.Row(equal_height=True):
            input_gallery = gr.Gallery(
                label="Real Multi-View Photos (MindCube)",
                columns=2,
                height="auto",
                object_fit="cover",
                preview=False,
                scale=3,
            )
            overview_map = gr.Image(
                label="Compiled 2D Map (Img 1..N Cameras)",
                type="pil",
                height=420,
                scale=2,
            )

        with gr.Accordion("Inspect Compiled World State JSON (cognitive_map)", open=False):
            compiled_json = gr.Code(language="json", label="cognitive_map")

        # ==================== STEP 2: AGENT CLOSED-LOOP EXECUTION ====================
        gr.HTML(
            "<div class='section-hdr'>② Agent Solves It via Python + Stateful MuJoCo "
            "(Instead of Guessing in Text, Move the Virtual Camera & Look!)</div>"
        )
        gr.Markdown(
            "_Each landmark is compiled into a color-matched 3D proxy cylinder in MuJoCo so the agent can execute arbitrary camera "
            "rotations, translations, and metric distance queries deterministically in milliseconds._"
        )

        with gr.Row(elem_classes=["turn-box"], equal_height=True):
            with gr.Column(scale=3):
                t1_md = gr.Markdown()
                t1_code = gr.Code(label="Turn 1 Python Call", language="python", lines=3)
            t1_img = gr.Image(label="Turn 1 · Live MuJoCo Render", type="filepath", height=270, scale=2)

        with gr.Row(elem_classes=["turn-box"], equal_height=True):
            with gr.Column(scale=3):
                t2_md = gr.Markdown()
                t2_code = gr.Code(label="Turn 2 Python Call (State Persists)", language="python", lines=4)
            t2_img = gr.Image(label="Turn 2 · Live MuJoCo Render (Verified!)", type="filepath", height=270, scale=2)

        verdict_html = gr.HTML()

        # ==================== STEP 3: TRY IT YOURSELF ON THIS EXACT SCENE ====================
        gr.HTML(
            "<div class='section-hdr'>③ Try It Yourself — Take Over This Exact Scene in MuJoCo "
            "(D-Pad + Live Python Spatial REPL)</div>"
        )
        with gr.Row(equal_height=True):
            sb_img = gr.Image(label="Live MuJoCo First-Person View", type="filepath", height=340)
            sb_map = gr.Image(label="Live 2D Map & Camera FOV Cone", type="pil", height=340)
        sb_status = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("**Direct Camera Controls (Stateful D-Pad)**")
                with gr.Row(elem_classes=["dpad-row"]):
                    btn_rl = gr.Button("↖ -45°", min_width=0, size="sm")
                    btn_mf = gr.Button("↑ Forward", min_width=0, size="sm")
                    btn_rr = gr.Button("↗ +45°", min_width=0, size="sm")
                with gr.Row(elem_classes=["dpad-row"]):
                    btn_ml = gr.Button("← Left", min_width=0, size="sm")
                    btn_ta = gr.Button("⟲ 180°", min_width=0, size="sm")
                    btn_mr = gr.Button("→ Right", min_width=0, size="sm")
                with gr.Row(elem_classes=["dpad-row"]):
                    btn_tl = gr.Button("↺ Turn L", min_width=0, size="sm")
                    btn_mb = gr.Button("↓ Back", min_width=0, size="sm")
                    btn_tr = gr.Button("↻ Turn R", min_width=0, size="sm")
                reset_sb_btn = gr.Button("Reset Camera to Image 1", variant="secondary", size="sm")

            with gr.Column(scale=1):
                repl_code = gr.Code(
                    value=DEFAULT_REPL_CODE,
                    language="python",
                    label="Live Python Spatial REPL (mujoco_sim persists across runs)",
                    lines=5,
                )
                run_py_btn = gr.Button("▶ Run Python in MuJoCo", variant="primary")
                repl_out = gr.Textbox(label="Python stdout", lines=3, interactive=False)

        with gr.Accordion("Customize Scene JSON (Add / Move Objects Live)", open=False):
            sb_json = gr.Code(language="json", label="Editable cognitive_map JSON")
            apply_json_btn = gr.Button("Apply Custom JSON to MuJoCo")

        case_outs = [
            question_html,
            input_gallery,
            overview_map,
            compiled_json,
            t1_md,
            t1_code,
            t1_img,
            t2_md,
            t2_code,
            t2_img,
            verdict_html,
            sb_img,
            sb_map,
            sb_status,
            repl_out,
            sb_json,
        ]
        sb_outs = [sb_img, sb_map, sb_status, repl_out]

        case_radio.change(on_select_case, [case_radio], case_outs)
        demo.load(on_select_case, [case_radio], case_outs)

        reset_sb_btn.click(lambda lbl: sb_load_cogmap(CASE_BY_LABEL[lbl]["cognitive_map"], f"Reset {lbl}"), [case_radio], sb_outs)
        apply_json_btn.click(sb_apply_json, [sb_json], sb_outs)
        run_py_btn.click(sb_run_python, [repl_code], sb_outs)

        for btn, act in [
            (btn_tl, "turn_left"),
            (btn_tr, "turn_right"),
            (btn_ta, "turn_around"),
            (btn_rl, "rotate_left_45"),
            (btn_rr, "rotate_right_45"),
            (btn_mf, "move_forward"),
            (btn_mb, "move_backward"),
            (btn_ml, "move_left"),
            (btn_mr, "move_right"),
        ]:
            btn.click(lambda a=act: sb_step(a), outputs=sb_outs)

    return demo


if __name__ == "__main__":
    app = build_demo()
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    launch_kwargs: dict[str, Any] = {
        "server_name": server_name,
        "server_port": int(os.environ.get("PORT", "7860")),
        "allowed_paths": [str(OUT_ROOT), str(IMG_ROOT)],
    }
    if "css" in inspect.signature(gr.Blocks.launch).parameters:
        launch_kwargs["css"] = APP_CSS
    app.launch(**launch_kwargs)
