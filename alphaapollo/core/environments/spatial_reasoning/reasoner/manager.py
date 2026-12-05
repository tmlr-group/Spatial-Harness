"""Single-environment manager for the Spatial Harness Reasoner.

Wraps one SpatialReasoningEnv (each case has its own manager, so no multi-process env
or threads) and does what AlphaApollo's environment managers do: history formatting
(``_SimpleMemory``), text observations from the policy prompt templates (with or
without history) and <image> markers. Every request carries the original images, in
order, followed by the latest engine view.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from omegaconf import OmegaConf

from alphaapollo.core.environments.prompts.spatial_reasoning import get_policy_spatial_reasoning_prompt

from .env import SpatialReasoningEnv

logger = logging.getLogger(__name__)

ENGINE_VIEW_MARKER = "\n\nLatest available engine view:\n<image>"


class _SimpleMemory:
    """Per-env history; fetch formats [Action n: '...', Observation n: '...']."""

    def __init__(self):
        self._data: list[dict[str, Any]] = []

    def __len__(self):
        return len(self._data)

    def reset(self):
        self._data = []

    def store(self, action: str, text_obs: str):
        self._data.append({"action": action, "text_obs": text_obs})

    def fetch(self, history_length: int) -> str:
        recent = self._data[-history_length:] if history_length > 0 else []
        start_idx = len(self._data) - len(recent)
        lines = []
        for j, rec in enumerate(recent):
            step_num = start_idx + j + 1
            lines.append(f"[Action {step_num}: '{rec['action']}', Observation {step_num}: '{rec['text_obs']}']")
        return "\n".join(lines)


class SpatialReasoningEnvManager:
    """Single-environment manager for the MuJoCo-grounded spatial reasoner."""

    def __init__(
        self,
        mujoco_cfg: dict,
        data_source: str = "mindcube",
        max_steps: int | None = None,
        history_length: int = 8,
        log_requests: bool = False,
    ):
        self.data_source = data_source
        self.max_steps = int(max_steps if max_steps is not None else 8)
        self.history_length = int(history_length)
        env_config = OmegaConf.create(
            {
                "enable_mujoco": True,
                "log_requests": bool(log_requests),
                "mujoco": dict(mujoco_cfg or {}),
            }
        )
        self.env = SpatialReasoningEnv(env_config)
        self.memory = _SimpleMemory()
        self.task = ""
        self.original_images: list[str] = []
        self.latest_engine_image: Optional[str] = None
        self.scene_kind = "cognitive_map"

    # ---- env <-> manager glue (same roles as _sync_reset/_sync_step in AlphaApollo's informal_math_evolving/envs.py) ----
    def _sync_reset(self, problem: dict):
        extras = {
            "question": problem["question"],
            "ground_truth": problem["ground_truth"],
            "max_steps": self.max_steps,
            "data_source": problem.get("data_source", self.data_source),
            "videos": problem.get("videos", None),
            "images": problem.get("images", None),
            "task_type": problem.get("task_type") or problem.get("category") or "open",
            "scene": problem.get("scene", None),
            "cognitive_map": problem.get("cognitive_map", None),
            "metric_scene": problem.get("metric_scene", None),
            "id": problem.get("id", None),
        }
        image_obs, video_obs = self.env.reset(extras)
        metric_scene_image = None
        if self.env.metric_scene is not None:
            try:
                metric_scene_image = self.env.spatial_tool_group.executor.capture_image()
            except Exception as exc:
                raise RuntimeError("failed to render the initial metric scene") from exc
        info = {
            "data_source": extras["data_source"],
            "scene_kind": "metric" if self.env.metric_scene is not None else "cognitive_map",
            "metric_scene_image": metric_scene_image,
        }
        return extras["question"], list(image_obs or []), info

    def _sync_step(self, action: str, text_actions: str):
        out = self.env.step(action, text_actions)
        observations, reward, done = out["observations"], out["reward"], out["done"]
        text_obs = None
        image_obs = None
        if observations and observations[0] is not None:
            content = observations[0].get("content", "")
            if isinstance(content, str):
                text_obs = content.strip()
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "text":
                        text_obs = block.get("text", "").strip()
                    elif block.get("type") == "image":
                        image_obs = block.get("image_path")
        info = {
            "won": bool(done and reward > 0.0),
            "metadata": out.get("metadata"),
            "text_obs": text_obs,
            "image_obs": image_obs,
            "reward": reward,
            "done": done,
        }
        return text_obs, image_obs, reward, done, info

    # ---- public manager API ----
    def reset(self, problem: dict):
        text_obs, original_images, info = self._sync_reset(problem)
        self.scene_kind = info["scene_kind"]
        self.original_images = original_images
        self.latest_engine_image = info.get("metric_scene_image")
        # Keep the supplied markers in their order; add the ones the question lacks.
        self.task = problem.get("question", "")
        missing = len(self.original_images) - self.task.count("<image>")
        if missing > 0:
            self.task = "<image>\n" * missing + self.task
        self.memory.reset()
        return self._observation(self._build_text_obs(init=True)), info

    def step(self, action: str):
        text_obs, image_obs, reward, done, info = self._sync_step(action, action)
        sanitized = text_obs if text_obs is not None else ""
        if image_obs is not None:
            self.latest_engine_image = image_obs
            sanitized = sanitized.replace("</tool_response>", "\n<image>\n</tool_response>")
        self.memory.store(action, sanitized)
        return self._observation(self._build_text_obs(init=False)), reward, done, info

    def _observation(self, text: str) -> dict:
        """Original images in order, then the latest engine view (one marker each)."""
        images = list(self.original_images)
        engine_indices = set()
        if self.latest_engine_image is not None:
            engine_indices.add(len(images))
            images.append(self.latest_engine_image)
        return {"text": text, "images": images, "engine_image_indices": engine_indices}

    def build_prompt(self, use_history: bool) -> str:
        """Policy prompt template: ``{question}``, plus ``{memory_context}``/``{step_count}`` with history."""
        return get_policy_spatial_reasoning_prompt(
            scene_kind=self.scene_kind, use_history=use_history, max_steps=self.max_steps
        )

    def final_observation(self, answer_rule: str) -> dict:
        """The final request after the step loop: the question, scene note and text-only
        history with the same images, without tool API or step instructions."""
        from alphaapollo.core.environments.prompts.spatial_reasoning import get_final_answer_prompt

        memory_ctx = self.memory.fetch(self.history_length) if self.history_length > 0 else ""
        text = get_final_answer_prompt(self.scene_kind).format(
            question=self.task, memory_context=memory_ctx.replace("<image>", "") or "(none)", answer_rule=answer_rule
        )
        if self.latest_engine_image is not None:
            text += ENGINE_VIEW_MARKER
        return self._observation(text)

    def _build_text_obs(self, init: bool) -> str:
        if init:
            text = self.build_prompt(use_history=False).format(question=self.task)
        else:
            # Past observations are text only; the one engine image is the latest view.
            memory_ctx = self.memory.fetch(self.history_length) if self.history_length > 0 else ""
            memory_ctx = memory_ctx.replace("<image>", "")
            text = self.build_prompt(use_history=True).format(
                question=self.task, memory_context=memory_ctx, step_count=len(self.memory)
            )
        if self.latest_engine_image is not None:
            text += ENGINE_VIEW_MARKER
        return text

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass
