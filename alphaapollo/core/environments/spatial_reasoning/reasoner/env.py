from __future__ import annotations

import json
import logging
import math
import os
import re
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from omegaconf import DictConfig
else:
    DictConfig = Any

from alphaapollo.core.environments.spatial_reasoning.utils.compute_score import compute_score

from ..utils.visible_text import visible_text
from .base_multimodal_env import BaseMultimodalEnv, BaseMultimodalEnvStepOutput, ConversationType
from ..worldstate import coerce_facing_degrees, normalize_cogmap_for_mujoco

logger = logging.getLogger(__name__)


EVIDENCE_GATE_MESSAGE = (
    "\n<tool_response>Answer not accepted: no MuJoCo engine call has been made yet. "
    "Call the engine at least once in a <mujoco_code> block to check the views, objects or "
    "relations the question depends on, then give your answer.</tool_response>\n"
)
# The model has called the engine, but every call so far ended in an error.
EVIDENCE_GATE_FAILED_MESSAGE = (
    "\n<tool_response>Answer not accepted: no MuJoCo engine call has run successfully yet. "
    "Run a <mujoco_code> block that executes without error to check the views, objects or "
    "relations the question depends on, then give your answer.</tool_response>\n"
)


class SpatialReasoningEnv(BaseMultimodalEnv):
    """Environment for the MuJoCo-grounded spatial Reasoner.

    Every problem supplies one spatial representation, a cognitive map or a
    continuous metric scene; a missing or malformed one fails ``reset``. The
    policy acts through ``<mujoco_code>`` blocks run against the MuJoCo engine.
    """

    def __init__(self, env_config: DictConfig):
        super().__init__()
        self.env_config = env_config
        self.metric_scene = None
        from alphaapollo.core.tools import SpatialReasoningToolGroup

        self.spatial_tool_group = SpatialReasoningToolGroup(
            mujoco_config=getattr(env_config, "mujoco", {}),
            log_requests=getattr(env_config, "log_requests", True),
        )
        self.init_tool_groups([self.spatial_tool_group])

    @staticmethod
    def _normalize_cognitive_map(cognitive_map: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Return a validated cogmap, or (None, reason) when it cannot drive the engine."""
        if cognitive_map is None:
            return None, "missing_cognitive_map"
        if isinstance(cognitive_map, str):
            if not cognitive_map.strip():
                return None, "empty_cognitive_map"
            try:
                cognitive_map = json.loads(cognitive_map)
            except Exception as e:
                return None, f"invalid_cognitive_map_json: {e}"
        if not isinstance(cognitive_map, dict):
            return None, f"invalid_cognitive_map_type: {type(cognitive_map).__name__}"
        try:
            cognitive_map = normalize_cogmap_for_mujoco(cognitive_map)
        except Exception as e:
            return None, f"invalid_cognitive_map_for_mujoco: {e}"

        objects = cognitive_map.get("objects")
        views = cognitive_map.get("views")
        if not isinstance(objects, list) or not isinstance(views, list):
            return None, "cognitive_map_missing_objects_or_views"
        if len(objects) == 0 or len(views) == 0:
            return None, "cognitive_map_empty_objects_or_views"

        for collection_name, items in (("objects", objects), ("views", views)):
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    return None, f"cognitive_map_{collection_name}_{idx}_not_dict"
                name = item.get("name")
                pos = item.get("position")
                if not isinstance(name, str) or not name.strip():
                    return None, f"cognitive_map_{collection_name}_{idx}_missing_name"
                if not isinstance(pos, list | tuple) or len(pos) != 2:
                    return None, f"cognitive_map_{collection_name}_{idx}_invalid_position"
                try:
                    x = float(pos[0])
                    y = float(pos[1])
                except Exception:
                    return None, f"cognitive_map_{collection_name}_{idx}_non_numeric_position"
                if not math.isfinite(x) or not math.isfinite(y):
                    return None, f"cognitive_map_{collection_name}_{idx}_non_finite_position"
                if collection_name == "views":
                    if "facing" not in item or item["facing"] is None:
                        return None, f"cognitive_map_view_{idx}_missing_facing"
                    try:
                        item["facing"] = coerce_facing_degrees(item["facing"])
                    except (TypeError, ValueError) as exc:
                        return None, f"cognitive_map_view_{idx}_invalid_facing:{exc}"

        return cognitive_map, None

    def reset(self, extras: Optional[dict[str, Any]] = None):
        # ``extras`` carries the problem fields that initialise the environment.
        extras = extras or {}
        for key in ["question", "ground_truth"]:
            assert key in extras, f"{key} is required in extras field"

        self.question = extras["question"]
        self.ground_truth = extras["ground_truth"]
        self.max_steps = extras.get("max_steps", 3)
        self.data_source = extras.get("data_source", "unknown")
        self.task_type = extras.get("task_type", "open")
        self.scene = extras.get("scene", None)

        if "videos" not in extras or extras["videos"] is None:
            self.videos = None
        else:
            self.videos = [video["video"] for video in extras["videos"]]

        if "images" not in extras or extras["images"] is None:
            self.images = None
        else:
            self.images = [image["image"] for image in extras["images"]]  # image path
            for img_path in self.images:
                if not os.path.isfile(img_path):
                    raise FileNotFoundError(f"Image file not found during env reset: {img_path}")

        # The Reasoner always works on a spatial representation. A missing or
        # malformed map/scene is a technical failure of its input and fails the
        # case here, never a silent rollout without the engine.
        raw_metric_scene = extras.get("metric_scene", None)
        self.metric_scene = None
        self.cognitive_map = None
        if raw_metric_scene is not None:
            self.spatial_tool_group.set_metric_scene(raw_metric_scene)
            self.metric_scene = self.spatial_tool_group.executor.metric_scene
        else:
            self.cognitive_map, reason = self._normalize_cognitive_map(extras.get("cognitive_map", None))
            if reason is not None:
                raise ValueError(f"Reasoner input has no usable cognitive map: {reason}")
            self.spatial_tool_group.set_cognitive_map(self.cognitive_map)
        self.spatial_tool_group.set_problem_id(extras.get("id", "unknown"))

        # Chat history
        # role (user, assistant), content (tool observation or LLM response)
        self.chat_history: ConversationType = []
        self.done = False
        self.turns = 0
        self.n_tool_calls = 0
        self.engine_called = False  # True once an engine call has executed successfully
        return self.images, self.videos

    def _get_reward(self, done: bool) -> float:
        if done:
            if self.data_source in {"spatialrgpt", "mindcube"} and self.chat_history:
                solution_str = self.chat_history[-1]["text_actions"]
            else:
                solution_str = "".join(item["text_actions"] for item in self.chat_history)

            return compute_score(
                data_source=self.data_source,
                solution_str=solution_str,
                ground_truth=self.ground_truth,
                task_type=self.task_type,
                scene=self.scene,
                question=self.question,
            )
        else:
            # No reward for intermediate steps
            return 0

    def _is_done(self, tool_calls: list[tuple[Optional[str], Optional[str]]]) -> bool:
        # 1. exceed max steps
        if self.turns >= self.max_steps:
            return True

        # 2. no tool calls
        if not tool_calls or all(tool_call == (None, None) for tool_call in tool_calls):
            return True

        return False

    def _execute_tool(self, tool_group_name: str, tool_name: str, tool_inputs: Any) -> Any:
        tool_output = super()._execute_tool(tool_group_name, tool_name, tool_inputs)
        if tool_output.get("infrastructure_error"):
            from alphaapollo.core.tools.failures import ToolInfrastructureError

            raise ToolInfrastructureError(json.dumps(tool_output["infrastructure_error"]))
        self.engine_called = self.engine_called or tool_output.get("score") == 1
        text_result = tool_output.get("text_result", "")
        image_path = tool_output.get("image_path", None)
        return "\n<tool_response>" + text_result + "</tool_response>\n", image_path

    def _parse_action(self, action: str) -> list[tuple[Optional[str], Optional[str]]]:
        """
        Parse action to extract tool calls.
        Returns a list of tuples: (tool_name, tool_input)
        """
        action = visible_text(action)
        tool_calls = []

        match = re.search(r"<mujoco_code>(.*?)</mujoco_code>", action, re.IGNORECASE | re.DOTALL)
        if match:
            tool_calls.append(("mujoco_code", match.group(1).strip()))

        if not tool_calls:
            return [(None, None)]

        return tool_calls[:1]

    def step(self, action: str, text_actions: str) -> BaseMultimodalEnvStepOutput:
        self.turns += 1
        self.chat_history.append({"role": "assistant", "content": action, "text_actions": text_actions})

        logger.debug("env.step.action: %s", action)

        # The model's reply as text; the manager passes the same string as action and text_actions.
        raw_action = text_actions if isinstance(text_actions, str) else action

        # parse action to tool calls
        try:
            tool_calls = self._parse_action(raw_action)
        except Exception as e:
            # Preserve the original traceback and truncate `raw_action` so a
            # runaway model output does not blow up the failed-problem payload.
            snippet = (raw_action or "")[:200]
            suffix = "..." if raw_action and len(raw_action) > 200 else ""
            raise RuntimeError(f"Error parsing action: {e}; action_prefix={snippet!r}{suffix}") from e

        # Evidence gate: an answer is accepted only after at least one engine call has executed
        # successfully. Before the last step, a turn without a tool call (an answer or anything
        # else) is not accepted until then; the model is told to call the engine first. The
        # last step is never gated.
        has_tool_call = any(name is not None for name, _ in tool_calls)
        if not has_tool_call and not self.engine_called and self.turns < self.max_steps:
            self.done = False
            message = EVIDENCE_GATE_MESSAGE if self.n_tool_calls == 0 else EVIDENCE_GATE_FAILED_MESSAGE
            gate_obs = {"role": "user", "content": message, "text_actions": text_actions}
            self.chat_history.append(gate_obs)
            return BaseMultimodalEnvStepOutput(
                observations=[gate_obs],
                reward=0,
                done=False,
                metadata={
                    "data_source": self.data_source,
                    "tool_calling": False,
                    "evidence_gate": True,
                    "ground_truth": self.ground_truth,
                },
            )
        if has_tool_call:
            self.n_tool_calls += 1

        self.done = self._is_done(tool_calls)

        reward = self._get_reward(self.done)

        # The budget includes its final tool step. Execute it and return its
        # observation with done=True so the bounded final request can use it.
        last_tool_step = self.turns == self.max_steps and any(name is not None for name, _ in tool_calls)
        if self.done and not last_tool_step:
            return BaseMultimodalEnvStepOutput(
                observations=[],
                reward=reward,
                done=self.done,
                metadata={
                    "data_source": self.data_source,
                    "tool_calling": False,
                    "ground_truth": self.ground_truth,
                },
            )

        # Sync the current step count to the executor (used for the round in screenshot filenames).
        self.spatial_tool_group.set_round(self.turns)

        observations = []
        tool_infos = []

        for _, tool_input in tool_calls:
            observation, image_path = self._execute_tool(
                "SpatialReasoningToolGroup", "mujoco_spatial", {"code": tool_input}
            )
            logger.debug("env.mujoco_code.result: observation=%s, image_path=%s", observation, image_path)
            tool_info = {
                "tool_calling": True,
                "tool_group": "SpatialReasoningToolGroup",
                "tool_name": "mujoco_spatial",
                "tool_input": tool_input,
                "data_source": self.data_source,
                "image_path": image_path,
            }

            # Wrap the observation properly as a message
            if observation:
                # Build content: can be string or list with image
                if image_path:
                    content = [{"type": "text", "text": observation}, {"type": "image", "image_path": image_path}]
                else:
                    content = observation

                new_obs = {"role": "user", "content": content, "text_actions": text_actions}
                self.chat_history.append(new_obs)
            else:
                new_obs = None

            observations.append(new_obs)
            tool_infos.append(tool_info)

        logger.debug("env.step.observation: %s", observations)
        return BaseMultimodalEnvStepOutput(
            observations=observations,
            reward=reward,
            done=self.done,
            metadata=tool_infos,
        )

    def close(self):
        """Release the spatial tool resources for this environment."""
        self.spatial_tool_group.disconnect()
        self.tool_groups = []
