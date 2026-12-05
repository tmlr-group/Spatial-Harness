"""Tool group of the Spatial Harness environment.

``SpatialReasoningToolGroup`` exposes three kinds of tools: ``mujoco_spatial`` runs the
Reasoner's code against the MuJoCo engine, the image-parser tools forward to the vision
services, and the extraction tools ask the VLM about the question text or a view.
"""

import ast
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from alphaapollo.core.tools.core import ToolGroup, tool

logger = logging.getLogger(__name__)


class SpatialReasoningToolGroup(ToolGroup):
    """Spatial reasoning tool group (heavy engine imports are lazy)."""

    def __init__(
        self,
        mujoco_config=None,
        log_requests=True,
        enable_mujoco=True,
        tool_config=None,
        text_extract_llm=None,
    ):
        self.log_requests = log_requests
        self.enable_mujoco = enable_mujoco
        self.tool_config = dict(tool_config or {})
        self.image_parser_config = dict(self.tool_config.get("image_parser_tools", {}))
        self.enable_image_parser_tools = bool(
            self.tool_config.get("enable_image_parser_tools", False) or self.image_parser_config.get("enabled", False)
        )
        # LLM-backed text-extraction tools (extract_entities + extract_relations) register only
        # when a VLM/LLM client is provided (a live object, like InformalMathToolGroup.verify_agent).
        self.text_extract_llm = text_extract_llm
        # Remote transport used by the image-parser @tool methods (built from config; None = off).
        self._image_parser_adapter = self._build_image_parser_adapter() if self.enable_image_parser_tools else None
        self.mujoco_config = {}
        self.exec_timeout = 30
        self.executor = None

        if self.enable_mujoco:
            from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor

            self.mujoco_config = MuJoCoSpatialExecutor._to_dict(mujoco_config) if mujoco_config else {}
            self.exec_timeout = self.mujoco_config.get("exec_timeout", 30)
            self.executor = MuJoCoSpatialExecutor(self.mujoco_config)

        if self.log_requests:
            logger.info(
                "SpatialReasoningToolGroup initialized (mujoco=%s, image_parser_tools=%s, text_extract_tools=%s, exec_timeout=%ss)",
                self.enable_mujoco,
                self.enable_image_parser_tools,
                self.text_extract_llm is not None,
                self.exec_timeout,
            )
        super().__init__(name="SpatialReasoningToolGroup")
        # Every tool is an @tool method (auto-registered by _register_tools); unregister the ones
        # this instance does not enable.
        if not self.enable_mujoco:
            self.unregister_tool("mujoco_spatial")
        if not self.enable_image_parser_tools:
            from alphaapollo.core.tools.image_parser_tools import IMAGE_PARSER_REMOTE_TOOL_NAMES

            for name in IMAGE_PARSER_REMOTE_TOOL_NAMES:
                self.unregister_tool(name)
        if self.text_extract_llm is None:
            self.unregister_tool("extract_entities")
            self.unregister_tool("extract_relations")
            self.unregister_tool("extract_camera_poses")
            self.unregister_tool("observe_view")
            self.unregister_tool("estimate_view_motion")
            self.unregister_tool("probe_pairs")
            self.unregister_tool("probe_pair_cross")

    def set_cognitive_map(self, cognitive_map):
        """Forward a cognitive map to the executor for the current query."""
        if self.executor is None:
            return
        self.executor.set_cognitive_map(cognitive_map)

    def set_metric_scene(self, metric_scene):
        """Forward a validated continuous metric scene to the MuJoCo executor."""
        if self.executor is None:
            return
        self.executor.set_metric_scene(metric_scene)

    def set_problem_id(self, problem_id):
        """Forward the current problem id to stateful spatial tools."""
        if self.executor is not None:
            self.executor.set_problem_id(problem_id)

    def set_round(self, round_idx: int):
        """Forward the current rollout round to stateful spatial tools."""
        if self.executor is not None:
            self.executor.current_round = round_idx

    @staticmethod
    def _cleanup_abandoned_executor(executor, lock_timeout: float = 2.0):
        """Disconnect an executor after timeout once no tool API call is active."""

        def _cleanup():
            lock = getattr(executor, "_api_lock", None)
            acquired = True
            if lock is not None:
                acquired = lock.acquire(timeout=lock_timeout)
            if not acquired:
                logger.warning(
                    "Timed-out MuJoCo executor is still inside an API call; "
                    "leaving it registered for later process teardown."
                )
                return
            try:
                executor.disconnect()
            finally:
                if lock is not None:
                    lock.release()

        threading.Thread(target=_cleanup, daemon=True).start()

    @staticmethod
    def _validate_user_code(code: str):
        """Reject Python constructs that can escape the narrow tool API."""
        from alphaapollo.core.tools.mujoco_spatial import _FORBIDDEN_EXEC_ATTRIBUTES, _FORBIDDEN_EXEC_NAMES

        tree = ast.parse(code, mode="exec")
        for node in ast.walk(tree):
            modules = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(module != "math" for module in modules) or getattr(node, "level", 0):
                raise ValueError("Only 'import math' is allowed in mujoco_code.")
            # Attribute names reach the interpreter through attribute access and through the
            # keyword patterns of a ``match`` class pattern.
            attributes = (
                [node.attr]
                if isinstance(node, ast.Attribute)
                else node.kwd_attrs
                if isinstance(node, ast.MatchClass)
                else []
            )
            for attribute in attributes:
                if attribute.startswith("_"):
                    raise ValueError(f"Access to private/dunder attribute '{attribute}' is not allowed.")
                if attribute in _FORBIDDEN_EXEC_ATTRIBUTES:
                    raise ValueError(f"Access to attribute '{attribute}' is not allowed in mujoco_code.")
            if isinstance(node, ast.Name) and node.id in _FORBIDDEN_EXEC_NAMES:
                raise ValueError(f"Use of '{node.id}' is not allowed in mujoco_code.")

    @tool
    def mujoco_spatial(self, code: str) -> Dict[str, Any]:
        """Execute model-generated Python code against the MuJoCo executor."""
        if self.executor is None:
            return {
                "text_result": "Execution error: mujoco_spatial is not available in this tool group.",
                "image_path": None,
                "score": 0,
            }

        from alphaapollo.core.tools.mujoco_spatial import (
            SANDBOX_MATH,
            _ExecutorProxy,
            _SAFE_EXEC_BUILTINS,
            _discard_capture_feedback,
        )

        if not code or not code.strip():
            return {"text_result": "No code provided.", "image_path": None, "score": 0}

        _discard_capture_feedback(self.executor)

        exec_globals = {
            "mujoco_sim": _ExecutorProxy(self.executor),
            "math": SANDBOX_MATH,
            "__builtins__": dict(_SAFE_EXEC_BUILTINS),
        }
        exec_locals: Dict[str, Any] = {"result": None, "image_path": None}

        execution_result = self._execute_with_timeout(code, exec_globals, exec_locals)

        if execution_result["status"] != "success":
            _discard_capture_feedback(self.executor)
            error_msg = execution_result.get("error", "Unknown error")
            if self.log_requests:
                logger.warning("SpatialReasoningToolGroup: Execution failed - %s", error_msg)
            return {
                "text_result": f"Execution error: {error_msg}",
                "image_path": None,
                "score": 0,
                "infrastructure_error": execution_result.get("infrastructure_error"),
            }

        known_captures = getattr(self.executor, "_capture_metadata_by_path", {}) or {}
        raw_image_path = exec_locals.get("image_path")
        image_path = raw_image_path if isinstance(raw_image_path, str) and raw_image_path in known_captures else None
        if not image_path:
            last = getattr(self.executor, "_last_capture_path", None)
            if isinstance(last, str) and last in known_captures:
                image_path = last
        if not image_path:
            for val in reversed(list(exec_locals.values())):
                if isinstance(val, str) and val.endswith((".png", ".jpg", ".jpeg")) and val in known_captures:
                    image_path = val
                    break

        if image_path and not os.path.isfile(image_path):
            _discard_capture_feedback(self.executor)
            error_msg = (
                f"MuJoCo capture image not found: {image_path}. "
                f"The executor reported an image path but the file does not exist."
            )
            if self.log_requests:
                logger.warning("SpatialReasoningToolGroup: %s", error_msg)
            # A lost capture is a technical failure, not a tool result for the model.
            return {
                "text_result": f"Execution error: {error_msg}",
                "image_path": None,
                "score": 0,
                "infrastructure_error": {"type": "ToolInfrastructureError", "message": error_msg},
            }

        text_parts: List[str] = []
        for key, value in exec_locals.items():
            if key == "image_path" or value is None:
                continue
            if isinstance(value, str) and value.endswith((".png", ".jpg", ".jpeg")):
                continue
            if isinstance(value, (dict, list)):
                try:
                    rendered = json.dumps(value, indent=2)
                except (TypeError, ValueError):
                    rendered = repr(value)
                text_parts.append(f"[{key}]\n{rendered}")
            else:
                text_parts.append(f"[{key}]\n{value}")

        text_result = "\n\n".join(text_parts) if text_parts else "Code executed successfully."

        capture_paths = list(known_captures)
        capture_meta = None
        metadata_by_path = getattr(self.executor, "_capture_metadata_by_path", {})
        if image_path and isinstance(metadata_by_path, dict):
            capture_meta = metadata_by_path.pop(image_path, None)
        if capture_meta is None and image_path:
            capture_meta = getattr(self.executor, "_last_capture_metadata", None)
        if image_path:
            from alphaapollo.core.tools.mujoco_spatial import _capture_delivery_info

            capture_meta = _capture_delivery_info(
                capture_meta,
                capture_paths,
                image_path,
                isinstance(raw_image_path, str) and raw_image_path == image_path,
            )
            text_result += f"\n\n[capture_info]\n{json.dumps(capture_meta, indent=2)}"
        _discard_capture_feedback(self.executor)

        stdout_output = execution_result.get("output", "").strip()
        if stdout_output:
            import re as _re

            stdout_output = _re.sub(r"\x1b\[[0-9;]*m", "", stdout_output)
            stdout_output = _re.sub(
                r"^\[.*?\] \[(?:INFO|DEBUG|WARNING|ERROR)\] \[.*?\]: .*$",
                "",
                stdout_output,
                flags=_re.MULTILINE,
            )
            stdout_output = _re.sub(r"\n{2,}", "\n", stdout_output).strip()
        if stdout_output:
            text_result = f"[stdout]\n{stdout_output}\n\n{text_result}"

        return {"text_result": text_result, "image_path": image_path, "score": 1}

    def _execute_with_timeout(self, code: str, exec_globals: dict, exec_locals: dict) -> Dict[str, Any]:
        """Run exec() in a daemon thread so runaway code cannot hang the worker."""
        import io
        from alphaapollo.core.tools.mujoco_spatial import _install_stdout_proxy, _exec_in_shared_namespace

        result: Dict[str, Any] = {"status": "error", "output": "", "error": ""}
        try:
            self._validate_user_code(code)
        except SyntaxError as e:
            result["error"] = f"Syntax error: {e}"
            return result
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result

        proxy = _install_stdout_proxy()
        captured = io.StringIO()
        err_holder: List[Optional[BaseException]] = [None]

        execution_abort = self.executor._abort_event

        def _run():
            proxy.set_target(captured)
            try:
                _exec_in_shared_namespace(code, exec_globals, exec_locals, execution_abort)
            except BaseException as e:
                err_holder[0] = e
            finally:
                proxy.clear_target()

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=self.exec_timeout)

        if t.is_alive():
            from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor
            import numpy as np

            logger.warning(
                "SpatialReasoningToolGroup: code execution timed out after %ss; "
                "abandoning executor and rebuilding to isolate the runaway thread",
                self.exec_timeout,
            )
            old = self.executor
            old._abort_event.set()
            old.abort_render()

            lock = getattr(old, "_api_lock", None)
            acquired = True
            if lock is not None:
                acquired = lock.acquire(timeout=0.5)
            try:
                saved_map = old.cognitive_map
                saved_metric_scene = old.metric_scene
                saved_pid = old.problem_id
                saved_round = old.current_round
                if acquired:
                    saved_pos = old.cam_pos.copy()
                    saved_yaw = old.cam_yaw
                    saved_pitch = old.cam_pitch
                    saved_counter = old._capture_counter
                else:
                    logger.warning(
                        "Timed-out MuJoCo executor API lock unavailable; "
                        "falling back to default camera pose + counter=0 for the rebuilt executor"
                    )
                    saved_pos = np.array([0.0, 0.0, old.camera_z], dtype=np.float64)
                    saved_yaw = 0.0
                    saved_pitch = 0.0
                    saved_counter = 0
            finally:
                if acquired and lock is not None:
                    lock.release()

            new_exec = MuJoCoSpatialExecutor(self.mujoco_config)
            if saved_metric_scene is not None:
                new_exec.set_metric_scene(saved_metric_scene)
            elif saved_map is not None:
                new_exec.set_cognitive_map(saved_map)
            if saved_pid and saved_pid != "unknown":
                new_exec.set_problem_id(saved_pid)
            new_exec.current_round = saved_round
            if saved_metric_scene is not None:
                # Metric reconstruction installs its scene-default camera.
                # Construct it before restoring the interrupted rollout pose,
                # otherwise the first later capture silently resets that pose.
                new_exec._ensure_reconstructed()
            if acquired or saved_metric_scene is None:
                # A timeout can leave the old executor lock held. In that
                # case its camera fields are not safe to read; metric scenes
                # must retain the reconstructed scene camera instead of a
                # legacy cogmap default pose that can point away from objects.
                new_exec.cam_pos = saved_pos
                new_exec.cam_yaw = saved_yaw
                new_exec.cam_pitch = saved_pitch
                new_exec._apply_camera_pose()
            new_exec._capture_counter = saved_counter
            self.executor = new_exec
            self._cleanup_abandoned_executor(old)
            result["error"] = (
                f"Code execution timed out after {self.exec_timeout} seconds "
                f"(executor rebuilt to isolate the abandoned thread)"
            )
            return result

        if err_holder[0] is not None:
            e = err_holder[0]
            from alphaapollo.core.tools.failures import infrastructure_failure

            result["infrastructure_error"] = infrastructure_failure(e)
            if isinstance(e, SyntaxError):
                result["error"] = f"Syntax error: {e}"
            else:
                result["error"] = f"{type(e).__name__}: {e}"
            return result

        result["status"] = "success"
        result["output"] = captured.getvalue()
        return result

    def disconnect(self):
        """Release MuJoCo resources."""
        if hasattr(self, "executor") and self.executor is not None:
            self.executor.disconnect()

    # ------------------------------------------------------------------
    # Image-parser tools (remote MCP). Each @tool method forwards to the transport adapter;
    # logic/bindings live in image_parser_tools.py + mcp_tool_adapter.py.
    # ------------------------------------------------------------------
    def _build_image_parser_adapter(self):
        """Build the remote MCP transport shared by the image-parser @tool methods."""
        from alphaapollo.core.tools.image_parser_tools import build_image_parser_tool_adapter

        return build_image_parser_tool_adapter(self.image_parser_config["endpoints"])

    def _call_image_parser(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self._image_parser_adapter is None:
            return {"text_result": f"Image parser tool '{name}' is not available.", "score": 0}
        return self._image_parser_adapter.execute_tool(name, arguments)

    @tool
    def detect_objects(self, **kwargs) -> Dict[str, Any]:
        """Open-vocabulary detection (remote MCP). Args: image_ref, object_names."""
        return self._call_image_parser("detect_objects", kwargs)

    @tool
    def estimate_depth(self, **kwargs) -> Dict[str, Any]:
        """Per-bbox metric depth + intrinsics (remote MCP). Args: image_ref, bboxes."""
        return self._call_image_parser("estimate_depth", kwargs)

    @tool
    def estimate_metric_geometry(self, **kwargs) -> Dict[str, Any]:
        """MoGe metric geometry for supplied detector-style boxes.

        Args: image_ref, regions=[{"entity": str, "bbox": [x1,y1,x2,y2]}].
        The regions replace localization only; MoGe still provides all geometry.
        """
        return self._call_image_parser("estimate_metric_geometry", kwargs)

    @tool
    def estimate_camera_poses(self, **kwargs) -> Dict[str, Any]:
        """Relative camera poses (remote MCP, Reloc3r). Args: image_refs."""
        return self._call_image_parser("estimate_camera_poses", kwargs)

    @tool
    def orient_any_raw(self, **kwargs) -> Dict[str, Any]:
        """Object facing in camera frame (remote MCP). Args: image_ref, bbox_xyxy."""
        return self._call_image_parser("orient_any_raw", kwargs)

    @tool
    def match_object_semantics(self, **kwargs) -> Dict[str, Any]:
        """Cross-view entity matching (remote MCP)."""
        return self._call_image_parser("match_object_semantics", kwargs)

    # ------------------------------------------------------------------
    # Text-extraction and VLM observation tools (LLM-backed via self.text_extract_llm; logic
    # lives in entity_tools.py / relation_tools.py / camera_tools.py / observation_tools.py).
    # Their caller is the Perceiver pipeline, not a policy agent: a failed request (API error) raises
    # and fails the case; a reply without a JSON object reads as empty (see UNREADABLE_REPLIES).
    # ------------------------------------------------------------------
    @tool
    def extract_entities(self, text: str = "") -> Dict[str, Any]:
        """Extract the query-critical physical entities named in a piece of text."""
        from alphaapollo.core.tools.entity_tools import extract_entities as _extract

        entities, aliases = _extract(str(text or ""), self.text_extract_llm)
        return {
            "entities": entities,
            "detect_aliases": aliases,
            "text_result": json.dumps({"entities": entities, "detect_aliases": aliases}),
            "score": 1,
        }

    @tool
    def extract_relations(self, text: str = "", entities=None) -> Dict[str, Any]:
        """Extract the spatial relations stated among the given entities in a piece of text."""
        from alphaapollo.core.tools.relation_tools import extract_relations as _extract

        relations = _extract(str(text or ""), entities or [], self.text_extract_llm)
        return {"relations": relations, "text_result": json.dumps({"relations": relations}), "score": 1}

    @tool
    def extract_camera_poses(self, text: str = "", n_images: int = 1) -> Dict[str, Any]:
        """Estimate per-image camera pose (rotation + optional move) relative to image 0, from text."""
        from alphaapollo.core.tools.camera_tools import extract_camera_poses as _extract

        poses, pattern = _extract(str(text or ""), int(n_images or 1), self.text_extract_llm)
        return {
            "poses": poses,
            "pattern": pattern,
            "text_result": json.dumps({"poses": poses, "pattern": pattern}),
            "score": 1,
        }

    @tool
    def observe_view(
        self, image_ref: str = "", entities=None, propose_landmarks: int = 0, attributes=None, scene_note: bool = False
    ) -> Dict[str, Any]:
        """Qualitative single-view observation (VLM looks at ONE image): per-entity visibility /
        bearing / in-view depth rank, pairwise relations, optional salient-landmark proposals,
        optional query-conditioned attribute readout (color / open-closed / ...), optional
        one-clause momentary action/arrangement note (multi-frame temporal evidence)."""
        from alphaapollo.core.tools.observation_tools import observe_view as _observe

        out = _observe(
            str(image_ref or ""),
            entities or [],
            self.text_extract_llm,
            propose_landmarks=int(propose_landmarks or 0),
            attributes=attributes or [],
            scene_note=bool(scene_note),
        )
        return {**out, "text_result": json.dumps(out), "score": 1}

    @tool
    def probe_pairs(self, image_ref: str = "", pairs=None) -> Dict[str, Any]:
        """Targeted pair probe (VLM looks at ONE image): forced-choice lateral (left_of/right_of)
        + depth (in_front_of/behind) verdict per query-critical (a, b) pair, "unclear" escapes."""
        from alphaapollo.core.tools.observation_tools import probe_pairs as _probe

        out = _probe(str(image_ref or ""), pairs or [], self.text_extract_llm)
        return {**out, "text_result": json.dumps(out), "score": 1}

    @tool
    def probe_pair_cross(
        self, image_ref_a: str = "", image_ref_b: str = "", a: str = "", b: str = "", hint: str = ""
    ) -> Dict[str, Any]:
        """Cross-view pair probe (VLM relates TWO views of the same scene): where does B
        (second image) sit relative to A (first image) in the scene, in the first camera's
        frame — the direct-evidence channel for pairs that never share a view."""
        from alphaapollo.core.tools.observation_tools import probe_pair_cross as _probe

        out = _probe(
            str(image_ref_a or ""),
            str(image_ref_b or ""),
            str(a or ""),
            str(b or ""),
            self.text_extract_llm,
            hint=str(hint or ""),
        )
        return {**out, "text_result": json.dumps(out), "score": 1}

    @tool
    def estimate_view_motion(self, image_ref_a: str = "", image_ref_b: str = "") -> Dict[str, Any]:
        """Coarse camera motion between two views of the same scene (VLM compares the two images):
        turn (none/left/right/around) + move direction. Vision supplement for when text says nothing."""
        from alphaapollo.core.tools.observation_tools import estimate_view_motion as _motion

        out = _motion(str(image_ref_a or ""), str(image_ref_b or ""), self.text_extract_llm)
        return {**out, "text_result": json.dumps(out), "score": 1}
