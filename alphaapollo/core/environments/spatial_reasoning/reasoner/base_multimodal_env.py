"""BaseMultimodalEnv: the tool-group dispatch shared by the Reasoner environment."""

from __future__ import annotations

from typing import Any, Optional, TypedDict, Union

MessageType = dict[str, str]
ConversationType = list[MessageType]


class Message(TypedDict):
    role: str
    content: Union[str, list[dict[str, Any]]]


class BaseMultimodalEnvStepOutput(TypedDict):
    observations: list[Message]
    reward: float
    done: bool
    metadata: Any


class BaseMultimodalEnv:
    """Base environment for multimodal-in / multimodal-out tool-calling envs."""

    def __init__(self):
        self.turns = 0
        self.tool_groups: list = []

    def init_tool_groups(self, tool_groups: Optional[list] = None) -> None:
        self.tool_groups = tool_groups or []

    def _execute_tool(self, tool_group_name: str, tool_name: str, tool_input: dict[str, Any]) -> Any:
        for group in self.tool_groups:
            if group.name == tool_group_name:
                return group.execute_tool(tool_name, tool_input)
        raise ValueError(f"ToolGroup '{tool_group_name}' not found.")

    def step(self, action: str):
        raise NotImplementedError

    def close(self):
        pass
