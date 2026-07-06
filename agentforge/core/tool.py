from __future__ import annotations

import inspect
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, create_model

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    success: bool = True
    output: str = ""
    data: Any = None
    error: str | None = None
    duration: float = 0.0

    @classmethod
    def ok(cls, output: str, data: Any = None) -> "ToolResult":
        return cls(success=True, output=output, data=data)

    @classmethod
    def fail(cls, error: str, output: str = "") -> "ToolResult":
        return cls(success=False, output=output or error, error=error)


class Tool(ABC):
    name: str = ""
    description: str = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.name:
            cls.name = cls.__name__.lower()

    @property
    def parameters(self) -> type[BaseModel]:
        annotations = {}
        for base in reversed(type(self).__mro__):
            for name, type_hint in getattr(base, "__annotations__", {}).items():
                if not name.startswith("_") and name not in ("name", "description"):
                    annotations[name] = (type_hint, Field(description=name))
        if annotations:
            return create_model(f"{self.name}_params", __base__=BaseModel, **annotations)
        return self.Parameters if hasattr(self, "Parameters") else BaseModel

    def to_openai_tool(self) -> dict[str, Any]:
        schema = self.parameters.model_json_schema()
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        ...

    async def safe_execute(self, **kwargs: Any) -> ToolResult:
        start = time.monotonic()
        try:
            result = await self.execute(**kwargs)
            result.duration = time.monotonic() - start
            logger.debug("Tool %s completed in %.2fs", self.name, result.duration)
            return result
        except Exception as e:
            duration = time.monotonic() - start
            logger.error("Tool %s failed after %.2fs: %s", self.name, duration, e)
            return ToolResult.fail(str(e))


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    @property
    def tools(self) -> dict[str, Tool]:
        return dict(self._tools)

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"Tool '{tool.name}' is already registered. Use replace=True to overwrite.")
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def get_or_raise(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool '{name}' is not registered. Available: {list(self._tools)}")
        return tool

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)
        logger.info("Removed tool: %s", name)

    def clear(self) -> None:
        self._tools.clear()

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters.model_json_schema()}
            for tool in self._tools.values()
        ]

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())


class _FunctionTool(Tool):
    def __init__(self, name: str, description: str, fn: Callable[..., Any]) -> None:
        super().__init__()
        self._name = name
        self._description = description
        self._fn = fn
        sig = inspect.signature(fn)
        fields: dict[str, tuple[Any, Any]] = {}
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            annotation = param.annotation if param.annotation is not param.empty else str
            default = param.default if param.default is not param.empty else ...
            fields[pname] = (annotation, Field(default=default, description=pname))
        self._params_model = create_model(f"{name}_params", **fields)

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> type[BaseModel]:
        return self._params_model

    async def execute(self, **kwargs: Any) -> ToolResult:
        if inspect.iscoroutinefunction(self._fn):
            result = await self._fn(**kwargs)
        else:
            result = self._fn(**kwargs)
        if isinstance(result, ToolResult):
            return result
        return ToolResult.ok(str(result), data=result)


def tool(name: str = "", description: str = "") -> Callable:
    def decorator(fn: Callable) -> _FunctionTool:
        tool_name = name or fn.__name__
        tool_desc = description or fn.__doc__ or ""
        return _FunctionTool(tool_name, tool_desc.strip(), fn)
    return decorator
