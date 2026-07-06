"""Tests for the AgentForge tool system."""

from __future__ import annotations

import pytest
from agentforge.core.tool import Tool, ToolResult, ToolRegistry, tool
from pydantic import BaseModel, Field


class DummyTool(Tool):
    name = "dummy"
    description = "A test tool"

    class Parameters(BaseModel):
        message: str = Field(description="A message")

    async def execute(self, message: str, **kwargs) -> ToolResult:
        return ToolResult.ok(f"Echo: {message}", {"message": message})


class FailingTool(Tool):
    name = "failer"
    description = "Always fails"

    async def execute(self, **kwargs) -> ToolResult:
        raise RuntimeError("Intentional failure")


@pytest.mark.asyncio
async def test_tool_execution():
    tool = DummyTool()
    result = await tool.safe_execute(message="hello")
    assert result.success
    assert result.output == "Echo: hello"
    assert result.data == {"message": "hello"}
    assert result.duration > 0


@pytest.mark.asyncio
async def test_tool_failure():
    tool = FailingTool()
    result = await tool.safe_execute()
    assert not result.success
    assert "Intentional failure" in result.error


@pytest.mark.asyncio
async def test_tool_registry():
    registry = ToolRegistry()
    dummy = DummyTool()
    registry.register(dummy)
    assert len(registry) == 1
    assert "dummy" in registry
    assert registry.get("dummy") is dummy
    with pytest.raises(ValueError):
        registry.register(dummy)
    registry.register(dummy, replace=True)


@pytest.mark.asyncio
async def test_tool_registry_get_or_raise():
    registry = ToolRegistry()
    with pytest.raises(KeyError):
        registry.get_or_raise("nonexistent")


@pytest.mark.asyncio
async def test_tool_to_openai():
    dummy = DummyTool()
    schema = dummy.to_openai_tool()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "dummy"
    assert "parameters" in schema["function"]


@pytest.mark.asyncio
async def test_tool_decorator():
    @tool(name="test_fn", description="A test function tool")
    async def test_fn(text: str, count: int = 1) -> str:
        return (text + " ") * count

    result = await test_fn.execute(text="hi", count=3)
    assert result.success
    assert "hi hi hi" in result.output
