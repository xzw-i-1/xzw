"""Tests for AgentForge __init__.py package imports."""

from __future__ import annotations


def test_imports():
    """Test that all major components are importable without errors."""
    from agentforge import Agent, Tool, BaseMemory, Planner
    import agentforge.core
    import agentforge.core.config
    import agentforge.core.tool
    import agentforge.core.memory
    import agentforge.core.llm
    import agentforge.core.planner
    import agentforge.core.agent
    import agentforge.tools
    import agentforge.tools.calculator
    import agentforge.tools.web_search
    import agentforge.tools.file_ops
    import agentforge.tools.python_exec
    assert Agent is not None
    assert Tool is not None
    assert BaseMemory is not None
    assert Planner is not None
