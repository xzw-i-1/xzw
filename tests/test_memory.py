"""Tests for AgentForge memory and planner systems."""

from __future__ import annotations

import pytest
from agentforge.core.memory import MemoryItem, ShortTermMemory, WorkingMemory, LongTermMemory
from agentforge.core.planner import Planner, TaskStatus


@pytest.mark.asyncio
async def test_short_term_memory():
    mem = ShortTermMemory(window=3)
    for i in range(5):
        await mem.add(MemoryItem(role="user", content=f"msg {i}"))
    assert len(mem) == 3
    recent = await mem.get_recent(2)
    assert len(recent) == 2
    assert recent[-1].content == "msg 4"


@pytest.mark.asyncio
async def test_short_term_search():
    mem = ShortTermMemory()
    await mem.add(MemoryItem(role="user", content="I love Python programming"))
    await mem.add(MemoryItem(role="assistant", content="Python is great for AI"))
    results = await mem.search("Python")
    assert len(results) == 2
    results = await mem.search("love")
    assert len(results) == 1


@pytest.mark.asyncio
async def test_working_memory():
    wm = WorkingMemory()
    await wm.set("key1", "value1")
    assert await wm.get("key1") == "value1"
    assert await wm.get("nonexistent", "default") == "default"


@pytest.mark.asyncio
async def test_long_term_memory():
    import tempfile, os
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    mem = LongTermMemory(db_path=db_path)
    await mem.add(MemoryItem(role="user", content="test message"))
    assert await mem.count() == 1
    recent = await mem.get_recent(5)
    assert len(recent) == 1
    await mem.clear()
    assert await mem.count() == 0


@pytest.mark.asyncio
async def test_long_term_search():
    import tempfile, os
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    mem = LongTermMemory(db_path=db_path)
    await mem.add(MemoryItem(role="user", content="The capital of France is Paris"))
    results = await mem.search("France")
    assert len(results) == 1
    results = await mem.search("Germany")
    assert len(results) == 0


@pytest.mark.asyncio
async def test_planner_create_task():
    planner = Planner()
    t1 = planner.create_task("Step 1")
    assert t1.id in planner.tasks
    assert planner.tasks[t1.id].description == "Step 1"


@pytest.mark.asyncio
async def test_planner_dependencies():
    planner = Planner()
    t1 = planner.create_task("Setup")
    t2 = planner.create_task("Build", dependencies=[t1.id])
    ready = planner.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].id == t1.id
    t1.mark_completed("done")
    ready = planner.get_ready_tasks()
    assert len(ready) == 1
    assert ready[0].id == t2.id


@pytest.mark.asyncio
async def test_planner_progress():
    planner = Planner()
    t1 = planner.create_task("Task 1")
    planner.create_task("Task 2")
    assert planner.get_progress()["percentage"] == 0
    t1.mark_completed("ok")
    assert planner.get_progress()["percentage"] == 50.0
