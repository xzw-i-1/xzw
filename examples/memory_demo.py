"""Example: Memory and planning capabilities."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from agentforge.core.memory import (
        MemoryItem,
        ShortTermMemory,
        WorkingMemory,
        LongTermMemory,
    )
    from agentforge.core.planner import Planner, TaskStatus

    print("=== Short-Term Memory ===")
    stm = ShortTermMemory(window=5)
    for i in range(7):
        await stm.add(MemoryItem(role="user", content=f"Message {i + 1}"))
    print(f"Stored {len(stm)} items (window=5)")
    recent = await stm.get_recent(3)
    for item in recent:
        print(f"  {item.role}: {item.content}")

    print("\n=== Working Memory ===")
    wm = WorkingMemory()
    await wm.set("current_task", "Build agent framework")
    await wm.set("progress", "45%")
    print(f"Current task: {await wm.get('current_task')}")
    print(f"Progress: {await wm.get('progress')}")

    print("\n=== Long-Term Memory ===")
    ltm = LongTermMemory(db_path="agentforge_data/example_memory.db")
    await ltm.add(MemoryItem(role="system", content="Agent started at boot time"))
    await ltm.add(MemoryItem(role="user", content="Remember this important fact: Python 3.12 is great"))
    print(f"Memory count: {await ltm.count()}")
    results = await ltm.search("Python")
    print(f"Search 'Python' found {len(results)} result(s):")
    for r in results:
        print(f"  {r.content[:60]}...")

    print("\n=== Planner ===")
    planner = Planner()
    t1 = planner.create_task("Install dependencies")
    t2 = planner.create_task("Configure environment", dependencies=[t1.id])
    t3 = planner.create_task("Run tests", dependencies=[t2.id])
    t1.mark_completed("Done")
    t2.mark_completed("Done")
    print(planner.get_plan_context())
    progress = planner.get_progress()
    print(f"\nProgress: {progress['percentage']}% ({progress['completed']}/{progress['total']})")


if __name__ == "__main__":
    asyncio.run(main())
