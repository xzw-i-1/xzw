"""Example: End-to-end research agent with web search and planning."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from agentforge.core.agent import Agent
    from agentforge.core.config import Config
    from agentforge.core.llm import OpenAIProvider
    from agentforge.tools.calculator import Calculator

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable.")
        return

    config = Config(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        planner_enabled=True,
        max_iterations=15,
    )

    agent = Agent(
        llm_provider=OpenAIProvider(api_key=api_key),
        config=config,
    )
    agent.register_tool(Calculator())

    print("=== Research Agent with Planning ===")
    await agent.plan("Research and calculate: what is the square root of 144 plus the cube of 3?")

    print("\nPlan:")
    print(agent.planner.get_plan_context())

    print("\nExecuting plan...")
    result = await agent.execute_plan()
    print(f"\nResult: {result[:200]}...")


if __name__ == "__main__":
    asyncio.run(main())
