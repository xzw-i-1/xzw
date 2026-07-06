"""Basic AgentForge example: simple conversation with tools."""

import asyncio
import os
import sys

# Add parent to path for direct execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from agentforge.core.agent import Agent
    from agentforge.core.llm import OpenAIProvider
    from agentforge.tools.calculator import Calculator

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable.")
        print("Example: $env:OPENAI_API_KEY='your-key'")
        return

    agent = Agent(
        llm_provider=OpenAIProvider(api_key=api_key, model="gpt-4o-mini"),
        system_prompt="You are a helpful assistant. Use tools to answer questions accurately.",
    )

    # Register built-in tools
    agent.register_tool(Calculator())

    print("AgentForge Basic Example")
    print("=" * 40)

    queries = [
        "Hello! What can you do?",
        "What is 42 * 42?",
        "If I have 128 apples and give away 37, how many do I have left?",
    ]

    for query in queries:
        print(f"\nUser: {query}")
        response = await agent.run(query)
        print(f"Agent: {response}")

    print("\nState:")
    state = agent.get_state()
    print(f"  Iterations: {state['iteration_count']}")
    print(f"  Tools: {state['tools']}")


if __name__ == "__main__":
    asyncio.run(main())
