"""Allow running AgentForge as a module: python -m agentforge"""
import asyncio


async def main():
    import os
    from agentforge.core.agent import Agent
    from agentforge.core.llm import OpenAIProvider

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable.")
        return

    agent = Agent(
        llm_provider=OpenAIProvider(api_key=api_key, model="gpt-4o-mini"),
        system_prompt="You are a helpful assistant. Use tools when appropriate.",
    )

    print("AgentForge interactive mode. Type 'exit' to quit.")
    print("-" * 50)

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ("exit", "quit"):
                break
            response = await agent.run(user_input)
            print(f"Agent: {response}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
