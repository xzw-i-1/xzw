"""Example: Creating and registering custom tools."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from agentforge.core.agent import Agent
    from agentforge.core.llm import OpenAIProvider
    from agentforge.core.tool import Tool, ToolResult, tool
    from pydantic import BaseModel, Field

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable.")
        return

    agent = Agent(
        llm_provider=OpenAIProvider(api_key=api_key, model="gpt-4o-mini"),
        system_prompt="You are a helpful assistant with custom tools.",
    )

    # Method 1: Subclass Tool
    class WeatherTool(Tool):
        name = "get_weather"
        description = "Get current weather for a city."

        class Parameters(BaseModel):
            city: str = Field(description="City name")

        async def execute(self, city: str, **kwargs) -> ToolResult:
            weather_data = {
                "Beijing": "Sunny, 28C",
                "Shanghai": "Cloudy, 25C",
                "Tokyo": "Rainy, 22C",
                "New York": "Clear, 30C",
                "London": "Overcast, 18C",
            }
            city_key = city.title()
            if city_key in weather_data:
                return ToolResult.ok(f"Weather in {city_key}: {weather_data[city_key]}")
            return ToolResult.ok(f"Simulated weather for {city}: Sunny, 22C")

    agent.register_tool(WeatherTool())

    # Method 2: Use the @tool decorator
    @tool(name="reverse_text", description="Reverse any text string")
    async def reverse_text(text: str) -> str:
        return text[::-1]

    @tool(name="count_words", description="Count words in a text")
    async def count_words(text: str) -> str:
        return f"Word count: {len(text.split())}"

    agent.register_tool(reverse_text)
    agent.register_tool(count_words)

    print("Running custom tool example...")
    response = await agent.run("What's the weather in Beijing? Also reverse the word 'hello'.")
    print(f"Agent: {response}")


if __name__ == "__main__":
    asyncio.run(main())
