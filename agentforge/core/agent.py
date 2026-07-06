from __future__ import annotations

import json
import logging
import time
from typing import Any

from agentforge.core.config import Config
from agentforge.core.llm import (
    BaseLLMProvider,
    LLMResponse,
    OpenAIProvider,
    AnthropicProvider,
    OllamaProvider,
)
from agentforge.core.memory import (
    BaseMemory,
    MemoryItem,
    ShortTermMemory,
    WorkingMemory,
    LongTermMemory,
)
from agentforge.core.planner import Planner, TaskStatus
from agentforge.core.tool import Tool, ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


class Agent:
    """AgentForge main agent class.

    Orchestrates LLM calls, tool execution, memory management, and optional
    task planning into a coherent reasoning loop.

    Typical usage::

        from agentforge import Agent
        from agentforge.core.llm import OpenAIProvider
        from agentforge.tools.calculator import Calculator

        agent = Agent(llm_provider=OpenAIProvider(model="gpt-4"))
        agent.register_tool(Calculator())

        response = await agent.run("What is 42 * 42?")
        print(response)
    """

    def __init__(
        self,
        llm_provider: BaseLLMProvider | None = None,
        system_prompt: str | None = None,
        config: Config | None = None,
        **config_kwargs: Any,
    ) -> None:
        self.config = config or Config.from_env(**config_kwargs)
        if system_prompt:
            self.config.system_prompt = system_prompt

        self._setup_logging()

        self.llm_provider = llm_provider or self._create_provider()
        self.tool_registry = ToolRegistry()
        self.short_term_memory = ShortTermMemory(window=self.config.memory_window)
        self.working_memory = WorkingMemory()
        self.long_term_memory = LongTermMemory(db_path=self.config.memory_db_path)
        self.planner = Planner()
        self._conversation: list[dict[str, str]] = []
        self._iteration_count = 0
        self._history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _setup_logging(self) -> None:
        level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            filename=self.config.log_file,
        )
        if not self.config.log_file:
            logging.getLogger().addHandler(logging.StreamHandler())

    def _create_provider(self) -> BaseLLMProvider:
        providers = {
            "openai": OpenAIProvider,
            "anthropic": AnthropicProvider,
            "ollama": OllamaProvider,
        }
        provider_cls = providers.get(self.config.llm_provider.lower())
        if not provider_cls:
            raise ValueError(
                f"Unknown provider '{self.config.llm_provider}'. "
                f"Available: {list(providers)}"
            )
        kwargs = {
            "model": self.config.llm_model,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        if self.config.llm_api_key:
            kwargs["api_key"] = self.config.llm_api_key
        if self.config.llm_base_url:
            kwargs["base_url"] = self.config.llm_base_url
        return provider_cls(**kwargs)

    # ------------------------------------------------------------------
    # Tool management
    # ------------------------------------------------------------------

    def register_tool(self, tool: Tool, *, replace: bool = False) -> None:
        """Register a tool for the agent to use."""
        self.tool_registry.register(tool, replace=replace)

    def register_tools(self, *tools: Tool) -> None:
        """Register multiple tools at once."""
        for tool in tools:
            self.register_tool(tool)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def add_system_message(self, content: str) -> None:
        self._conversation.append({"role": "system", "content": content})

    def add_user_message(self, content: str) -> None:
        self._conversation.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self._conversation.append({"role": "assistant", "content": content})

    def _build_messages(self) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.config.system_prompt}]
        if self.config.planner_enabled:
            plan_context = self.planner.get_plan_context()
            if plan_context:
                messages.append({"role": "system", "content": f"Current plan:\n{plan_context}"})

        recent = self.short_term_memory.to_messages()
        messages.extend(recent)

        if len(messages) < 2:
            messages.extend(self._conversation[-self.config.memory_window * 2:])

        return messages

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    async def _execute_tool_call(self, tool_call: dict[str, Any]) -> ToolResult:
        fn_info = tool_call.get("function", {})
        tool_name = fn_info.get("name", "")
        raw_args = fn_info.get("arguments", "{}")

        tool_obj = self.tool_registry.get(tool_name)
        if not tool_obj:
            return ToolResult.fail(f"Tool '{tool_name}' not found. Available: {list(self.tool_registry.tools)}")

        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as e:
            return ToolResult.fail(f"Invalid JSON arguments for '{tool_name}': {e}")

        logger.info("Executing tool: %s with args: %s", tool_name, parsed_args)
        return await tool_obj.safe_execute(**parsed_args)

    # ------------------------------------------------------------------
    # Core reasoning loop
    # ------------------------------------------------------------------

    async def run(self, user_input: str | None = None, *, stream: bool = False) -> str:
        """Process user input and return the agent's final response.

        Args:
            user_input: The user's message. If None, continues from conversation context.
            stream: If True, returns a generator yielding response chunks.

        Returns:
            The agent's response text.
        """
        if user_input:
            self.add_user_message(user_input)
            self.short_term_memory.add(MemoryItem(role="user", content=user_input))

        if stream:
            return await self._run_streaming()
        return await self._run_standard()

    async def _run_standard(self) -> str:
        self._iteration_count = 0
        while self._iteration_count < self.config.max_iterations:
            self._iteration_count += 1
            logger.debug("Iteration %d/%d", self._iteration_count, self.config.max_iterations)

            messages = self._build_messages()
            tools = self.tool_registry.to_openai_tools() if self.tool_registry else None

            try:
                response = await self.llm_provider.chat(messages, tools=tools)
            except Exception as e:
                logger.error("LLM call failed: %s", e)
                return f"Error: LLM call failed - {e}"

            self._history.append({
                "iteration": self._iteration_count,
                "messages": messages,
                "response": response,
            })

            if not response.tool_calls:
                content = response.content
                self.short_term_memory.add(MemoryItem(role="assistant", content=content))
                self.add_assistant_message(content)

                if response.usage:
                    logger.info("Usage: %s", response.usage)
                return content

            tool_results: list[ToolResult] = []
            for tc in response.tool_calls:
                result = await self._execute_tool_call(tc)
                tool_results.append(result)

                self._conversation.append({
                    "role": "assistant",
                    "content": f"Calling tool: {tc['function']['name']}",
                })
                self.short_term_memory.add(MemoryItem(
                    role="assistant", content=f"Tool call: {tc['function']['name']}"
                ))

                self._conversation.append({
                    "role": "tool",
                    "content": result.output,
                    "tool_call_id": tc.get("id", ""),
                })
                self.short_term_memory.add(MemoryItem(
                    role="tool",
                    content=result.output,
                    metadata={"tool": tc["function"]["name"], "success": result.success},
                ))

            if self.config.planner_enabled:
                await self._update_plan_from_results(tool_results)

            total_tool_calls = len([tr for tr in tool_results if tr.success])
            if total_tool_calls >= self.config.max_tool_calls:
                logger.info("Max tool calls (%d) reached, returning.", self.config.max_tool_calls)
                summary = []
                for i, tr in enumerate(tool_results):
                    summary.append(f"Step {i + 1}: {'OK' if tr.success else 'FAIL'} - {tr.output[:100]}")
                return "\n".join(summary)

        return "Max iterations reached. Consider increasing max_iterations or simplifying the task."

    async def _run_streaming(self) -> Any:
        messages = self._build_messages()
        tools = self.tool_registry.to_openai_tools() if self.tool_registry else None
        stream = await self.llm_provider.chat_stream(messages, tools=tools)
        return stream

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    async def plan(self, goal: str) -> list[Any]:
        """Decompose a goal into a sequence of tasks.

        Args:
            goal: The high-level goal to decompose.

        Returns:
            List of created Task objects.
        """
        messages = [
            {"role": "system", "content": "You are a task planner. Decompose the following goal into clear, sequential steps."},
            {"role": "user", "content": f"Decompose this goal into steps:\n\n{goal}"},
        ]
        try:
            response = await self.llm_provider.chat(messages)
            tasks = self.planner.decompose(goal, response.content)
            return tasks
        except Exception as e:
            logger.error("Planning failed: %s", e)
            return [self.planner.create_task(description=goal)]

    async def _update_plan_from_results(self, results: list[ToolResult]) -> None:
        current = self.planner.current_task
        if current:
            if all(r.success for r in results):
                self.planner.update_task_status(
                    current.id, TaskStatus.COMPLETED,
                    result="\n".join(r.output for r in results),
                )
            else:
                self.planner.update_task_status(current.id, TaskStatus.FAILED)
            ready = self.planner.get_ready_tasks()
            if ready:
                next_task = ready[0]
                next_task.mark_in_progress()
                self.planner._current_task_id = next_task.id

    async def execute_plan(self, plan_id: str | None = None) -> str:
        """Execute a planned sequence of tasks.

        Args:
            plan_id: Optional specific plan to execute. If None, executes all ready tasks.

        Returns:
            Summary of execution results.
        """
        results = []
        while True:
            ready = self.planner.get_ready_tasks()
            if not ready:
                break
            for task in ready:
                task.mark_in_progress()
                self.planner._current_task_id = task.id
                response = await self.run(f"Continue with: {task.description}")
                task.mark_completed(result=response)
                results.append(f"[OK] {task.description}: {response[:100]}")
        progress = self.planner.get_progress()
        summary = f"Plan executed: {progress['completed']}/{progress['total']} tasks completed ({progress['percentage']}%)."
        if results:
            summary += "\n" + "\n".join(results)
        return summary

    # ------------------------------------------------------------------
    # Self-reflection
    # ------------------------------------------------------------------

    async def reflect(self) -> str:
        """Ask the agent to reflect on its recent performance.

        Returns:
            Self-reflection text from the LLM.
        """
        recent = self.short_term_memory.get_recent(10)
        context = "\n".join(f"{item.role}: {item.content[:200]}" for item in recent)
        messages = [
            {"role": "system", "content": "You are reflecting on your recent conversation. Analyze your responses and identify areas for improvement."},
            {"role": "user", "content": f"Recent conversation:\n{context}\n\nReflect on your performance. What went well? What could you improve?"},
        ]
        try:
            response = await self.llm_provider.chat(messages)
            self.short_term_memory.add(MemoryItem(role="assistant", content=response.content, metadata={"type": "reflection"}))
            return response.content
        except Exception as e:
            return f"Reflection failed: {e}"

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """Return serializable agent state."""
        return {
            "config": {k: v for k, v in self.config.__dict__.items() if not k.startswith("_")},
            "conversation": self._conversation[-10:],
            "iteration_count": self._iteration_count,
            "tools": list(self.tool_registry.tools.keys()),
            "planner": self.planner.to_dict(),
            "history": self._history[-5:],
        }

    def reset(self, *, keep_tools: bool = True) -> None:
        """Reset the agent's conversation and memory state.

        Args:
            keep_tools: If True, keep registered tools.
        """
        self._conversation.clear()
        self._iteration_count = 0
        self._history.clear()
        self.short_term_memory.clear()
        self.working_memory.clear()
        self.planner.reset()
        if not keep_tools:
            self.tool_registry.clear()
        logger.info("Agent state reset.")
