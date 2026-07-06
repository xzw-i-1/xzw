"""
Configuration management for AgentForge.

Supports loading config from environment variables, .env files, and dict overrides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Config:
    """Central configuration for an AgentForge agent.

    Config is resolved with the following priority (highest first):
    1. Explicit kwargs passed to the constructor
    2. Environment variables (AGENTFORGE_KEY format)
    3. Default values

    Attributes:
        llm_provider: LLM provider name ("openai", "anthropic", "ollama").
        llm_model: Model name (e.g. "gpt-4", "claude-3-opus").
        llm_api_key: API key for the provider.
        llm_base_url: Optional base URL for API (useful for proxies or local servers).
        llm_temperature: Sampling temperature (0.0 - 2.0).
        llm_max_tokens: Maximum tokens per response.
        system_prompt: System prompt for the agent.
        max_tool_calls: Maximum tool calls per step.
        max_iterations: Maximum reasoning steps before forced stop.
        memory_window: Number of recent messages to keep in short-term memory.
        memory_db_path: Path to long-term memory SQLite database.
        tool_timeout: Maximum execution time for a single tool call (seconds).
        planner_enabled: Whether to enable task planning.
        log_level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file: Optional log file path.
        data_dir: Directory for agent runtime data.
    """

    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096
    system_prompt: str = "You are a helpful AI assistant."
    max_tool_calls: int = 10
    max_iterations: int = 25
    memory_window: int = 20
    memory_db_path: str = "agentforge_data/memory.db"
    tool_timeout: float = 30.0
    planner_enabled: bool = False
    log_level: str = "INFO"
    log_file: str | None = None
    data_dir: str = "agentforge_data"
    _raw_overrides: dict[str, Any] = field(default_factory=dict, repr=False)

    ENV_PREFIX = "AGENTFORGE_"

    @classmethod
    def from_env(cls, **overrides: Any) -> "Config":
        """Build a Config from environment variables plus explicit overrides.

        Environment variables use the format AGENTFORGE_LLM_MODEL,
        AGENTFORGE_SYSTEM_PROMPT, etc.

        Args:
            **overrides: Explicit overrides that take highest priority.

        Returns:
            A fully resolved Config instance.
        """
        env_config: dict[str, Any] = {}
        prefix = cls.ENV_PREFIX

        for env_key, env_val in os.environ.items():
            if env_key.startswith(prefix):
                config_key = env_key[len(prefix):].lower()
                env_config[config_key] = cls._coerce_value(env_val)

        merged = {**env_config, **overrides}
        return cls(**merged)

    @staticmethod
    def _coerce_value(value: str) -> Any:
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
        if value.isdigit():
            return int(value)
        try:
            return float(value)
        except ValueError:
            return value

    def __post_init__(self) -> None:
        if self.data_dir:
            Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        if self.log_file:
            log_path = Path(self.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def resolve(self, key: str, default: Any = None) -> Any:
        return self._raw_overrides.get(key, getattr(self, key, default))

    def with_overrides(self, **overrides: Any) -> "Config":
        merged = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        merged.update(overrides)
        return Config(**merged)
