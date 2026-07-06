from __future__ import annotations

import math
from typing import Any
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult


class Calculator(Tool):
    """Evaluate mathematical expressions safely."""

    name = "calculator"
    description = "Evaluate a mathematical expression. Supports +, -, *, /, **, math functions."

    class Parameters(BaseModel):
        expression: str = Field(description="The mathematical expression to evaluate (e.g., '2 + 2 * 3', 'math.sqrt(16)')")

    async def execute(self, expression: str, **kwargs: Any) -> ToolResult:
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("_")
        }
        allowed_names.update({"abs": abs, "int": int, "float": float, "round": round, "min": min, "max": max})
        try:
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return ToolResult.ok(str(result), {"result": result, "expression": expression})
        except Exception as e:
            return ToolResult.fail(f"Failed to evaluate '{expression}': {e}")
