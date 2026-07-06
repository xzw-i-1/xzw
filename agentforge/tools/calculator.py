from __future__ import annotations

import math
from typing import Any
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult


class Calculator(Tool):
    name = "calculator"
    description = "Evaluate a mathematical expression. Supports +, -, *, /, **, pow, sqrt, sin, cos."

    class Parameters(BaseModel):
        expression: str = Field(description="Math expression to evaluate (e.g., '2 + 2', 'sqrt(16)')")

    async def execute(self, expression: str, **kwargs: Any) -> ToolResult:
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        allowed.update({"abs": abs, "int": int, "float": float, "round": round, "min": min, "max": max})
        try:
            result = eval(expression, {"__builtins__": {}}, allowed)
            return ToolResult.ok(str(result), {"result": result, "expression": expression})
        except Exception as e:
            return ToolResult.fail(f"Failed: {e}")
