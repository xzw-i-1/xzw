from __future__ import annotations

import sys
import traceback
from io import StringIO
from typing import Any
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult


class PythonExecute(Tool):
    name = "python_execute"
    description = "Execute Python code and return the output. Use for calculations, data processing, or testing ideas."

    class Parameters(BaseModel):
        code: str = Field(description="Python code to execute")
        timeout: int = Field(default=10, description="Execution timeout in seconds")

    async def execute(self, code: str, timeout: int = 10, **kwargs: Any) -> ToolResult:
        stdout_capture = StringIO()
        stderr_capture = StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = stdout_capture
            sys.stderr = stderr_capture
            compiled = compile(code, "<agent_code>", "exec", flags=0)
            namespace: dict[str, Any] = {}
            exec(compiled, namespace)
            stdout = stdout_capture.getvalue()
            stderr = stderr_capture.getvalue()
            output = ""
            if stdout:
                output += stdout
            if stderr:
                output += f"\n[stderr]\n{stderr}"
            if not output:
                output = "(no output)"
            return ToolResult.ok(output.strip(), {"stdout": stdout, "stderr": stderr})
        except Exception as e:
            tb = traceback.format_exc()
            return ToolResult.fail(f"{type(e).__name__}: {e}\n{tb}", output=stdout_capture.getvalue())
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
