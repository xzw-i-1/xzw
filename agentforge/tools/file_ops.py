from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult


class FileRead(Tool):
    name = "file_read"
    description = "Read the contents of a file."

    class Parameters(BaseModel):
        path: str = Field(description="Absolute or relative path to the file")

    async def execute(self, path: str, **kwargs: Any) -> ToolResult:
        try:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                return ToolResult.fail(f"File not found: {p}")
            if not p.is_file():
                return ToolResult.fail(f"Not a file: {p}")
            content = p.read_text(encoding="utf-8")
            return ToolResult.ok(content, {"path": str(p), "size": len(content), "lines": content.count("\n") + 1})
        except Exception as e:
            return ToolResult.fail(f"Failed to read file: {e}")


class FileWrite(Tool):
    name = "file_write"
    description = "Write content to a file. Creates parent directories if needed."

    class Parameters(BaseModel):
        path: str = Field(description="Path to write the file to")
        content: str = Field(description="Content to write to the file")

    async def execute(self, path: str, content: str, **kwargs: Any) -> ToolResult:
        try:
            p = Path(path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return ToolResult.ok(f"Written {len(content)} bytes to {p}", {"path": str(p), "size": len(content)})
        except Exception as e:
            return ToolResult.fail(f"Failed to write file: {e}")


class FileList(Tool):
    name = "file_list"
    description = "List files and directories in a given path."

    class Parameters(BaseModel):
        path: str = Field(default=".", description="Directory to list")
        pattern: str = Field(default="*", description="Glob pattern to filter (e.g., '*.py')")

    async def execute(self, path: str = ".", pattern: str = "*", **kwargs: Any) -> ToolResult:
        try:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                return ToolResult.fail(f"Path not found: {p}")
            if not p.is_dir():
                return ToolResult.fail(f"Not a directory: {p}")
            items = list(p.glob(pattern))
            lines = [f"Contents of {p}:"]
            for item in sorted(items):
                marker = "[D]" if item.is_dir() else "[F]"
                size = item.stat().st_size if item.is_file() else 0
                lines.append(f"  {marker} {item.name} ({size} bytes)" if size else f"  {marker} {item.name}")
            if not lines:
                lines.append("  (empty)")
            return ToolResult.ok("\n".join(lines), {"path": str(p), "items": [str(i) for i in items]})
        except Exception as e:
            return ToolResult.fail(f"Failed to list directory: {e}")
