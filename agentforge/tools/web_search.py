from __future__ import annotations

import json
from typing import Any
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult


class WebSearch(Tool):
    name = "web_search"
    description = "Search the web for information. Returns top results with titles and snippets."

    class Parameters(BaseModel):
        query: str = Field(description="Search query string")
        num_results: int = Field(default=5, description="Number of results to return (1-10)")

    async def execute(self, query: str, num_results: int = 5, **kwargs: Any) -> ToolResult:
        try:
            import httpx
            num_results = max(1, min(10, num_results))
            url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1"
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
            results = []
            topics = data.get("RelatedTopics", [])[:num_results]
            for topic in topics:
                if "Text" in topic:
                    results.append({"title": topic.get("Text", ""), "url": topic.get("FirstURL", ""), "snippet": topic.get("Text", "")})
            if not results and data.get("Abstract"):
                results.append({"title": data.get("Heading", ""), "url": data.get("AbstractURL", ""), "snippet": data.get("Abstract", "")})
            if not results:
                return ToolResult.ok(f"No results found for '{query}'.")
            output_lines = [f"Results for '{query}':"]
            for i, r in enumerate(results, 1):
                output_lines.append(f"{i}. {r['title']}")
                if r.get("snippet"):
                    output_lines.append(f"   {r['snippet'][:200]}")
            return ToolResult.ok("\n".join(output_lines), {"results": results, "query": query})
        except ImportError:
            return ToolResult.fail("httpx is required. Install: pip install httpx")
        except Exception as e:
            return ToolResult.fail(f"Search failed: {e}")
