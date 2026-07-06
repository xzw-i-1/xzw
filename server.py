"""AgentForge Web Server — 失业人员心理支持助手"""

import os
import json
import logging
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agentforge.core.agent import Agent
from agentforge.core.llm import OpenAIProvider
from agentforge.prompts.support_agent import SYSTEM_PROMPT, QUICK_REPLIES, RESOURCES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agentforge-server")

app = FastAPI(title="心桥 — 失业心理支持助手")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory conversation store
# ---------------------------------------------------------------------------

conversations: dict[str, list[dict[str, str]]] = {}
agents: dict[str, Agent] = {}


def get_or_create_agent(session_id: str) -> Agent:
    if session_id not in agents:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")

        provider = OpenAIProvider(
            api_key=api_key,
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=0.7,
        )
        agent = Agent(
            llm_provider=provider,
            system_prompt=SYSTEM_PROMPT,
            memory_window=50,
        )
        agents[session_id] = agent
        conversations[session_id] = []
    return agents[session_id]


def get_conversation(session_id: str) -> list[dict[str, str]]:
    if session_id not in conversations:
        conversations[session_id] = []
    return conversations[session_id]


# ---------------------------------------------------------------------------
# API Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    quick_replies: list[str]


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "心桥 — 失业心理支持助手"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or uuid.uuid4().hex[:16]
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        agent = get_or_create_agent(session_id)
        conv = get_conversation(session_id)

        conv.append({"role": "user", "content": req.message})
        reply = await agent.run(req.message)

        conv.append({"role": "assistant", "content": reply})
        if len(conv) > 100:
            conv[:] = conv[-100:]

        return ChatResponse(
            reply=reply,
            session_id=session_id,
            quick_replies=QUICK_REPLIES,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Chat error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    conv = get_conversation(session_id)
    return {"history": conv[-20:]}


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    if session_id in conversations:
        conversations[session_id] = []
    if session_id in agents:
        agents[session_id].reset()
    return {"status": "cleared"}


@app.get("/api/resources")
async def get_resources():
    return {"resources": RESOURCES}


# ---------------------------------------------------------------------------
# Serve static files
# ---------------------------------------------------------------------------

static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"🌉 心桥 — 失业心理支持助手启动: http://localhost:{port}")
    print(f"   请先设置 OPENAI_API_KEY 环境变量")
    uvicorn.run(app, host=host, port=port)
