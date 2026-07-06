# -*- coding: utf-8 -*-
"""AgentForge Web Server — 失业心理支持助手 (with RAG)"""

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
from agentforge.rag.knowledge_base import KnowledgeBase
from agentforge.rag.embeddings import OpenAIEmbedding, LocalEmbedding
from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
from agentforge.rag.seed_data import KNOWLEDGE_DOCUMENTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("agentforge-server")

app = FastAPI(title="心桥 — 失业心理支持助手（RAG增强）")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

conversations: dict[str, list[dict[str, str]]] = {}
agents: dict[str, Agent] = {}
knowledge_base: KnowledgeBase | None = None
kb_ready = False


def get_kb() -> KnowledgeBase:
    global knowledge_base, kb_ready
    if knowledge_base is not None:
        return knowledge_base

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        logger.info("Initializing RAG with OpenAI embeddings")
        from agentforge.rag.embeddings import OpenAIEmbedding
        provider = OpenAIEmbedding(api_key=api_key)
    else:
        try:
            logger.info("Initializing RAG with sentence-transformers")
            from agentforge.rag.embeddings import LocalEmbedding
            provider = LocalEmbedding()
        except ImportError:
            logger.info("Initializing RAG with keyword fallback")
            from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
            provider = SimpleKeywordEmbedding()

    knowledge_base = KnowledgeBase(embedding_provider=provider)
    logger.info("Knowledge base initialized with dimension %d", knowledge_base.embedding.dimension)
    return knowledge_base


async def ensure_kb_seeded():
    global kb_ready
    if kb_ready:
        return
    kb = get_kb()
    if await kb.count() == 0:
        logger.info("Seeding knowledge base with %d documents...", len(KNOWLEDGE_DOCUMENTS))
        await kb.add_documents(KNOWLEDGE_DOCUMENTS)
        logger.info("Knowledge base seeded: %d documents", await kb.count())
    kb_ready = True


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
    rag_used: bool = False


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    kb_count = await get_kb().count() if knowledge_base else 0
    return {
        "status": "ok",
        "service": "心桥 — 失业心理支持助手（RAG增强）",
        "kb_documents": kb_count,
    }


@app.on_event("startup")
async def startup():
    try:
        await ensure_kb_seeded()
    except Exception as e:
        logger.warning("KB seeding skipped: %s", e)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or uuid.uuid4().hex[:16]
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        agent = get_or_create_agent(session_id)
        conv = get_conversation(session_id)

        rag_used = False
        augmented_prompt = SYSTEM_PROMPT

        # RAG: augment prompt with relevant knowledge
        try:
            kb = get_kb()
            if await kb.count() > 0:
                augmented_prompt = await kb.augment_prompt(req.message, SYSTEM_PROMPT, top_k=3)
                rag_used = augmented_prompt != SYSTEM_PROMPT
                if rag_used:
                    logger.info("RAG context added for query: %s", req.message[:50])
        except Exception as e:
            logger.warning("RAG query failed: %s", e)

        # Temporarily override agent's system prompt with augmented one
        original_prompt = agent.config.system_prompt
        agent.config.system_prompt = augmented_prompt

        conv.append({"role": "user", "content": req.message})
        reply = await agent.run(req.message)

        # Restore original prompt
        agent.config.system_prompt = original_prompt

        conv.append({"role": "assistant", "content": reply})
        if len(conv) > 100:
            conv[:] = conv[-100:]

        return ChatResponse(
            reply=reply,
            session_id=session_id,
            quick_replies=QUICK_REPLIES,
            rag_used=rag_used,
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


@app.get("/api/kb/status")
async def kb_status():
    kb = get_kb()
    count = await kb.count()
    return {
        "enabled": True,
        "documents": count,
        "dimension": kb.embedding.dimension,
        "provider": type(kb.embedding).__name__,
    }


@app.post("/api/kb/query")
async def kb_query(query: str, top_k: int = 3):
    kb = get_kb()
    results = await kb.search(query, top_k=top_k)
    return {
        "results": [
            {
                "content": d.content,
                "category": d.metadata.get("category", ""),
                "score": round(d.score, 4),
            }
            for d in results
        ]
    }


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
    print(f"?? 心桥 — 失业心理支持助手启动: http://localhost:{port}")
    print(f"   RAG: {'已启用' if os.getenv('OPENAI_API_KEY') else '使用本地模型（需安装 sentence-transformers）'}")
    print(f"   设置 OPENAI_API_KEY 环境变量可获得更好的 RAG 效果")
    uvicorn.run(app, host=host, port=port)
