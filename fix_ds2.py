with open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", encoding="utf-8") as f:
    content = f.read()

# Replace get_kb to always use keyword embedding
old_kb = """def get_kb() -> KnowledgeBase:
    global knowledge_base, kb_ready
    if knowledge_base is not None:
        return knowledge_base

    api_key = os.getenv(\"OPENAI_API_KEY\")
    if api_key:
        logger.info(\"Initializing RAG with OpenAI embeddings\")
        from agentforge.rag.embeddings import OpenAIEmbedding
        provider = OpenAIEmbedding(api_key=api_key)
    else:
        logger.info(\"Initializing RAG with keyword fallback\")
        from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
        provider = SimpleKeywordEmbedding()

    knowledge_base = KnowledgeBase(embedding_provider=provider)
    logger.info(\"Knowledge base initialized with dimension %d\", knowledge_base.embedding.dimension)
    return knowledge_base"""

new_kb = """def get_kb() -> KnowledgeBase:
    global knowledge_base, kb_ready
    if knowledge_base is not None:
        return knowledge_base

    logger.info(\"Initializing RAG with keyword embedding (zero deps)\")
    from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
    provider = SimpleKeywordEmbedding()

    knowledge_base = KnowledgeBase(embedding_provider=provider)
    logger.info(\"Knowledge base initialized\")
    return knowledge_base"""

content = content.replace(old_kb, new_kb)

# Also update the startup message
content = content.replace(
    "print(f\"   RAG: {'\u5df2\u542f\u7528' if os.getenv('OPENAI_API_KEY') else '\u4f7f\u7528\u672c\u5730\u6a21\u578b\uff08\u9700\u5b89\u88c5 sentence-transformers\uff09'}\")",
    'print("   RAG: \u5173\u952e\u8bcd\u5339\u914d\u5f15\u64ce (\u65e0\u4f9d\u8d56)")'
)

open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", "w", encoding="utf-8").write(content)
print("Server updated for DeepSeek + keyword RAG")
