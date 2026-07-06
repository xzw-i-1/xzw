content = open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", encoding="utf-8").read()

old = """    else:
        try:
            logger.info("Initializing RAG with sentence-transformers")
            from agentforge.rag.embeddings import LocalEmbedding
            provider = LocalEmbedding()
        except ImportError:
            logger.info("Initializing RAG with keyword fallback")
            
            provider = SimpleKeywordEmbedding()"""

new = """    else:
        logger.info("Initializing RAG with keyword fallback")
        from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
        provider = SimpleKeywordEmbedding()"""

if old in content:
    content = content.replace(old, new)
    open(r"C:\Users\xzw16\Documents\New project\agentforge\server.py", "w", encoding="utf-8").write(content)
    print("Fixed: replaced sentence-transformers with keyword fallback")
else:
    print("Pattern not found!")
    print("Looking for:", repr(old[:50]))
