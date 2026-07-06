content = open(r'C:\Users\xzw16\Documents\New project\agentforge\server.py', 'r', encoding='utf-8').read()

old = '''    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        logger.info("Initializing RAG with OpenAI embeddings")
        provider = OpenAIEmbedding(api_key=api_key)
    else:
        try:
            logger.info("Initializing RAG with sentence-transformers")
            from agentforge.rag.embeddings import LocalEmbedding
            provider = LocalEmbedding()
        except ImportError:
            logger.info("Initializing RAG with keyword fallback")
            from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
            provider = SimpleKeywordEmbedding()'''

new = '''    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        logger.info("Initializing RAG with OpenAI embeddings")
        provider = OpenAIEmbedding(api_key=api_key)
    else:
        logger.info("Initializing RAG with keyword fallback (zero deps)")
        from agentforge.rag.simple_embedding import SimpleKeywordEmbedding
        provider = SimpleKeywordEmbedding()'''

content = content.replace(old, new)
open(r'C:\Users\xzw16\Documents\New project\agentforge\server.py', 'w', encoding='utf-8').write(content)
print('Fixed successfully')
