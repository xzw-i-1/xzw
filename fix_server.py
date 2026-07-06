import re

with open(r'C:\Users\xzw16\Documents\New project\agentforge\server.py', 'r', encoding='gbk') as f:
    content = f.read()

old = '''    if api_key:
        logger.info("Initializing RAG with OpenAI embeddings")
        provider = OpenAIEmbedding(api_key=api_key)
    else:
        logger.info("Initializing RAG with local embeddings (sentence-transformers)")
        provider = LocalEmbedding()'''

new = '''    if api_key:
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
            provider = SimpleKeywordEmbedding()'''

if old in content:
    content = content.replace(old, new)
    with open(r'C:\Users\xzw16\Documents\New project\agentforge\server.py', 'w', encoding='gbk') as f:
        f.write(content)
    print('Server.py updated successfully')
else:
    print('Pattern not found in file!')
    # Show what's around line 45-60
    lines = content.split('\n')
    for i, line in enumerate(lines[44:60], start=45):
        print(f'{i}: {line}')
