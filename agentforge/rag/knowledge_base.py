"""Knowledge Base with RAG (Retrieval-Augmented Generation)."""

from __future__ import annotations

import logging
from typing import Any

from agentforge.rag.embeddings import EmbeddingProvider, OpenAIEmbedding, LocalEmbedding
from agentforge.rag.vector_store import VectorStore, Document

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """RAG knowledge base: embed documents, search semantically, augment prompts.

    Typical usage::

        kb = KnowledgeBase(embedding_provider=OpenAIEmbedding())

        # Add knowledge
        await kb.add_document("Cognitive behavioral therapy helps with...")
        await kb.add_document("Resume tips: focus on achievements...")

        # Search
        results = await kb.search("anxiety management")
        context = kb.format_context(results)

        # Query with RAG context
        answer = await kb.query_with_context("I feel anxious about interviews", agent)
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedding = embedding_provider or LocalEmbedding()
        self.store = vector_store or VectorStore(dimension=self.embedding.dimension)

    async def add_document(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> str:
        """Add a document to the knowledge base.

        Args:
            content: The document text.
            metadata: Optional metadata (category, source, etc.).
            doc_id: Optional custom ID.

        Returns:
            The document ID.
        """
        embedding = await self.embedding.embed(content)
        doc = Document(
            id=doc_id or "",
            content=content,
            metadata=metadata or {},
            embedding=embedding,
        )
        return self.store.add(doc)

    async def add_documents(self, documents: list[dict[str, Any]]) -> list[str]:
        """Batch add documents.

        Args:
            documents: List of dicts with "content" and optional "metadata" keys.

        Returns:
            List of document IDs.
        """
        docs: list[Document] = []
        contents = [d["content"] for d in documents]
        embeddings = await self.embedding.embed_batch(contents)
        for d, emb in zip(documents, embeddings):
            import uuid
            docs.append(Document(
                id=d.get("id", uuid.uuid4().hex[:16]),
                content=d["content"],
                metadata=d.get("metadata", {}),
                embedding=emb,
            ))
        return self.store.add_many(docs)

    async def search(self, query: str, top_k: int = 5) -> list[Document]:
        """Search the knowledge base for relevant documents.

        Args:
            query: Natural language query.
            top_k: Number of results to return.

        Returns:
            List of Document objects with relevance scores.
        """
        query_embedding = await self.embedding.embed(query)
        results = self.store.search(query_embedding, top_k=top_k)
        return results

    def format_context(self, results: list[Document], max_chars: int = 2000) -> str:
        """Format search results into a context string for LLM prompts.

        Args:
            results: Documents from search().
            max_chars: Maximum characters in the context.

        Returns:
            Formatted context string.
        """
        if not results:
            return ""
        parts = ["以下是与当前对话相关的知识：\n"]
        total = 0
        for i, doc in enumerate(results, 1):
            entry = f"\n[{i}] {doc.content}\n"
            total += len(entry)
            if total > max_chars:
                break
            parts.append(entry)
        parts.append("\n请参考以上信息，结合你的专业知识来回应。")
        return "".join(parts)

    async def augment_prompt(self, query: str, system_prompt: str, top_k: int = 3) -> str:
        """Augment a system prompt with relevant knowledge from the KB.

        Args:
            query: The user's query to search for context.
            system_prompt: The original system prompt.
            top_k: Number of relevant documents to retrieve.

        Returns:
            System prompt with knowledge context appended.
        """
        if self.store.count() == 0:
            return system_prompt
        results = await self.search(query, top_k=top_k)
        context = self.format_context(results)
        if context:
            return f"{system_prompt}\n\n{context}"
        return system_prompt

    async def count(self) -> int:
        return self.store.count()

    def clear(self) -> None:
        self.store.clear()
        logger.info("Knowledge base cleared")
