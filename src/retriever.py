"""
retriever.py — chunking, embedding, and vector retrieval

Uses ChromaDB with its built-in sentence-transformer embeddings so
everything runs locally without any API keys. The tradeoff is that
the default model (all-MiniLM-L6-v2) isn't as strong as something
like text-embedding-3-small, but it's free and works offline.
"""

import uuid
import logging
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)

# tuned for legal text — 500 chars is roughly a paragraph,
# and 100-char overlap keeps us from splitting mid-sentence
DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 100


class Retriever:
    """Manages the vector store for document chunks."""

    def __init__(self, persist_dir="data/vectors", collection_name="legal_docs"):
        self.client = chromadb.PersistentClient(path=persist_dir)

        # chromaDB ships with a default sentence-transformer embedding
        # function — no API key needed
        self.embed_fn = embedding_functions.DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
        )
        self._collection_name = collection_name

    def index_document(self, doc_name, pages, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_OVERLAP):
        """
        Takes a list of page strings (from the processor), chunks them,
        and adds everything to the vector store with source metadata.
        """
        all_chunks = []
        all_metas = []

        for page_num, page_text in enumerate(pages, start=1):
            chunks = self._chunk(page_text, chunk_size, overlap)
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metas.append({
                    "source": doc_name,
                    "page": page_num,
                    "chunk_index": i,
                })

        if not all_chunks:
            logger.warning("No chunks generated from %s — skipping", doc_name)
            return 0

        ids = [str(uuid.uuid4()) for _ in all_chunks]

        self.collection.add(
            documents=all_chunks,
            ids=ids,
            metadatas=all_metas,
        )
        logger.info("Indexed %d chunks from %s", len(all_chunks), doc_name)
        return len(all_chunks)

    def retrieve(self, query, n_results=5):
        """
        Returns the top-k chunks most relevant to the query.

        Output format:
          [
            {"text": "...", "source": "file.pdf", "page": 2, "chunk_index": 0, "distance": 0.34},
            ...
          ]
        """
        count = self.collection.count()
        if count == 0:
            return []

        # don't ask for more results than we have
        k = min(n_results, count)

        results = self.collection.query(
            query_texts=[query],
            n_results=k,
        )

        hits = []
        for i in range(len(results["documents"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "page": results["metadatas"][0][i]["page"],
                "chunk_index": results["metadatas"][0][i].get("chunk_index", 0),
                "distance": results["distances"][0][i] if results.get("distances") else None,
            })
        return hits

    def format_context(self, hits):
        """
        Turns a list of retrieval hits into a formatted context block
        that we can drop straight into the LLM prompt.
        """
        parts = []
        for i, h in enumerate(hits, 1):
            header = f"[Chunk {i} — Source: {h['source']}, p.{h['page']}]"
            parts.append(f"{header}\n{h['text']}")
        return "\n\n".join(parts)

    def reset(self):
        """Wipe the collection and start fresh. Useful for testing."""
        self.client.delete_collection(self._collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self.embed_fn,
        )

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk(text, size, overlap):
        """Sliding window over text. Skips empty chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + size
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            start += size - overlap
        return chunks
