import os
import re

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb
from chromadb.config import Settings
import ollama
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "citevault_docs",
        embed_model: str = "nomic-embed-text",
    ):
        self.embed_model = embed_model
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self._rebuild_bm25_from_chroma()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate L2-normalized embeddings via local Ollama server."""
        response = ollama.embed(model=self.embed_model, input=texts)
        return response["embeddings"]

    def _rebuild_bm25_from_chroma(self) -> None:
        """Load persisted chunks from ChromaDB so BM25 survives app restarts."""
        existing = self.collection.get(include=["documents", "metadatas"])
        if not existing["ids"]:
            self.chunks = []
            self.bm25 = None
            return

        self.chunks = [
            {
                "chunk_id": doc_id,
                "text": doc_text,
                "metadata": meta,
            }
            for doc_id, doc_text, meta in zip(
                existing["ids"], existing["documents"], existing["metadatas"]
            )
        ]
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def has_source(self, source_name: str) -> bool:
        """Check whether a PDF filename is already indexed in ChromaDB."""
        existing = self.collection.get(where={"source": source_name}, limit=1)
        return len(existing["ids"]) > 0

    def delete_source(self, source_name: str) -> None:
        """Remove all chunks for a PDF safely without triggering Windows HNSW crashes."""
        existing = self.collection.get(where={"source": source_name}, include=[])
        chunk_ids = existing.get("ids") or []
        if not chunk_ids:
            return

        total_count = self.collection.count()
        if len(chunk_ids) >= total_count:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self.collection.delete(ids=chunk_ids)

        self._rebuild_bm25_from_chroma()

    def list_sources(self) -> list[dict]:
        """Return unique indexed PDF filenames along with their chunk counts."""
        existing = self.collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in existing.get("metadatas") or []:
            src = meta.get("source", "Unknown")
            counts[src] = counts.get(src, 0) + 1
        return [{"source": k, "chunks": v} for k, v in sorted(counts.items())]

    def index_chunks(self, chunks: list[dict], batch_size: int = 32) -> int:
        """Embed and upsert document chunks into ChromaDB, then refresh BM25."""
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c["chunk_id"] for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [c["metadata"] for c in batch]
            embeddings = self._embed_texts(texts)

            self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )

        self._rebuild_bm25_from_chroma()
        return len(chunks)

    def _vector_search(self, query: str, top_k: int) -> list[dict]:
        """Dense semantic search via ChromaDB."""
        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        query_embedding = self._embed_texts([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_docs),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for idx, doc_id in enumerate(results["ids"][0]):
            hits.append({
                "chunk_id": doc_id,
                "text": results["documents"][0][idx],
                "metadata": results["metadatas"][0][idx],
                "vector_score": 1.0 - results["distances"][0][idx],
            })
        return hits

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        """Sparse lexical keyword search via BM25Okapi."""
        if not self.bm25 or not self.chunks:
            return []

        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        hits = []
        for i in ranked_indices:
            if scores[i] <= 0:
                continue
            chunk = self.chunks[i]
            hits.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "bm25_score": float(scores[i]),
            })
        return hits

    def search(self, query: str, top_k: int = 30, rrf_k: int = 60) -> list[dict]:
        """Fuse dense vector and BM25 rankings using Reciprocal Rank Fusion."""
        candidate_pool = max(top_k * 2, 20)
        vector_hits = self._vector_search(query, top_k=candidate_pool)
        bm25_hits = self._bm25_search(query, top_k=candidate_pool)

        fused: dict[str, dict] = {}

        for rank, hit in enumerate(vector_hits, start=1):
            cid = hit["chunk_id"]
            fused[cid] = {
                "chunk_id": cid,
                "text": hit["text"],
                "metadata": hit["metadata"],
                "rrf_score": 1.0 / (rrf_k + rank),
                "vector_rank": rank,
                "bm25_rank": None,
            }

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["chunk_id"]
            if cid not in fused:
                fused[cid] = {
                    "chunk_id": cid,
                    "text": hit["text"],
                    "metadata": hit["metadata"],
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": rank,
                }
            fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            fused[cid]["bm25_rank"] = rank

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        return ranked[:top_k]