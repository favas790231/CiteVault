import os
import re
from pathlib import Path

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb
from chromadb.config import Settings
import ollama
from rank_bm25 import BM25Okapi
from src.ingestion import ingest_pdf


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
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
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
        """Remove all chunks belonging to a specific PDF and rebuild BM25."""
        self.collection.delete(where={"source": source_name})
        self._rebuild_bm25_from_chroma()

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

    def search(self, query: str, top_k: int = 8, rrf_k: int = 60) -> list[dict]:
        """Fuse dense vector and BM25 rankings using Reciprocal Rank Fusion."""
        candidate_pool = max(top_k * 2, 10)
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


if __name__ == "__main__":
    print("Starting CiteVault Hybrid Retriever...")
    sample_files = list(Path("data").glob("*.pdf"))
    if not sample_files:
        print("Place at least one PDF inside 'data/' and run again.")
    else:
        pdf_path = sample_files[0]
        retriever = HybridRetriever()

        if retriever.has_source(pdf_path.name):
            print(f"'{pdf_path.name}' is already indexed ({retriever.collection.count()} chunks in ChromaDB).")
        else:
            print(f"Chunking '{pdf_path.name}'...")
            chunks = ingest_pdf(str(pdf_path))
            print(f"Generated {len(chunks)} chunks. Embedding into ChromaDB + BM25...")
            indexed_count = retriever.index_chunks(chunks)
            print(f"Indexed {indexed_count} chunks from '{pdf_path.name}' into ChromaDB + BM25.")

        sample_query = input("\nEnter a test search query from your PDF: ").strip()
        if sample_query:
            results = retriever.search(sample_query, top_k=3)
            for idx, res in enumerate(results, start=1):
                print(
                    f"\n[{idx}] RRF: {res['rrf_score']:.4f} | "
                    f"Vector Rank: {res['vector_rank']} | BM25 Rank: {res['bm25_rank']} | "
                    f"Source: {res['metadata']['source']} (p.{res['metadata']['page']})"
                )
                print(res["text"][:300] + "...")