import ollama
from flashrank import Ranker, RerankRequest
from src.retriever import HybridRetriever


class CiteVaultEngine:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker_model: str = "ms-marco-MiniLM-L-12-v2",
        llm_model: str = "gemma3:1b",
        min_rerank_score: float = 0.005,
    ):
        self.retriever = retriever or HybridRetriever()
        self.reranker = Ranker(model_name=reranker_model, cache_dir=".model_cache")
        self.llm_model = llm_model
        self.min_rerank_score = min_rerank_score

    def rerank(self, query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
        """Score (query, chunk) pairs jointly via ONNX cross-encoder and keep top_n."""
        if not candidates:
            return []

        passages = [
            {"id": idx, "text": item["text"], "meta": item}
            for idx, item in enumerate(candidates)
        ]
        rerank_request = RerankRequest(query=query, passages=passages)
        results = self.reranker.rerank(rerank_request)

        ranked = []
        for res in results:
            score = float(res["score"])
            if score >= self.min_rerank_score:
                chunk = res["meta"]
                chunk["rerank_score"] = score
                ranked.append(chunk)

        return ranked[:top_n]

    def generate_answer(
        self, query: str, top_k_retrieve: int = 8, top_n_rerank: int = 4
    ) -> dict:
        """Retrieve, rerank, and generate a strictly grounded answer with page citations."""
        candidates = self.retriever.search(query, top_k=top_k_retrieve)
        top_chunks = self.rerank(query, candidates, top_n=top_n_rerank)

        if not top_chunks:
            return {
                "answer": "I could not find relevant information in the indexed documents to answer that question.",
                "citations": [],
            }

        context_blocks = []
        citations = []
        for idx, chunk in enumerate(top_chunks, start=1):
            source = chunk["metadata"]["source"]
            page = chunk["metadata"]["page"]
            tag = f"[{idx}] {source} (Page {page})"
            context_blocks.append(f"{tag}:\n{chunk['text']}")
            citations.append({
                "ref": idx,
                "source": source,
                "page": page,
                "rerank_score": round(chunk["rerank_score"], 4),
                "snippet": chunk["text"][:220] + "...",
            })

        context_text = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "You are CiteVault, a helpful and accurate document assistant.\n"
            "Summarize or answer the user's query using ONLY the numbered context excerpts below.\n"
            "Rules:\n"
            "1. Every factual statement must come directly from the context excerpts.\n"
            "2. Add inline citations like [1] or [2] at the end of sentences to show which excerpt supports the fact.\n"
            "3. If the user enters a topic or keyword (like 'neural network'), explain what the context says about it.\n"
            "4. Only say 'I do not have enough information in the provided documents' if the context is completely unrelated to the query.\n\n"
            f"Context Excerpts:\n{context_text}\n\n"
            f"User Query: {query}\n\n"
            "Answer:"
        )

        response = ollama.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},
        )

        return {
            "answer": response["message"]["content"].strip(),
            "citations": citations,
        }


if __name__ == "__main__":
    print("Loading CiteVault Reranker & Engine...")
    engine = CiteVaultEngine()
    question = input("\nAsk CiteVault a question about your indexed PDF: ").strip()
    if question:
        result = engine.generate_answer(question)
        print("\n=== Answer ===")
        print(result["answer"])
        print("\n=== Verified Citations ===")
        for c in result["citations"]:
            print(
                f"[{c['ref']}] {c['source']} - Page {c['page']} "
                f"(Rerank Score: {c['rerank_score']})"
            )
            