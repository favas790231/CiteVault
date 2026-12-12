import ollama
from flashrank import Ranker, RerankRequest
from src.retriever import HybridRetriever


class CiteVaultEngine:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker_model: str = "ms-marco-MiniLM-L-12-v2",
        llm_model: str = "gemma3:1b",
        min_rerank_score: float = -8.5,
    ):
        self.retriever = retriever or HybridRetriever()
        self.reranker = Ranker(model_name=reranker_model, cache_dir=".model_cache")
        self.llm_model = llm_model
        self.min_rerank_score = min_rerank_score

    def rerank(self, query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
        """Score lowercase (query, chunk) pairs via ONNX cross-encoder for case-insensitive ranking."""
        if not candidates:
            return []

        passages = [
            {"id": idx, "text": item["text"].lower(), "meta": item}
            for idx, item in enumerate(candidates)
        ]
        rerank_request = RerankRequest(query=query.lower(), passages=passages)
        results = self.reranker.rerank(rerank_request)

        ranked = []
        for res in results:
            score = float(res["score"])
            if score >= self.min_rerank_score:
                chunk = res["meta"]
                chunk["rerank_score"] = round(score, 4)
                ranked.append(chunk)

        return ranked[:top_n]

    def generate_answer(
        self, query: str, top_k_retrieve: int = 30, top_n_rerank: int = 4
    ) -> dict:
        """Retrieve, rerank, and generate a grounded answer with page citations."""
        clean_q = query.strip().lower().rstrip("!?.,")
        if clean_q in {"hi", "hey", "hello", "hii", "yo", "good morning", "good evening"}:
            return {
                "answer": "Hello! Ask me any question about your indexed PDF documents and I will answer with page-level citations.",
                "citations": [],
            }

        normalized_query = query.strip()
        candidates = self.retriever.search(normalized_query, top_k=top_k_retrieve)
        top_chunks = self.rerank(normalized_query, candidates, top_n=top_n_rerank)

        if not top_chunks:
            return {
                "answer": "Not mentioned in the uploaded document.",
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
                "rerank_score": chunk["rerank_score"],
                "snippet": chunk["text"][:220] + "...",
            })

        context_text = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "Answer the question strictly using ONLY the facts explicitly written in the Excerpts below.\n"
            "Rules:\n"
            "1. Read all Excerpts carefully before answering.\n"
            "2. NEVER guess, invent, or add names, institutions, dates, or facts that are not written in the Excerpts.\n"
            "3. Cite the supporting excerpt number (e.g., [1]) at the end of your sentence.\n"
            "4. Only if the answer is completely absent from all Excerpts, reply: 'Not mentioned in the uploaded document.'\n\n"
            f"Excerpts:\n{context_text}\n\n"
            f"Question: {normalized_query}\n\n"
            "Answer:"
        )

        response = ollama.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0},
        )

        return {
            "answer": response["message"]["content"].strip(),
            "citations": citations,
        }