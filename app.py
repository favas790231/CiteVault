from pathlib import Path
import streamlit as st
from src.ingestion import ingest_pdf
from src.retriever import HybridRetriever
from src.rag_engine import CiteVaultEngine

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="CiteVault | Local Hybrid RAG",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def load_engine() -> CiteVaultEngine:
    """Initialize ChromaDB, BM25, and FlashRank once across reruns."""
    retriever = HybridRetriever()
    return CiteVaultEngine(retriever=retriever)


engine = load_engine()
retriever = engine.retriever

# --- Sidebar: Document Vault & Settings ---
with st.sidebar:
    st.title("📚 CiteVault")
    st.caption("100% Local Hybrid RAG • ChromaDB + BM25 + FlashRank + Ollama")

    st.subheader("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Add one or more PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Index Uploaded PDFs", use_container_width=True):
        for uploaded in uploaded_files:
            save_path = DATA_DIR / uploaded.name
            save_path.write_bytes(uploaded.getbuffer())

            if retriever.has_source(uploaded.name):
                st.info(f"'{uploaded.name}' is already indexed.")
            else:
                with st.spinner(f"Chunking & embedding '{uploaded.name}'..."):
                    chunks = ingest_pdf(str(save_path))
                    count = retriever.index_chunks(chunks)
                st.success(f"Indexed {count} chunks from '{uploaded.name}'.")
        st.rerun()

    st.divider()
    st.subheader("Indexed Vault")
    sources = retriever.list_sources()
    if not sources:
        st.caption("No documents indexed yet. Upload a PDF above to begin.")
    else:
        for item in sources:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**{item['source']}**  \n`{item['chunks']} chunks`")
            if col2.button("🗑️", key=f"del_{item['source']}", help=f"Remove {item['source']}"):
                retriever.delete_source(item["source"])
                pdf_file = DATA_DIR / item["source"]
                if pdf_file.exists():
                    pdf_file.unlink()
                st.rerun()

    st.divider()
    with st.expander("Retrieval Settings"):
        top_k = st.slider("Hybrid RRF Candidates (top_k)", min_value=5, max_value=40, value=30)
        top_n = st.slider("Cross-Encoder Contexts (top_n)", min_value=1, max_value=8, value=3)

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Interface ---
st.header("Ask Your Documents")
st.caption("Every answer is grounded in your local PDFs with page-level citations and rerank confidence scores.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"View Verified Sources ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(
                        f"**[{c['ref']}] {c['source']} — Page {c['page']}** "
                        f"*(Rerank Score: `{c['rerank_score']}`)*"
                    )
                    st.caption(c["snippet"])

if prompt := st.chat_input("Ask a question about your indexed PDFs..."):
    if not sources:
        st.warning("Please upload and index at least one PDF in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching hybrid index, reranking, and generating answer..."):
                result = engine.generate_answer(
                    prompt, top_k_retrieve=top_k, top_n_rerank=top_n
                )
            st.markdown(result["answer"])
            if result["citations"]:
                with st.expander(f"View Verified Sources ({len(result['citations'])})"):
                    for c in result["citations"]:
                        st.markdown(
                            f"**[{c['ref']}] {c['source']} — Page {c['page']}** "
                            f"*(Rerank Score: `{c['rerank_score']}`)*"
                        )
                        st.caption(c["snippet"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
        })