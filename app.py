"""Streamlit UI.   Run: streamlit run app.py"""
import streamlit as st

from src.rag import pipeline
from src.rag.llm import LLMError
from src.rag.prompt import DEFAULT_PROMPT
from src.schemas.rag import RAGRequest

st.set_page_config(page_title="News RAG", page_icon="📰", layout="wide")
st.title("📰 News RAG: with vs. without retrieval")
st.caption("Groq LLM + HuggingFace embeddings over 2024 news headlines")


@st.cache_resource(show_spinner="Loading data and embedding model (first run only)...")
def warm_up():
    pipeline.get_news_data()
    pipeline.get_embeddings()
    return True


warm_up()

with st.sidebar:
    top_k = st.slider("Top K", 1, 20, 5)
    template = st.text_area(
        "Custom prompt (optional)", placeholder=DEFAULT_PROMPT, height=220,
        help="Must contain {query} and {documents}",
    )

query = st.text_input("Your question", placeholder="How is global warming progressing in 2024?")

if st.button("Get responses", type="primary", disabled=not query.strip()):
    try:
        base = dict(query=query.strip(), top_k=top_k, prompt_template=template or None)
        with st.spinner("Generating..."):
            with_rag = pipeline.llm_call(RAGRequest(**base, use_rag=True))
            without_rag = pipeline.llm_call(RAGRequest(**base, use_rag=False))
    except (LLMError, ValueError) as e:
        st.error(str(e))
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("With RAG")
            st.markdown(with_rag.answer)
            with st.expander(f"Sources ({len(with_rag.sources)})"):
                for s in with_rag.sources:
                    st.markdown(f"- [{s.title}]({s.url}) — {s.published_at}")
            with st.expander("Final prompt"):
                st.code(with_rag.prompt, language="text")
        with right:
            st.subheader("Without RAG")
            st.markdown(without_rag.answer)
