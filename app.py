import uuid
import streamlit as st
from langsmith import Client
from langchain_core.tracers.context import collect_runs

from database import load_retriever, get_reranker, load_vector_store,load_bm25
from workflow import ask_agent
from redis_client import allow_request
from config import collect_sources
from cache import get_cache_stats
from chat_store import load_messages, append_message, clear_messages

st.set_page_config(page_title="Agentic RAG", page_icon="🔎", layout="centered")

st.title("Agentic RAG Assistant")
st.caption("Ask questions grounded in the knowledge base, with automatic web fallback and citation checking.")

langsmith_client = Client()

SOURCE_BADGES = {
    "kb": ("📚 Knowledge Base", "#2563eb"),
    "web": ("🌐 Web Search", "#059669"),
    "direct": ("💬 Direct", "#6b7280"),
    "refused": ("🛡️ Blocked by Guardrail", "#dc2626"),
    "insufficient": ("🤷 Not enough evidence", "#d97706"),
    "error": ("⚠️ Error", "#dc2626"),
}

EXAMPLE_QUESTIONS = [
    "What is agentic RAG?",
    "How does query rewriting work?",
    "What's the latest AI news?",
]


@st.cache_resource
def get_retriever():
    return load_retriever()


@st.cache_resource(show_spinner=False)
def warm_up_models():
    reranker = get_reranker()
    vectorstore = load_vector_store()
    load_bm25()

    vectorstore.similarity_search("warmup", k=1)
    reranker.predict([["warmup_query", "warmup document text"]])

    return True

def get_session_id() -> str:
    sid = st.query_params.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        st.query_params["sid"] = sid
    return sid

def ask_agent_with_trace(question: str, chat_history: list[dict] | None = None):
    with collect_runs() as run_collector:
        result = ask_agent(question,chat_history=chat_history)

    trace_url = None
    if run_collector.traced_runs:
        root_run = run_collector.traced_runs[0]
        try:
            trace_url = langsmith_client.get_run_url(run=root_run)
        except Exception as e:
            print(f"[LangSmith] Could not get trace URL: {e}")

    return result, trace_url


def render_source_badge(source_used: str):
    label, color = SOURCE_BADGES.get(source_used, ("Unknown", "#6b7280"))
    st.markdown(
        f'<span style="background-color:{color}20; color:{color}; padding:3px 12px; '
        f'border-radius:12px; font-size:0.8em; font-weight:600;">{label}</span>',
        unsafe_allow_html=True,
    )


def render_sources(urls: list[str]):
    urls = list(dict.fromkeys(urls or []))
    if not urls:
        return
    with st.expander("📄 Sources"):
        for url in urls:
            st.markdown(f"- {url}")


def render_message(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("source_used"):
            render_source_badge(msg["source_used"])
            render_sources(msg.get("sources"))
        if st.session_state.get("debug_mode") and msg.get("trace_url"):
            st.markdown(f"[🔍 View reasoning trace]({msg['trace_url']})")

def render_cache_stats(slot):
    stats = get_cache_stats()
    with slot.container():
        c1, c2 = st.columns(2)
        c1.metric("Hit rate", f"{stats['hit_rate']:.0%}")
        c2.metric("Lookups", stats["total"])
        st.caption(f"Exact: {stats['exact']} · Semantic: {stats['semantic']} · Miss: {stats['miss']}")

session_id=get_session_id()
if "messages" not in st.session_state:
    st.session_state.messages=load_messages(session_id)

with st.sidebar:
    st.markdown("### About this project")
    st.markdown(
        "Agentic RAG assistant with hybrid search + reranking, "
        "input/output guardrails, PII redaction, semantic caching, "
        "and automatic web fallback for time-sensitive questions.\n\n"
    )
    st.checkbox("🔧 Debug mode (show trace links)", key="debug_mode")
    if st.button("🗑️ New chat", use_container_width=True):
        clear_messages(session_id)
        st.session_state.messages = []
        st.rerun()
    st.markdown("### Cache")
    stats_slot = st.empty()


with st.spinner("Connecting to knowledge base..."):
    retriever = get_retriever()
    warm_up_models()

st.success("Retriever ready ✅")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, example in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(example, use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()

for msg in st.session_state.messages:
    render_message(msg)

question = st.chat_input("Ask a question...")
if "pending_question" in st.session_state:
    question = st.session_state.pending_question
    del st.session_state.pending_question

if question:
    if not allow_request(limit=30,window=60):
        st.warning("The app is busy right now. Please wait a minute and try again")
        render_cache_stats(stats_slot)
        st.stop()
        
    history=[{"role":m["role"],"content":m["content"]} for m in st.session_state.messages]
    user_msg={"role":"user","content":question}
    st.session_state.messages.append(user_msg)
    
    append_message(session_id,user_msg)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                history=[
                    {"role" : m["role"], "content" : m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                result, trace_url = ask_agent_with_trace(question,chat_history=history)
                
                answer = result["answer"]
                source_used = result.get("source_used")
                sources=collect_sources(result)
                
                st.markdown(answer)
                if source_used:
                    render_source_badge(source_used)
                    render_sources(sources)
                    
                if st.session_state.get("debug_mode") and trace_url:
                    st.markdown(f"[🔍 View reasoning trace]({trace_url})")

            except Exception as e:
                answer = "Something went wrong processing your question. Please try again in a moment."
                source_used, sources, trace_url = "error", [], None
                print(f"[app.py] Unhandled error: {e}")
                st.markdown(answer)
                render_source_badge(source_used)

    assistant_msg = {
        "role": "assistant",
        "content": answer,
        "source_used": source_used,
        "sources": sources,
        "trace_url": trace_url,
    }
    st.session_state.messages.append(assistant_msg)
    append_message(session_id, assistant_msg)

render_cache_stats(stats_slot)