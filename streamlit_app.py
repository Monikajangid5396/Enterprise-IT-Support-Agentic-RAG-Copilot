import json
import os
import urllib.error
import urllib.request
from typing import Any
import streamlit as st

st.set_page_config(
    page_title="Enterprise IT Support Agentic RAG Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_default_backend_url() -> str:
    env_url = os.getenv("BACKEND_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    try:
        secret_url = st.secrets.get("BACKEND_URL", "")
        if secret_url:
            return str(secret_url).strip().rstrip("/")
    except Exception:
        pass
    return "http://localhost:8081"


def _http_request(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> tuple[int, str]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def check_health(base_url: str) -> tuple[bool, str]:
    try:
        code, body = _http_request(f"{base_url}/api/health", timeout=5)
        if code == 200:
            data = json.loads(body)
            return True, f"Connected ({data.get('service', 'API')})"
        return False, f"Unhealthy (HTTP {code})"
    except Exception as exc:
        return False, f"Unreachable ({type(exc).__name__})"


def ask_backend(base_url: str, question: str) -> dict[str, Any]:
    code, body = _http_request(
        f"{base_url}/api/chat",
        method="POST",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=90,
    )
    try:
        payload = json.loads(body)
    except ValueError:
        payload = {"detail": body or f"HTTP {code}"}
    if code >= 400:
        raise RuntimeError(payload.get("detail") or f"Request failed with HTTP {code}")
    return payload


def ingest_document(base_url: str, admin_key: str, uploaded_file: Any) -> dict[str, Any]:
    boundary = "----StreamlitIngestBoundary7MA4YWxkTrZu0gW"
    filename = uploaded_file.name.replace('"', "")
    content_type = uploaded_file.type or "application/octet-stream"
    file_bytes = uploaded_file.getvalue()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    code, raw = _http_request(
        f"{base_url}/api/ingest",
        method="POST",
        data=body,
        headers={
            "X-Admin-Key": admin_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        timeout=120,
    )
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = {"detail": raw or f"HTTP {code}"}
    if code >= 400:
        raise RuntimeError(payload.get("detail") or f"Upload failed with HTTP {code}")
    return payload


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "How can I help with IT support today? Ask about internal policies "
                "(VPN, MFA, passwords, software) or current external vendor outages."
            ),
            "source_used": "",
            "trace": [],
            "citations": [],
        }
    ]
if "last_trace" not in st.session_state:
    st.session_state.last_trace = []
if "last_source" not in st.session_state:
    st.session_state.last_source = "—"
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:
    st.markdown("### 🛡️ IT Support Copilot")
    st.caption("LangGraph + Groq + FastEmbed + Pinecone + Tavily")

    backend_url = st.text_input(
        "FastAPI Backend URL",
        value=get_default_backend_url(),
        help="Default local Docker URL is http://localhost:8081. On cloud, set BACKEND_URL.",
    ).strip().rstrip("/")

    healthy, health_msg = check_health(backend_url)
    if healthy:
        st.success(health_msg)
    else:
        st.error(health_msg)

    st.divider()
    st.markdown("#### Agent Trace")
    st.caption(f"Final Source: **{st.session_state.last_source}**")
    if st.session_state.last_trace:
        for step in st.session_state.last_trace:
            st.markdown(f"- `{step}`")
    else:
        st.info("Send a question to inspect LangGraph routing and grading decisions.")

    st.divider()
    st.markdown("#### Admin Document Ingestion")
    admin_key = st.text_input("Admin API Key (`X-Admin-Key`)", type="password")
    uploaded_file = st.file_uploader(
        "Upload policy/runbook (.pdf, .txt, .md, .docx)",
        type=["pdf", "txt", "md", "docx"],
    )
    if st.button("Index Document", use_container_width=True):
        if not uploaded_file:
            st.warning("Please select a file first.")
        elif not admin_key:
            st.warning("Please enter the Admin API key.")
        else:
            with st.spinner("Chunking, embedding with FastEmbed, and indexing into Pinecone..."):
                try:
                    res = ingest_document(backend_url, admin_key, uploaded_file)
                    st.success(
                        f"Indexed `{res.get('file')}`: {res.get('chunks')} chunks "
                        f"({res.get('ids_created')} vectors)."
                    )
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.last_trace = []
        st.session_state.last_source = "—"
        st.rerun()

st.title("Enterprise IT Support Agentic RAG Copilot")
st.caption("Private company knowledge base first; external web search only when private evidence is weak.")

col1, col2, col3 = st.columns(3)
if col1.button("How do I connect to the company VPN?", use_container_width=True):
    st.session_state.pending_question = "How do I connect to the company VPN?"
if col2.button("What is our password reset policy?", use_container_width=True):
    st.session_state.pending_question = "What is our password reset policy?"
if col3.button("What is the latest Microsoft Teams outage guidance?", use_container_width=True):
    st.session_state.pending_question = "What is the latest Microsoft Teams outage guidance?"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("source_used"):
            st.caption(f"Source: `{msg['source_used']}`")
        citations = msg.get("citations") or []
        if citations:
            with st.expander(f"Sources ({len(citations)})", expanded=False):
                for cite in citations:
                    title = cite.get("title") or cite.get("url") or "Source"
                    url = cite.get("url") or ""
                    if url:
                        st.markdown(f"- [{title}]({url})")
                    else:
                        st.markdown(f"- {title} (`{cite.get('type', 'private_kb')}`)")

user_input = st.chat_input("Ask an IT support question...")
prompt = st.session_state.pending_question or user_input
st.session_state.pending_question = None

if prompt:
    cleaned_prompt = prompt.strip()
    if len(cleaned_prompt) < 2:
        st.warning("Please enter at least 2 characters.")
    else:
        st.session_state.messages.append({"role": "user", "content": cleaned_prompt})
        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph Agentic RAG workflow..."):
                try:
                    data = ask_backend(backend_url, cleaned_prompt)
                    answer = data.get("answer", "")
                    source = data.get("source_used", "unknown")
                    trace = data.get("trace", [])
                    citations = data.get("citations", [])

                    st.markdown(answer)
                    st.caption(f"Source: `{source}`")
                    if citations:
                        with st.expander(f"Sources ({len(citations)})", expanded=False):
                            for cite in citations:
                                title = cite.get("title") or cite.get("url") or "Source"
                                url = cite.get("url") or ""
                                if url:
                                    st.markdown(f"- [{title}]({url})")
                                else:
                                    st.markdown(f"- {title} (`{cite.get('type', 'private_kb')}`)")

                    st.session_state.last_trace = trace
                    st.session_state.last_source = source
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "source_used": source,
                            "trace": trace,
                            "citations": citations,
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    err_msg = f"Backend error: {exc}"
                    st.error(err_msg)
                    st.session_state.last_trace = ["Request failed"]
                    st.session_state.last_source = "Error"
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": err_msg,
                            "source_used": "error",
                            "trace": ["Request failed"],
                            "citations": [],
                        }
                    )
