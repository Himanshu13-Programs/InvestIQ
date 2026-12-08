import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import streamlit as st  # noqa: E402

from src.common.config import (  # noqa: E402
    HYBRID_PREFETCH_LIMIT,
    LLM_MODEL,
    RERANK_CANDIDATES,
    RERANK_TOP_N,
    load_env,
)

load_env()
API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

BLACK_THEME_CSS = """
<style>
  html, body, .stApp, [data-testid="stAppViewContainer"],
  [data-testid="stHeader"], [data-testid="stBottom"],
  [data-testid="stBottomBlockContainer"] {
    background-color: #000000 !important;
    color: #ffffff !important;
  }
  h1, h2, h3, p, span, div, label, li, code {
    color: #ffffff !important;
  }
  [data-testid="stChatMessage"] {
    background-color: #0a0a0a !important;
    border: 1px solid #222222 !important;
    border-radius: 10px !important;
    color: #ffffff !important;
  }
  [data-testid="stChatInput"] textarea,
  [data-testid="stChatInput"] > div {
    background-color: #111111 !important;
    color: #ffffff !important;
    border-color: #333333 !important;
  }
  .stButton > button {
    background-color: #111111 !important;
    color: #ffffff !important;
    border: 1px solid #333333 !important;
  }
  .stCaption, small {
    color: #b5b5b5 !important;
  }
</style>
"""


def main() -> None:
    st.set_page_config(page_title="InvestIQ", layout="centered")
    st.markdown(BLACK_THEME_CSS, unsafe_allow_html=True)

    col_title, col_clear = st.columns([5, 1])
    with col_title:
        st.title("InvestIQ")
    with col_clear:
        st.write("")
        if st.button("Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask a question about your mutual fund documents...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "question": prompt,
        "mode": "hybrid_rerank",
        "top_k": RERANK_TOP_N,
        "candidate_k": RERANK_CANDIDATES,
        "prefetch_limit": HYBRID_PREFETCH_LIMIT,
        "model": LLM_MODEL,
    }

    with st.chat_message("assistant"):
        try:
            def stream_from_api():
                with httpx.stream(
                    "POST",
                    f"{API_URL}/api/chat/stream",
                    json=payload,
                    timeout=120.0,
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        evt = json.loads(line)
                        if evt["type"] == "token":
                            yield evt["text"]

            full_answer = st.write_stream(stream_from_api())
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                }
            )
        except Exception as exc:
            st.error(
                f"FastAPI request failed: {exc}\n\n"
                "Make sure FastAPI (`uvicorn api.main:app --reload`) and Ollama are running."
            )


if __name__ == "__main__":
    main()
