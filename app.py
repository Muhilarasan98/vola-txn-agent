"""Local demo chat UI for the transaction agent.

    streamlit run app.py

Reads OPENROUTER_API_KEY / OPENROUTER_MODELS from .env if present. Switch to
"Mock (offline)" in the sidebar to demo without a key or network.
"""
from __future__ import annotations

import os

import streamlit as st

from txn_pipeline import TransactionRAGPipeline, load_transactions
from txn_pipeline.config import Settings

DATA_PATH = "data/assessment_transaction_data.xlsx"


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing env vars win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@st.cache_resource
def get_data():
    return load_transactions(DATA_PATH)


@st.cache_resource
def get_pipeline(mock: bool) -> TransactionRAGPipeline:
    return TransactionRAGPipeline(df=get_data(), settings=Settings.from_env(mock_llm=mock))


def render_result(result: dict) -> None:
    st.markdown(result.get("response") or "_(no response)_")
    for path in result.get("visualizations") or []:
        if os.path.exists(path):
            st.image(path, width="stretch")
    flags = result.get("guardrail_flags") or []
    meta = [f"{result.get('latency_ms', 0)} ms", "cache hit" if result.get("cache_hit") else "cache miss"]
    st.caption(" · ".join(meta) + ("  ·  flags: " + ", ".join(f"`{f}`" for f in flags) if flags else ""))
    if result.get("warnings") or result.get("error"):
        st.warning(f"warnings: {result.get('warnings')}  error: {result.get('error')}")
    with st.expander("Details (raw result)"):
        st.json({k: v for k, v in result.items() if k != "response"}, expanded=False)


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Vola transaction agent", page_icon="💬", layout="centered")

    df = get_data()
    users = sorted(df["user_id"].unique())
    names = df.groupby("user_id")["user_name"].first().to_dict()

    # Sign-in step: identity comes from "login", never from the chat text.
    user = st.session_state.get("user_id")
    if user is None:
        st.title("💬 Vola transaction agent")
        st.subheader("Sign in")
        st.caption("Demo login: pick an account. The agent only ever sees this user's transactions.")
        choice = st.selectbox("Account", users, index=None, placeholder="Choose a user…",
                              format_func=lambda u: f"{names.get(u, u)} ({u})")
        if st.button("Sign in", type="primary", disabled=choice is None):
            st.session_state["user_id"] = choice
            st.rerun()
        return

    with st.sidebar:
        st.markdown(f"**Signed in as**  \n{names.get(user, user)}  \n`{user}`")
        if st.button("Log out"):
            st.session_state.pop("user_id", None)
            st.rerun()
        st.divider()
        st.header("Demo settings")
        has_key = bool(os.getenv("OPENROUTER_API_KEY"))
        mode = st.radio("LLM mode", ["Live (OpenRouter)", "Mock (offline)"], index=0 if has_key else 1,
                        help="Live needs OPENROUTER_API_KEY in .env")
        mock = mode.startswith("Mock")
        if not mock and not has_key:
            st.error("No OPENROUTER_API_KEY found. Add it to .env or use Mock mode.")
        if not mock:
            st.caption("Models: " + os.getenv("OPENROUTER_MODELS", "(defaults)"))
        st.divider()
        if st.button("Clear chat"):
            st.session_state.pop(f"chat_{user}", None)
            st.rerun()

    st.title("💬 Vola transaction agent")
    st.caption(f"Signed in as **{names.get(user, user)}** (`{user}`) · {'Mock' if mock else 'Live'} mode")

    chat_key = f"chat_{user}"
    history = st.session_state.setdefault(chat_key, [])
    for msg in history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_result(msg["result"])

    prompt = st.chat_input("Ask about your spending, income or savings…")
    if prompt:
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = get_pipeline(mock).run(user_id=user, prompt=prompt)
                except Exception as exc:  # keep the demo alive
                    result = {"response": f"Something went wrong: {exc}", "guardrail_flags": ["ui_error"]}
            render_result(result)
        history.append({"role": "assistant", "result": result})


if __name__ == "__main__":
    main()
