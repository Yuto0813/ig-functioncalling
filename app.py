from __future__ import annotations

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from main import (
    DEFAULT_GRAPH_API_VERSION,
    DEFAULT_MODEL,
    InstagramGraphClient,
    InstagramTools,
    ToolContext,
    build_tool_registry,
    run_agent_query,
    run_agent_query_stream,
)

load_dotenv()


st.set_page_config(page_title="Instagram Analyzer", layout="wide")
st.title("Instagram Function Calling Analyzer")
st.caption("OpenAI gpt-5.2 + Instagram Graph API")


with st.sidebar:
    st.subheader("Runtime Settings")
    model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    api_version = st.text_input(
        "Graph API Version",
        value=os.getenv("IG_GRAPH_API_VERSION", DEFAULT_GRAPH_API_VERSION),
    )
    default_page_id = st.text_input("Default Page ID", value=os.getenv("IG_PAGE_ID", ""))
    default_ig_user_id = st.text_input("Default IG User ID", value=os.getenv("IG_USER_ID", ""))
    max_tool_rounds = st.slider("Max tool rounds", min_value=1, max_value=20, value=8)
    stream_mode = st.toggle("Stream output", value=True)
    verbose = st.toggle("Verbose tool log", value=True)
    show_raw = st.toggle("Show raw response JSON", value=False)

query = st.text_area(
    "分析クエリ",
    height=140,
    placeholder="例: 直近30日の投稿パフォーマンスを分析して、改善案を3つ提示して",
)

run_clicked = st.button("分析実行", type="primary", use_container_width=True)


def _compose_query_context(query_text: str, page_id: str, ig_user_id: str) -> str:
    lines = [query_text.strip()]
    runtime_context = []
    if page_id.strip():
        runtime_context.append(f"default_page_id={page_id.strip()}")
    if ig_user_id.strip():
        runtime_context.append(f"default_ig_user_id={ig_user_id.strip()}")

    if runtime_context:
        lines.append("\n[runtime_context]")
        lines.extend(runtime_context)

    return "\n".join(lines).strip()


def _build_clients(api_version_value: str, page_id: str, ig_user_id: str) -> tuple[OpenAI, dict[str, Any]]:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    meta_access_token = os.getenv("META_ACCESS_TOKEN")
    if not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY が未設定です。")
    if not meta_access_token:
        raise RuntimeError("META_ACCESS_TOKEN が未設定です。")

    openai_client = OpenAI(api_key=openai_api_key)
    ig_client = InstagramGraphClient(
        access_token=meta_access_token,
        api_version=api_version_value.strip() or DEFAULT_GRAPH_API_VERSION,
    )
    toolbox = InstagramTools(
        ToolContext(
            ig_client=ig_client,
            default_page_id=page_id.strip() or None,
            default_ig_user_id=ig_user_id.strip() or None,
            verbose=verbose,
        )
    )
    tool_registry = build_tool_registry(toolbox)
    return openai_client, tool_registry


if run_clicked:
    if not query.strip():
        st.error("分析クエリを入力してください。")
        st.stop()

    try:
        openai_client, tool_registry = _build_clients(api_version, default_page_id, default_ig_user_id)
        final_query = _compose_query_context(query, default_page_id, default_ig_user_id)

        answer_placeholder = st.empty()
        log_placeholder = st.empty()
        streamed_chunks: list[str] = []
        logs: list[str] = []

        def on_text_delta(delta: str) -> None:
            streamed_chunks.append(delta)
            answer_placeholder.markdown("".join(streamed_chunks))

        def on_status(text: str) -> None:
            if not verbose:
                return
            logs.append(text)
            log_placeholder.code("\n".join(logs[-50:]))

        with st.spinner("分析を実行中..."):
            if stream_mode:
                answer_text, raw_response = run_agent_query_stream(
                    openai_client=openai_client,
                    tool_registry=tool_registry,
                    query=final_query,
                    model=model.strip() or DEFAULT_MODEL,
                    max_tool_rounds=max_tool_rounds,
                    on_text_delta=on_text_delta,
                    on_status=on_status,
                )
                if not streamed_chunks:
                    answer_placeholder.markdown(answer_text)
            else:
                answer_text, raw_response = run_agent_query(
                    openai_client=openai_client,
                    tool_registry=tool_registry,
                    query=final_query,
                    model=model.strip() or DEFAULT_MODEL,
                    max_tool_rounds=max_tool_rounds,
                    verbose=False,
                )
                answer_placeholder.markdown(answer_text)

        st.success("分析が完了しました。")

        if show_raw:
            with st.expander("Raw Response JSON", expanded=False):
                st.json(raw_response.model_dump())

    except Exception as exc:  # noqa: BLE001
        st.error(f"実行エラー: {exc}")
