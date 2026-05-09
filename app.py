from __future__ import annotations

import html
from collections import Counter
from typing import Any

import streamlit as st

from core_logic import DEFAULT_MODEL, FactCheckAgent


STATUS_CONFIG = {
    "Verified": {
        "label": "✅ Verified",
        "class": "verified",
        "help": "Matches current reputable data.",
    },
    "Inaccurate": {
        "label": "⚠️ Inaccurate",
        "class": "inaccurate",
        "help": "Outdated, incomplete, or slightly wrong.",
    },
    "False": {
        "label": "❌ False",
        "class": "false",
        "help": "Unsupported or contradicted by evidence.",
    },
}


def main() -> None:
    st.set_page_config(
        page_title="Truth Layer Fact-Check Agent",
        page_icon="✅",
        layout="wide",
    )
    inject_styles()

    st.title("Truth Layer")
    st.caption("Agentic PDF claim verification with Gemini + Tavily")

    gemini_key, tavily_key, model_name, max_claims, search_results = render_sidebar()

    uploaded_file = st.file_uploader(
        "Upload a PDF to fact-check",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if "results" not in st.session_state:
        st.session_state.results = []
    if "last_file_name" not in st.session_state:
        st.session_state.last_file_name = None

    left, right = st.columns([0.72, 0.28])
    with left:
        run_clicked = st.button(
            "Run fact-check",
            type="primary",
            disabled=not uploaded_file,
            use_container_width=True,
        )
    with right:
        clear_clicked = st.button("Clear results", use_container_width=True)

    if clear_clicked:
        st.session_state.results = []
        st.session_state.last_file_name = None

    if run_clicked:
        if not gemini_key or not tavily_key:
            st.error("Add both API keys in the sidebar or Streamlit Secrets.")
            st.stop()

        assert uploaded_file is not None
        pdf_bytes = uploaded_file.getvalue()
        st.session_state.last_file_name = uploaded_file.name

        with st.status("Fact-check agent is working...", expanded=True) as status:
            try:
                agent = FactCheckAgent(
                    gemini_api_key=gemini_key,
                    tavily_api_key=tavily_key,
                    model_name=model_name,
                    max_claims=max_claims,
                    search_results=search_results,
                )

                def report(message: str) -> None:
                    status.write(message)

                st.session_state.results = agent.run(
                    pdf_bytes=pdf_bytes,
                    progress_callback=report,
                )
                status.update(label="Fact-check complete.", state="complete")
            except Exception as exc:
                status.update(label="Fact-check stopped.", state="error")
                st.error(f"Could not complete the fact-check: {exc}")
                st.stop()

    if st.session_state.results:
        render_results(st.session_state.results, st.session_state.last_file_name)
    else:
        render_empty_state()


def render_sidebar() -> tuple[str, str, str, int, int]:
    with st.sidebar:
        st.header("Agent Settings")
        st.caption("Keys can come from Streamlit Secrets or be entered here.")

        gemini_secret = get_secret("GEMINI_API_KEY")
        tavily_secret = get_secret("TAVILY_API_KEY")

        gemini_key = st.text_input(
            "Gemini API Key",
            value=gemini_secret,
            type="password",
            placeholder="Paste Gemini API key",
        )
        tavily_key = st.text_input(
            "Tavily API Key",
            value=tavily_secret,
            type="password",
            placeholder="Paste Tavily API key",
        )

        model_name = st.selectbox(
            "Gemini model",
            options=["gemini-2.5-flash", "gemini-2.5-pro"],
            index=0 if DEFAULT_MODEL == "gemini-2.5-flash" else 1,
        )
        max_claims = st.slider(
            "Maximum claims to verify",
            min_value=3,
            max_value=30,
            value=15,
            step=1,
        )
        search_results = st.slider(
            "Search results per claim",
            min_value=3,
            max_value=10,
            value=5,
            step=1,
        )

        st.divider()
        st.markdown("**Verification policy**")
        st.write("Prioritizes current 2024-2025 evidence or newer.")
        st.write("Flags stale, unsupported, and suspiciously large numbers.")

    return gemini_key, tavily_key, model_name, max_claims, search_results


def render_empty_state() -> None:
    st.info(
        "Upload a PDF and run the agent. It will extract atomic claims, search live sources, and reconcile each claim against current evidence."
    )


def render_results(results: list[dict[str, Any]], file_name: str | None) -> None:
    st.subheader("Verification Results")
    if file_name:
        st.caption(f"Source PDF: {file_name}")

    counts = Counter(result.get("status", "False") for result in results)
    total = len(results)
    verified = counts.get("Verified", 0)
    inaccurate = counts.get("Inaccurate", 0)
    false = counts.get("False", 0)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Claims checked", total)
    metric_cols[1].metric("Verified", verified)
    metric_cols[2].metric("Inaccurate", inaccurate)
    metric_cols[3].metric("False", false)

    for index, result in enumerate(results, start=1):
        render_result_card(index, result)


def render_result_card(index: int, result: dict[str, Any]) -> None:
    status = result.get("status", "False")
    config = STATUS_CONFIG.get(status, STATUS_CONFIG["False"])
    claim = html.escape(str(result.get("claim", "Unknown claim")))
    real_fact = html.escape(str(result.get("real_fact", "")))
    explanation = html.escape(str(result.get("explanation", "")))
    category = html.escape(str(result.get("category", "Other")))
    card_class = config["class"]
    status_label = config["label"]
    real_fact_display = real_fact or "No corrected fact provided."
    explanation_display = explanation or "No explanation provided."
    try:
        confidence = float(result.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0

    st.markdown(
        f"""
<div class="result-card {card_class}">
  <div class="result-header">
    <span class="badge {card_class}">{status_label}</span>
    <span class="claim-number">Claim {index} &middot; {category} &middot; Confidence {confidence:.0%}</span>
  </div>
  <div class="claim-text">{claim}</div>
  <div class="fact-label">Real fact</div>
  <div class="fact-text">{real_fact_display}</div>
  <div class="fact-label">Reasoning</div>
  <div class="fact-text">{explanation_display}</div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.expander(f"Sources for claim {index}", expanded=False):
        sources = result.get("sources", [])
        source_urls = result.get("source_urls", [])
        if sources:
            for source in sources:
                title = source.get("title") or "Untitled source"
                url = source.get("url") or ""
                content = source.get("content") or ""
                if url:
                    st.markdown(f"- [{title}]({url})")
                else:
                    st.markdown(f"- {title}")
                if content:
                    st.caption(content)
        elif source_urls:
            for url in source_urls:
                st.markdown(f"- [{url}]({url})")
        else:
            st.caption("No source URLs were returned.")

        query = result.get("search_query")
        if query:
            st.caption(f"Search query: {query}")


def get_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


def inject_styles() -> None:
    st.markdown(
        """
<style>
  .block-container {
    max-width: 1120px;
    padding-top: 2rem;
  }
  .result-card {
    border: 1px solid #d8dee4;
    border-left-width: 6px;
    border-radius: 8px;
    padding: 1rem 1.1rem;
    margin: 1rem 0 0.25rem;
    background: #ffffff;
  }
  .result-card.verified { border-left-color: #1a7f37; }
  .result-card.inaccurate { border-left-color: #9a6700; }
  .result-card.false { border-left-color: #cf222e; }
  .result-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 0.24rem 0.68rem;
    font-weight: 700;
    font-size: 0.86rem;
  }
  .badge.verified {
    color: #1a7f37;
    background: #dafbe1;
  }
  .badge.inaccurate {
    color: #9a6700;
    background: #fff8c5;
  }
  .badge.false {
    color: #cf222e;
    background: #ffebe9;
  }
  .claim-number {
    color: #57606a;
    font-size: 0.9rem;
  }
  .claim-text {
    color: #24292f;
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.45;
    margin-bottom: 0.95rem;
  }
  .fact-label {
    color: #57606a;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0;
    text-transform: uppercase;
    margin-top: 0.7rem;
  }
  .fact-text {
    color: #24292f;
    line-height: 1.5;
    margin-top: 0.2rem;
  }
</style>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
