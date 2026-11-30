import csv
import io
import json
import os
from pathlib import Path

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("RESEARCHPILOT_API_URL", "http://127.0.0.1:8000")
ABLATION_RESULTS_PATH = Path("eval/results/ablation_results.json")

st.set_page_config(
    page_title="ResearchPilot",
    page_icon="🔬",
    layout="wide",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "comparison_data" not in st.session_state:
    st.session_state.comparison_data = None
if "latency_history" not in st.session_state:
    st.session_state.latency_history = []


def _fetch_health(api_url: str) -> dict | None:
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def _rows_to_csv_bytes(columns: list[str], rows: list[dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ==========================================
# SIDEBAR: LIBRARY & INDEX CONTROLS
# ==========================================
with st.sidebar:
    st.title("🔬 ResearchPilot")
    st.caption("Evidence-grounded multi-paper scientific RAG")

    api_url = st.text_input("Backend API URL", value=DEFAULT_API_URL).rstrip("/")
    health = _fetch_health(api_url)

    if health:
        st.success(f"Backend online • {len(health['loaded_papers'])} paper(s)")
        st.metric("Indexed Chunks", health["total_chunks"])
        if health["loaded_papers"]:
            st.markdown("**Loaded Papers:**")
            for name in health["loaded_papers"]:
                st.markdown(f"- `{name}`")
    else:
        st.error("Backend offline. Start FastAPI first:")
        st.code("uvicorn researchpilot.api.main:app --reload", language="bash")

    st.divider()
    st.subheader("1. Ingest Research PDFs")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Ingest Papers", type="primary", use_container_width=True, disabled=not uploaded_files
    ):
        files_payload = [
            ("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files
        ]
        with st.spinner("Parsing tables, chunking, and building FAISS + BM25 index..."):
            try:
                resp = requests.post(f"{api_url}/papers/ingest", files=files_payload, timeout=300)
                if resp.ok:
                    data = resp.json()
                    st.success(f"{data['message']} ({data['total_chunks']} chunks)")
                    st.rerun()
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")

    st.divider()
    st.subheader("2. Index Persistence")
    index_dir = st.text_input("Index directory", value="index_store/default")
    col_save, col_load = st.columns(2)

    with col_save:
        if st.button("Save Index", use_container_width=True):
            try:
                resp = requests.post(
                    f"{api_url}/index/save", json={"directory": index_dir}, timeout=60
                )
                if resp.ok:
                    st.success("Saved!")
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.RequestException as exc:
                st.error(f"Error: {exc}")

    with col_load:
        if st.button("Load Index", use_container_width=True):
            try:
                resp = requests.post(
                    f"{api_url}/index/load", json={"directory": index_dir}, timeout=60
                )
                if resp.ok:
                    st.success("Loaded!")
                    st.rerun()
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.RequestException as exc:
                st.error(f"Error: {exc}")


# ==========================================
# MAIN TABS
# ==========================================
tab_qa, tab_compare, tab_obs = st.tabs(
    ["💬 Grounded Q&A", "📊 Multi-Paper Comparison", "📈 Observability & Benchmarks"]
)

# --- TAB 1: GROUNDED Q&A ---
with tab_qa:
    st.subheader("Evidence-Backed Scientific Q&A")

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])

        with st.chat_message("assistant"):
            st.markdown(entry["answer"])

            ver = entry["verification"]
            lat = entry["latency_ms"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Grounded", "Yes" if ver["is_grounded"] else "Review")
            c2.metric("Grounding Score", f"{ver['grounding_score']:.2f}")
            c3.metric("Citation Precision", f"{ver['citation_precision']:.0%}")
            c4.metric("Total Latency", f"{lat['total_ms']:.0f} ms")

            if ver["warnings"]:
                for warn in ver["warnings"]:
                    st.warning(warn)

            with st.expander(f"Evidence Inspector ({len(entry['sources'])} retrieved chunks)"):
                for idx, src in enumerate(entry["sources"], start=1):
                    sim = f"{src['similarity']:.4f}" if src["similarity"] is not None else "N/A"
                    st.markdown(
                        f"**[{idx}] `{src['source']}` — Page {src['page']} (Chunk {src['chunk_id']})**  \n"
                        f"`FAISS: {sim}` | `BM25: {src['bm25_score']:.4f}` | "
                        f"`RRF: {src['hybrid_score']:.4f}` | `BGE: {src['reranker_score']:.4f}`"
                    )
                    st.info(src["text"])

    question = st.chat_input("Ask a scientific question about your ingested papers...")
    if question:
        with st.spinner("Running hybrid retrieval, BGE reranking, and grounding verification..."):
            try:
                resp = requests.post(
                    f"{api_url}/query", json={"question": question}, timeout=300
                )
                if resp.ok:
                    payload = resp.json()
                    st.session_state.chat_history.append(payload)
                    st.session_state.latency_history.append(
                        {"question": question[:40], **payload["latency_ms"]}
                    )
                    st.rerun()
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.RequestException as exc:
                st.error(f"Query failed: {exc}")

# --- TAB 2: MULTI-PAPER COMPARISON ---
with tab_compare:
    st.subheader("Structured Scientific Comparison Matrix")
    st.caption(
        "Extracts Catalyst, Temperature, GHSV, Conversion %, H2/CO Ratio, and Stability via Pydantic schemas."
    )

    max_chunks = st.slider(
        "Max high-signal chunks per paper (4 is recommended for local Ollama)",
        min_value=2,
        max_value=10,
        value=4,
    )

    if st.button("Generate Comparison Matrix", type="primary"):
        with st.spinner("Extracting structured experimental parameters across papers..."):
            try:
                resp = requests.post(
                    f"{api_url}/compare",
                    json={"max_chunks_per_paper": max_chunks},
                    timeout=900,
                )
                if resp.ok:
                    st.session_state.comparison_data = resp.json()
                else:
                    st.error(resp.json().get("detail", resp.text))
            except requests.RequestException as exc:
                st.error(f"Comparison failed: {exc}")

    comp = st.session_state.comparison_data
    if comp:
        m1, m2 = st.columns(2)
        m1.metric("Papers Compared", comp["total_papers"])
        m2.metric("Experiments Extracted", comp["total_experiments"])

        st.dataframe(comp["rows"], use_container_width=True)

        csv_bytes = _rows_to_csv_bytes(comp["columns"], comp["rows"])
        st.download_button(
            label="Download Comparison CSV",
            data=csv_bytes,
            file_name="researchpilot_comparison.csv",
            mime="text/csv",
        )

        with st.expander("Raw Markdown Table"):
            st.code(comp["markdown_table"], language="markdown")

# --- TAB 3: OBSERVABILITY & BENCHMARKS ---
with tab_obs:
    st.subheader("Live Query Latency Breakdown")
    if st.session_state.latency_history:
        st.dataframe(st.session_state.latency_history, use_container_width=True)
    else:
        st.info("Run a query in the Grounded Q&A tab to see live per-stage latency telemetry.")

    st.divider()
    st.subheader("Retrieval Ablation Benchmark")
    if ABLATION_RESULTS_PATH.exists():
        ablation_rows = json.loads(ABLATION_RESULTS_PATH.read_text(encoding="utf-8"))
        st.dataframe(ablation_rows, use_container_width=True)
    else:
        st.info(
            "No saved ablation report found yet. Generate one with:\n\n"
            "`python -m researchpilot.evaluation.runner --dataset eval/golden_dataset.example.json --pdfs data/Paper/DRM.pdf`"
        )