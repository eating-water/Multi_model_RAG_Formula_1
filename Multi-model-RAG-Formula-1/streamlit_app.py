"""
streamlit_app.py  —  MM-RAG Streamlit interface (fixed)

Shows:
  • Which collection was searched (regulation / telemetry / stewards / drawing)
  • Routing confidence and reasoning
  • Per-chunk bi-encoder AND cross-encoder scores
  • Source file + page for every cited chunk
"""

import streamlit as st
import json
from pathlib import Path

from retrieval import HybridRetriever, format_context
from f1_rag_pipeline import call_llm

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="F1 MM-RAG",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ F1 Multimodal RAG")
st.caption(
    "Queries F1 technical regulations, race telemetry, stewards decisions, "
    "and technical drawings.  Each query is routed to the right data source automatically."
)

# ── Session state ─────────────────────────────────────────────────────────────

if "retriever" not in st.session_state:
    with st.spinner("Loading retrieval engine …"):
        st.session_state.retriever = HybridRetriever()

if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")
    n_results = st.slider("Chunks to retrieve", 3, 10, 5)
    show_chunks = st.toggle("Show retrieved chunks", value=True)
    show_routing = st.toggle("Show routing details", value=True)

    st.divider()
    st.subheader("Quick questions")
    quick = [
        "Show me the Monaco circuit map",
        "Show me the Bahrain circuit layout",
        "What are the cockpit cross section dimensions?",
        "Why was car 63 disqualified at Belgium 2024?",
        "What is DRS and when can a driver activate it?",
        "What was Verstappen's top speed at Bahrain?",
        "What are the wheel rim specifications?",
        "Show me the Spa circuit track layout",
    ]
    for q in quick:
        if st.button(q, use_container_width=True):
            st.session_state.pending_query = q

    st.divider()
    if st.button("Clear history", use_container_width=True):
        st.session_state.history = []

# ── Source type colour map ────────────────────────────────────────────────────

SOURCE_COLOURS = {
    "regulation":  "🔵",
    "telemetry":   "🟢",
    "stewards":    "🟠",
    "drawing":     "🟣",
    "circuit_map": "🗺️",
}

INTENT_LABELS = {
    "REGULATION":  ("🔵", "Regulations"),
    "TELEMETRY":   ("🟢", "Telemetry / Race data"),
    "STEWARDS":    ("🟠", "Stewards decisions"),
    "DRAWING":     ("🟣", "Technical drawings"),
    "CIRCUIT_MAP": ("🗺️", "Circuit Map"),
    "HYBRID":      ("⚪", "All sources"),
}

# ── Main interaction ──────────────────────────────────────────────────────────

query = st.chat_input("Ask anything about F1 regulations, lap times, penalties …")

# Handle quick-question buttons
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")

if query:
    retriever: HybridRetriever = st.session_state.retriever

    with st.status("Thinking …", expanded=True) as status:
        st.write("🗺️ Routing query …")
        retrieval = retriever.retrieve(query, n_final=n_results)

        icon, label = INTENT_LABELS.get(retrieval.routing.intent.name, ("⚪", "Unknown"))
        st.write(f"📍 Routed to: **{label}** {icon} "
                 f"(confidence {retrieval.routing.confidence:.0%})")

        if retrieval.chunks:
            st.write(f"✅ Retrieved {len(retrieval.chunks)} chunks, "
                     f"top similarity={retrieval.top_score:.3f}")
        else:
            st.write("⚠️ No chunks found — check that ingest.py has been run")

        st.write("💬 Generating answer …")
        context = format_context(retrieval)
        answer  = call_llm(query, context)
        status.update(label="Done", state="complete")

    st.session_state.history.append({
        "query":     query,
        "answer":    answer,
        "retrieval": retrieval,
    })

# ── Render history ────────────────────────────────────────────────────────────

for item in reversed(st.session_state.history):
    q   = item["query"]
    ans = item["answer"]
    ret = item["retrieval"]

    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        st.markdown(ans)

        # ── Inline images: show any retrieved page images right after the answer ──
        # Show image if:
        #   - circuit_map source (always has an image, no vision summary needed)
        #   - drawing source (always visual)
        #   - regulation/other source that has a VISION SUMMARY in its text
        seen_imgs = set()
        inline_imgs = []
        for chunk in ret.chunks:
            img_path = chunk.metadata.get("page_image_path", "")
            if not img_path or img_path in seen_imgs:
                continue
            src = chunk.source_type
            has_image = (
                src in ("circuit_map", "drawing")
                or "[VISION SUMMARY]" in chunk.text
            )
            if has_image and Path(img_path).exists():
                seen_imgs.add(img_path)
                inline_imgs.append((img_path, chunk))

        if inline_imgs:
            st.markdown("**📸 Referenced visual sources:**")
            cols = st.columns(min(len(inline_imgs), 3))
            for col, (img_path, chunk) in zip(cols, inline_imgs):
                caption = chunk.metadata.get("full_name") or f"{chunk.filename} · p.{chunk.page}"
                col.image(img_path, caption=caption, use_container_width=True)

        if show_routing:
            icon, label = INTENT_LABELS.get(ret.routing.intent.name, ("⚪", "?"))
            cols = st.columns(4)
            cols[0].metric("Intent", f"{icon} {label}")
            cols[1].metric("Confidence", f"{ret.routing.confidence:.0%}")
            cols[2].metric("Top similarity", f"{ret.top_score:.3f}")
            cols[3].metric("Chunks used", len(ret.chunks))
            with st.expander("Routing reasoning"):
                st.caption(ret.routing.reasoning)
                st.caption(f"Collections searched: {ret.collections_searched}")

        if show_chunks and ret.chunks:
            with st.expander(f"📄 Retrieved chunks ({len(ret.chunks)})"):
                for i, chunk in enumerate(ret.chunks, 1):
                    src_icon = SOURCE_COLOURS.get(chunk.source_type, "⚪")
                    page_str = f" · page {chunk.page}" if chunk.page else ""
                    st.markdown(
                        f"**Source {i}** {src_icon} `{chunk.filename}`{page_str}  \n"
                        f"bi-score: `{chunk.bi_score:.3f}` · cross-score: `{chunk.cross_score:.3f}`"
                    )
                    # ── Show the actual page image if one was saved during ingest ──
                    img_path = chunk.metadata.get("page_image_path", "")
                    if img_path and Path(img_path).exists():
                        st.image(
                            img_path,
                            caption=f"{chunk.filename} — page {chunk.page}",
                            use_container_width=True,
                        )
                    st.text(chunk.text[:500] + ("…" if len(chunk.text) > 500 else ""))
                    if i < len(ret.chunks):
                        st.divider()

    st.divider()
