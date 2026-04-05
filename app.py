"""
Streamlit frontend for the legal assistant.
4 tabs: Standard Query | Legal Chain | Document vs Law | IPC->BNS
Provides a chat-style interface with multi-turn history.
"""
import streamlit as st
import time, tempfile, os
from pathlib import Path
import sys
_here = Path(__file__).resolve().parent
if str(_here / "src") not in sys.path:
    sys.path.insert(0, str(_here / "src"))

from AI_Lawyer.config.configuration import ConfigurationManager
from AI_Lawyer.components.query_component import QueryComponent
from AI_Lawyer.components.query_router import QueryRouter
from AI_Lawyer.components.file_extractor import FileExtractor
from AI_Lawyer.components.user_upload_processor import UserUploadProcessor
from AI_Lawyer.components.legal_chain_analyzer import LegalChainAnalyzer
from AI_Lawyer.components.document_law_comparator import DocumentLawComparator
from AI_Lawyer.components.law_transition_analyzer import LawTransitionAnalyzer
from AI_Lawyer.utils.logging_setup import logger

st.set_page_config(
    page_title="AI Lawyer – Intelligent Legal Assistant",
    page_icon="⚖️", layout="wide",
)

st.markdown("""
<style>
.answer-box {
    background-color: #1e3a5f;
    color: #e8f0fe !important;
    padding: 1.4rem 1.8rem;
    border-radius: 0.5rem;
    border-left: 4px solid #4a9eff;
    line-height: 1.8;
    font-size: 0.97rem;
}
.source-card {
    background: #1a2332;
    border: 1px solid #2d4a6e;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.85rem;
    color: #b0c4de !important;
}
.source-card strong { color: #7eb8f7 !important; }
.source-card em    { color: #8fa8c4 !important; }
.confidence-low {
    background: #2d1a0a; border: 1px solid #854f0b;
    border-radius: 6px; padding: 0.6rem 1rem;
    color: #faeeda; font-size: 0.88rem; margin-top: 8px;
}
.metric-row {
    background: #1a2332; border-radius: 6px;
    padding: 0.5rem 1rem; margin-bottom: 8px;
    font-size: 0.85rem; color: #b0c4de;
}
</style>
""", unsafe_allow_html=True)

st.title("⚖️ AI Lawyer")
st.markdown("### Intelligent Multi-Domain Legal Research Assistant")

# ── Cached loaders ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading configuration…")
def load_config():
    return ConfigurationManager()

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedding(_cfg):
    from AI_Lawyer.pipeline.stage03_embedding_creation import LocalSentenceTransformerEmbeddings
    return LocalSentenceTransformerEmbeddings(_cfg.get_embeddings_config().model)

@st.cache_resource(show_spinner="Loading query router…")
def load_router(_cfg, _emb):
    return QueryRouter(config_manager=_cfg, embedding_model=_emb)

@st.cache_resource(show_spinner="Loading advanced analyzers…")
def load_analyzers(_cfg, _router, _emb):
    qc = QueryComponent(llm_config=_cfg.get_llm_config(), faiss_db=None, config_manager=_cfg)
    return (
        LegalChainAnalyzer(_router, qc),
        DocumentLawComparator(_router, qc),
        LawTransitionAnalyzer(_router, qc),
    )

config_manager  = load_config()
embedding_model = load_embedding(config_manager)
query_router    = load_router(config_manager, embedding_model)
llm_config      = config_manager.get_llm_config()
chain_analyzer, doc_comparator, transition_analyzer = load_analyzers(
    config_manager, query_router, embedding_model
)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    # Each message: {role, content, domain, elapsed, sources, confidence}
    st.session_state.messages = []

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    top_k   = st.slider("Results to retrieve (top-k)", 3, 15, 5)
    use_mmr = st.checkbox("Use MMR retrieval (reduces duplicates)", value=True)

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header("📁 Upload Documents")
    st.caption("Upload PDFs, Word docs or text files for hybrid queries.")
    uploaded_files = st.file_uploader(
        "Choose files", type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) ready")
        for f in uploaded_files:
            st.caption(f"• {f.name} ({f.size // 1024} KB)")
    else:
        st.info("No files uploaded — queries use legal database only.")

    st.divider()
    st.markdown("**Legal Domains**")
    st.caption("""
- 📜 Constitution of India
- ⚖️ BNS – Criminal Law
- 🔍 BNSS – Criminal Procedure
- 📋 Sakshya – Evidence
- 🏛️ Supreme Court Case Law
- 📖 Procedure Guides
- 📝 Legal Templates
- 🛒 Consumer Law
- 💳 Negotiable Instruments
- 🏠 Domestic Violence
- 📋 RTI
- 📄 Contract Law
- 🏘️ Property Law
    """)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Standard Query",
    "⛓️ Legal Chain",
    "📄 Document vs Law",
    "⚖️ IPC → BNS",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Chat interface with full conversation history
# ════════════════════════════════════════════════════════════════════
with tab1:

    # ── Render existing conversation ──────────────────────────────────
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        else:
            with st.chat_message("assistant", avatar="⚖️"):
                # Metadata row
                domain   = msg.get("domain", "")
                elapsed  = msg.get("elapsed", 0)
                conf     = msg.get("confidence", 0)
                mode     = msg.get("mode", "Standard")
                if domain:
                    st.caption(
                        f"⏱️ {elapsed:.1f}s  |  📚 {domain}  |  "
                        f"🎯 {conf:.0%}  |  🔍 {mode}"
                    )

                # Confidence warning
                if conf > 0 and conf < 0.65:
                    st.markdown(
                        "<div class='confidence-low'>⚠️ Low confidence routing — "
                        "consider rephrasing with specific section numbers.</div>",
                        unsafe_allow_html=True,
                    )

                # Answer
                st.markdown(
                    f"<div class='answer-box'>"
                    f"{msg['content'].replace(chr(10), '<br>')}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                # Sources
                sources = msg.get("sources", [])
                if sources:
                    with st.expander(f"📑 {len(sources)} source(s)", expanded=False):
                        for i, src in enumerate(sources, 1):
                            page = f" p.{src['page']}" if src.get("page") else ""
                            icon = "📤" if src.get("source_type") == "user_upload" else "📄"
                            st.markdown(
                                f"<div class='source-card'>"
                                f"<strong>{icon} Source {i} — "
                                f"{src.get('source_name','?')}{page}</strong><br>"
                                f"<em>{src.get('text','')[:300]}…</em>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

    # ── Chat input at the bottom ──────────────────────────────────────
    query = st.chat_input(
        "Ask your legal question… (e.g. What is Article 21?)"
    )

    if query and query.strip():
        # Show user message immediately
        with st.chat_message("user"):
            st.write(query)
        st.session_state.messages.append({"role": "user", "content": query})

        # Build conversation context from last 3 exchanges (6 messages)
        history_context = ""
        prior = st.session_state.messages[:-1]  # everything before this query
        if prior:
            recent = prior[-6:]
            history_context = "\n".join(
                f"{'User' if m['role'] == 'user' else 'Assistant'}: "
                f"{m['content'][:300]}"
                for m in recent
            )

        # Full query passed to LLM includes prior context
        full_query = (
            f"Previous conversation:\n{history_context}\n\nCurrent question: {query}"
            if history_context else query
        )

        with st.chat_message("assistant", avatar="⚖️"):
            with st.spinner("Retrieving legal context…"):
                try:
                    t0 = time.time()

                    domain, faiss_index, domain_config = query_router.route_query(query)
                    confidence = domain_config.get("classification_confidence", 0.0)

                    qc = QueryComponent(
                        llm_config=llm_config,
                        faiss_db=faiss_index,
                        config_manager=config_manager,
                    )

                    # Process uploaded files
                    user_documents = []
                    if uploaded_files:
                        fe_cfg = config_manager.get_file_extractor_config()
                        fe = FileExtractor(fe_cfg)
                        up = UserUploadProcessor(
                            config_manager.get_user_upload_processor_config()
                        )
                        files_text = {}
                        for uf in uploaded_files:
                            suffix = Path(uf.name).suffix.lower()
                            with tempfile.NamedTemporaryFile(
                                delete=False, suffix=suffix
                            ) as tmp:
                                tmp.write(uf.read())
                                tmp_path = tmp.name
                            try:
                                text = fe.extract_from_file(tmp_path)
                                if text and text.strip():
                                    files_text[uf.name] = text
                            except Exception as exc:
                                st.warning(f"⚠️ Error reading {uf.name}: {exc}")
                            finally:
                                try:
                                    os.remove(tmp_path)
                                except OSError:
                                    pass
                        if files_text:
                            user_documents = up.process_uploaded_files(files_text)

                    # Run query
                    if user_documents:
                        result = qc.query_with_user_files(
                            question=full_query,
                            user_documents=user_documents,
                            embedding_model=embedding_model,
                            top_k=top_k,
                        )
                        answer      = result.get("answer", "No answer generated.")
                        source_docs = result.get("sources", [])
                        perm_count  = result.get("permanent_db_results", 0)
                        up_count    = result.get("user_upload_results", 0)
                        mode        = "Hybrid"
                    else:
                        answer = qc.answer_query(full_query, domain=domain)
                        source_docs = [
                            {
                                "text": d.page_content[:400],
                                "source_name": d.metadata.get("source_file", "Unknown"),
                                "source_type": d.metadata.get("source_type", "legal_db"),
                                "page": d.metadata.get("page_number", ""),
                            }
                            for d in qc.retrieve_docs(
                                query, top_k=top_k, domain=domain, use_mmr=use_mmr
                            )
                        ]
                        perm_count = len(source_docs)
                        up_count   = 0
                        mode       = "Standard"

                    elapsed = time.time() - t0

                    # Show metadata
                    st.caption(
                        f"⏱️ {elapsed:.1f}s  |  📚 {domain}  |  "
                        f"🎯 {confidence:.0%}  |  🔍 {mode}"
                    )

                    # Confidence warning
                    if confidence < 0.65:
                        st.markdown(
                            "<div class='confidence-low'>⚠️ Low confidence routing — "
                            "consider rephrasing with specific section numbers.</div>",
                            unsafe_allow_html=True,
                        )

                    # Answer
                    st.markdown(
                        f"<div class='answer-box'>"
                        f"{answer.replace(chr(10), '<br>')}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # Sources
                    if source_docs:
                        label = f"📑 {perm_count} from legal DB"
                        if up_count:
                            label += f" · {up_count} from uploads"
                        with st.expander(label, expanded=False):
                            for i, src in enumerate(source_docs, 1):
                                page = f" p.{src['page']}" if src.get("page") else ""
                                icon = (
                                    "📤"
                                    if src.get("source_type") == "user_upload"
                                    else "📄"
                                )
                                st.markdown(
                                    f"<div class='source-card'>"
                                    f"<strong>{icon} Source {i} — "
                                    f"{src.get('source_name','?')}{page}</strong><br>"
                                    f"<em>{src.get('text','')[:300]}…</em>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )

                    # Save to history
                    st.session_state.messages.append({
                        "role":       "assistant",
                        "content":    answer,
                        "domain":     domain,
                        "elapsed":    elapsed,
                        "confidence": confidence,
                        "mode":       mode,
                        "sources":    source_docs,
                    })

                except Exception as exc:
                    st.error(f"❌ Error: {exc}")
                    logger.exception(exc)


# ════════════════════════════════════════════════════════════════════
# TAB 2 — Legal Chain Analyzer
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### ⛓️ Legal Chain Analysis")
    st.caption(
        "Searches ALL indexed legal domains simultaneously. "
        "A raw Groq API call cannot do this — it requires your indexed PDFs."
    )
    chain_query = st.text_area(
        "Describe your legal situation",
        placeholder="e.g. I was arrested without a warrant and kept in custody for 48 hours. What are my rights?",
        height=100, key="chain_q",
    )
    available_domains = query_router.get_all_available_domains()
    chain_domains = st.multiselect(
        "Domains to search (leave empty = all available)",
        available_domains, key="chain_domains",
    )
    if st.button("⛓️ Analyze Legal Chain", key="chain_btn"):
        if chain_query.strip():
            with st.spinner("Searching all domains… 20-40 seconds"):
                try:
                    result = chain_analyzer.analyze(
                        chain_query,
                        top_k_per_domain=2,
                        domains=chain_domains if chain_domains else None,
                    )
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Domains searched", result.domains_searched)
                    c2.metric("Domains relevant", result.domains_relevant)
                    c3.metric("Time", f"{result.processing_time_sec}s")
                    if result.legal_chain:
                        st.info("**Legal chain:** " + " → ".join(result.legal_chain[:7]))
                    st.markdown("### ⛓️ Full Legal Chain Answer")
                    st.markdown(
                        f"<div class='answer-box'>"
                        f"{result.chain_answer.replace(chr(10), '<br>')}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    with st.expander("📊 Domain-by-domain breakdown"):
                        for dr in result.domain_results:
                            icon = "✅" if dr.relevant else "⬜"
                            st.markdown(f"**{icon} {dr.domain}**")
                            if dr.relevant and result.citation_map.get(dr.domain):
                                st.caption(
                                    "Citations: "
                                    + ", ".join(result.citation_map[dr.domain])
                                )
                except Exception as exc:
                    st.error(f"Chain analysis failed: {exc}")
        else:
            st.warning("Enter a legal situation to analyze.")


# ════════════════════════════════════════════════════════════════════
# TAB 3 — Document vs Law
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### 📄 Document vs Law Comparator")
    st.caption(
        "Paste or upload any legal document. "
        "Each clause is checked against your indexed law database."
    )
    doc_text = st.text_area(
        "Paste document text (or upload in sidebar)",
        placeholder="Paste your FIR copy, contract, employment agreement, legal notice…",
        height=200, key="doc_text",
    )
    doc_name = st.text_input("Document name", value="uploaded_document")

    if uploaded_files and not doc_text.strip():
        st.info(f"📎 Will analyze {len(uploaded_files)} uploaded file(s)")

    if st.button("🔍 Analyze Document", key="doc_btn"):
        text_to_use = doc_text.strip()
        if not text_to_use and uploaded_files:
            fe  = FileExtractor(config_manager.get_file_extractor_config())
            uf  = uploaded_files[0]
            suffix = Path(uf.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            try:
                text_to_use = fe.extract_from_file(tmp_path)
                doc_name = uf.name
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if text_to_use:
            with st.spinner("Analyzing clauses against legal database…"):
                try:
                    result = doc_comparator.compare(text_to_use, doc_name)
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Total clauses", result.total_clauses)
                    c2.metric("🔴 High risk",  result.high_risk)
                    c3.metric("🟡 Medium",     result.medium_risk)
                    c4.metric("🟢 Low",        result.low_risk)
                    c5.metric("✅ Compliant",   result.compliant)
                    st.markdown(
                        f"<div class='answer-box'>{result.overall_assessment}</div>",
                        unsafe_allow_html=True,
                    )
                    if result.recommended_actions:
                        st.markdown("**Recommended actions:**")
                        for i, a in enumerate(result.recommended_actions, 1):
                            st.markdown(f"{i}. {a}")
                    with st.expander("📋 Clause-by-clause analysis"):
                        for ca in result.clause_analyses:
                            icons = {
                                "HIGH": "🔴", "MEDIUM": "🟡",
                                "LOW": "🟢", "COMPLIANT": "✅",
                            }
                            icon = icons.get(ca.risk_level, "⬜")
                            st.markdown(
                                f"**{icon} Clause {ca.clause_number}:** "
                                f"{ca.clause_text[:100]}…"
                            )
                            if ca.relevant_laws:
                                st.caption(f"Laws: {', '.join(ca.relevant_laws)}")
                            st.caption(ca.explanation)
                            st.divider()
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")
        else:
            st.warning("Paste document text or upload a file in the sidebar.")


# ════════════════════════════════════════════════════════════════════
# TAB 4 — IPC → BNS Transition
# ════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### ⚖️ IPC → BNS Transition Analyzer")
    st.caption(
        "Compares old IPC with new BNS using your actual indexed PDFs — "
        "not LLM training data."
    )
    col_a, col_b = st.columns(2)

    with col_a:
        ipc_input = st.text_input(
            "IPC Section number", placeholder="e.g. 304A, 376, 420"
        )
        if st.button("⚖️ Compare", key="ipc_btn") and ipc_input.strip():
            with st.spinner("Retrieving text from indexed PDFs…"):
                try:
                    result = transition_analyzer.analyze_transition(ipc_input.strip())
                    st.markdown(
                        f"**{result.old_law_ref}** → **{result.new_law_ref}**"
                    )
                    if not result.has_equivalent:
                        st.warning("No direct equivalent in BNS.")
                    else:
                        st.success(f"**Key difference:** {result.key_difference}")
                        st.markdown(
                            f"**Punishment change:** {result.punishment_change}"
                        )
                        if result.changes:
                            st.markdown("**Specific changes:**")
                            for ch in result.changes:
                                st.markdown(f"- {ch}")
                        if result.new_text:
                            with st.expander("📖 BNS text from indexed PDF"):
                                st.text(result.new_text[:600])
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    with col_b:
        bulk_input = st.text_area(
            "Bulk comparison (one section per line)",
            placeholder="302\n304A\n376\n420",
            height=120, key="bulk_ipc",
        )
        if st.button("⚖️ Compare All", key="bulk_btn"):
            sections = [s.strip() for s in bulk_input.splitlines() if s.strip()]
            if sections:
                with st.spinner(f"Analyzing {len(sections)} sections…"):
                    try:
                        results = transition_analyzer.bulk_transition_report(sections)
                        for r in results:
                            icon = "✅" if r.has_equivalent else "❌"
                            st.markdown(
                                f"**{icon} {r.old_law_ref} → {r.new_law_ref}**"
                            )
                            st.caption(r.key_difference)
                    except Exception as exc:
                        st.error(f"Bulk analysis failed: {exc}")
            else:
                st.warning("Enter at least one IPC section number.")