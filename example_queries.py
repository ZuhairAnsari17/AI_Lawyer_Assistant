"""
example_queries.py — Best-performing queries for AI Lawyer
===========================================================
Run this file directly to test all three query modes:
    python example_queries.py

Or import the EXAMPLES dict to use in your own code.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))


# ===========================================================================
# Best queries per mode — chosen to exercise retrieval across all domains
# ===========================================================================

EXAMPLES = {

    # ── Normal queries (auto-routed, single domain) ──────────────────────────
    "normal": [
        # Constitution — article-based, the original problem query
        {
            "query": "What is Article 21 of the Indian Constitution and what does it protect?",
            "expected_domain": "constitution",
            "why": "Tests article isolation fix. Expects full text of Art 21 "
                   "(right to life and personal liberty) as a dedicated chunk.",
        },
        # Criminal law — section-based
        {
            "query": "What is the punishment for murder under Section 103 of the Bharatiya Nyaya Sanhita?",
            "expected_domain": "bns_criminal_law",
            "why": "Tests section isolation. Sec 103 BNS = punishment for murder (death/life imprisonment).",
        },
        # Evidence — section-based
        {
            "query": "What is the burden of proof and on whom does it lie in a criminal trial under Bharatiya Sakshya Adhiniyam?",
            "expected_domain": "sakshya_evidence",
            "why": "Multi-concept query covering burden of proof rules.",
        },
        # Procedure — FIR filing
        {
            "query": "What is the procedure to file an FIR under the Bharatiya Nagarik Suraksha Sanhita?",
            "expected_domain": "bnss_procedure",
            "why": "Tests BNSS section routing for procedural queries.",
        },
        # Case law
        {
            "query": "What did the Supreme Court hold in Maneka Gandhi v Union of India regarding Article 21?",
            "expected_domain": "case_law_sc_recent",
            "why": "Tests case-based chunking. Should return the Maneka Gandhi judgment chunk directly.",
        },
    ],

    # ── Hybrid queries (auto-routed + user document context) ─────────────────
    # For these, upload a relevant document alongside the query.
    # The answer will combine the uploaded doc + the legal database.
    "hybrid": [
        {
            "query": "Based on my FIR copy, what are my legal rights and what should the police do next under BNSS?",
            "upload_hint": "Upload your FIR copy (PDF/DOCX). The system will combine your document with BNSS procedure rules.",
            "expected_domain": "bnss_procedure",
            "why": "Classic hybrid: personal document + procedural law. Tests user-upload + DB fusion.",
        },
        {
            "query": "My employment contract has a non-compete clause. Is it enforceable under Indian law?",
            "upload_hint": "Upload your employment contract. The system will analyse the clause against Indian contract law.",
            "expected_domain": "bns_criminal_law",
            "why": "Tests hybrid with contract documents. Combines uploaded contract text with legal knowledge.",
        },
        {
            "query": "What fundamental rights have been violated based on the notice I received from the authorities?",
            "upload_hint": "Upload the authority notice (PDF/DOCX). System cross-references with Constitution Part III.",
            "expected_domain": "constitution",
            "why": "Tests constitutional rights analysis against a user-provided document.",
        },
    ],

    # ── Template creation queries ─────────────────────────────────────────────
    # These route to legal_templates_db and generate complete draft documents.
    "template": [
        {
            "query": "Draft a complete bail application for a person arrested under Section 103 BNS (murder) "
                     "for the Sessions Court. Include all required legal arguments, citations to BNSS provisions, "
                     "and placeholders for case-specific details.",
            "expected_domain": "legal_templates_db",
            "why": "Tests template generation with legal citations. Produces a full bail application draft.",
        },
        {
            "query": "Create a vakalatnama (power of attorney to advocate) in the format accepted by the "
                     "High Court of India. Include all required clauses, signature blocks, and stamp duty notes.",
            "expected_domain": "legal_templates_db",
            "why": "Tests vakalatnama template generation from the templates domain.",
        },
        {
            "query": "Draft an RTI (Right to Information) application under the RTI Act to the Public Information "
                     "Officer of a Central Government Ministry, seeking information about a pending case. "
                     "Include all mandatory fields and fee payment details.",
            "expected_domain": "legal_templates_db",
            "why": "Tests RTI application template — common, well-structured use case.",
        },
    ],
}


# ===========================================================================
# Runner — tests all queries against the live system
# ===========================================================================

def run_all_examples():
    from AI_Lawyer.config.configuration import ConfigurationManager
    from AI_Lawyer.components.query_component import QueryComponent
    from AI_Lawyer.components.query_router import QueryRouter
    from AI_Lawyer.pipeline.stage03_embedding_creation import LocalSentenceTransformerEmbeddings

    print("\n" + "="*70)
    print("  AI LAWYER — EXAMPLE QUERY RUNNER")
    print("="*70)

    config_manager = ConfigurationManager()
    emb_cfg = config_manager.get_embeddings_config()
    embedding = LocalSentenceTransformerEmbeddings(emb_cfg.model)
    router = QueryRouter(config_manager=config_manager, embedding_model=embedding)
    llm_config = config_manager.get_llm_config()

    for mode, queries in EXAMPLES.items():
        if mode == "hybrid":
            print(f"\n[HYBRID queries require file upload — skipping in CLI runner]")
            for q in queries:
                print(f"  • {q['query'][:80]}")
                print(f"    Upload hint: {q['upload_hint']}")
            continue

        print(f"\n{'─'*70}")
        print(f"  MODE: {mode.upper()}")
        print(f"{'─'*70}")

        for i, ex in enumerate(queries, 1):
            query = ex["query"]
            print(f"\n[{i}] {query[:80]}{'...' if len(query) > 80 else ''}")
            print(f"     Expected domain: {ex['expected_domain']}")

            try:
                import time
                t0 = time.perf_counter()

                domain, faiss_index, domain_cfg = router.route_query(query)
                qc = QueryComponent(
                    llm_config=llm_config,
                    faiss_db=faiss_index,
                    config_manager=config_manager,
                )
                answer = qc.answer_query(query, domain=domain)
                elapsed = round(time.perf_counter() - t0, 2)

                routed_ok = "✅" if domain == ex["expected_domain"] else "⚠️ "
                print(f"     {routed_ok} Routed to: {domain} | Time: {elapsed}s")
                print(f"     Answer preview: {answer[:200].replace(chr(10), ' ')}...")

            except Exception as e:
                print(f"     ❌ Error: {e}")


if __name__ == "__main__":
    run_all_examples()
