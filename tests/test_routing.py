"""
Routing tests — 28 queries across 13 domains.
These run in CI without needing FAISS indices or a real LLM.
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "../src"))

from AI_Lawyer.components.query_router import _FAST_PATHS, _DOMAIN_KEYWORDS


def _route(query: str) -> str:
    for domain, pattern, _ in _FAST_PATHS:
        if pattern.search(query):
            return domain
    q = query.lower()
    scores = {
        d: sum(2.0 if len(k.split()) > 1 else 1.0 for k in kws if k in q)
        for d, kws in _DOMAIN_KEYWORDS.items()
    }
    top = max(scores, key=scores.get)
    return top if scores[top] >= 1 else "UNMATCHED"


ROUTING_TESTS = [
    # Constitution
    ("what is article 21 of indian constitution",       "constitution"),
    ("article 19 freedom of speech fundamental right",  "constitution"),
    ("right to life and personal liberty",              "constitution"),
    ("habeas corpus writ article 32",                   "constitution"),
    # BNS criminal law
    ("punishment for murder section 103 bns",           "bns_criminal_law"),
    ("IPC 304A causing death by negligence",            "bns_criminal_law"),
    ("rape punishment bns section 64",                  "bns_criminal_law"),
    ("cheating fraud ipc 420 punishment",               "bns_criminal_law"),
    # BNSS procedure
    ("how to file an fir",                              "bnss_procedure"),
    ("anticipatory bail under bnss",                    "bnss_procedure"),
    ("charge sheet magistrate cognizance crpc",         "bnss_procedure"),
    # Sakshya evidence
    ("burden of proof criminal trial sakshya",          "sakshya_evidence"),
    ("dying declaration evidence admissibility",        "sakshya_evidence"),
    ("hearsay rule evidence cross examination",         "sakshya_evidence"),
    # Case law
    ("maneka gandhi supreme court landmark judgment",   "case_law_sc_recent"),
    ("kesavananda bharati basic structure doctrine",    "case_law_sc_recent"),
    # Procedure guides
    ("how to file criminal appeal sessions court",      "procedure_guides_db"),
    ("court fee form no criminal rules practice",       "procedure_guides_db"),
    # Templates
    ("draft bail application sessions court",           "legal_templates_db"),
    ("template vakalatnama high court format",          "legal_templates_db"),
    # New domains
    ("consumer complaint defective product ncdrc",      "consumer_law"),
    ("cheque bounce section 138 demand notice",         "negotiable_instruments"),
    ("domestic violence protection order pwdva",        "domestic_violence"),
    ("rti application public information officer",      "rti"),
    ("breach of contract indian contract act",          "contract_law"),
    ("sale deed transfer of property tpa",              "property_law"),
]


def test_routing_accuracy():
    failures = []
    for query, expected in ROUTING_TESTS:
        got = _route(query)
        if got != expected:
            failures.append(f"expected={expected} got={got} | '{query}'")
    assert not failures, "Routing failures:\n" + "\n".join(failures)


def test_all_fast_paths_compile():
    """Ensure all compiled regex patterns are valid."""
    for domain, pattern, confidence in _FAST_PATHS:
        assert pattern.pattern, f"Empty pattern for {domain}"
        assert 0.8 <= confidence <= 1.0, f"Bad confidence {confidence} for {domain}"


def test_no_unmatched_on_clear_queries():
    clear_queries = [
        "what is article 21",
        "section 103 bns murder",
        "how to file fir",
        "cheque bounce notice",
        "consumer complaint forum",
    ]
    for q in clear_queries:
        result = _route(q)
        assert result != "UNMATCHED", f"Got UNMATCHED for clear query: '{q}'"
