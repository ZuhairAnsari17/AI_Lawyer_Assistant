"""
legal_chain_analyzer.py - Multi-domain legal chain analysis
Searches all indexed domains simultaneously and synthesizes a
full legal chain: Constitution -> Statute -> Procedure -> Evidence -> Precedent
"""
from __future__ import annotations
import time, re
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from AI_Lawyer.utils.logging_setup import logger

@dataclass
class DomainResult:
    domain: str
    docs: List[Document]
    context: str
    relevant: bool
    relevance_score: float = 0.0

@dataclass
class LegalChainResult:
    query: str
    chain_answer: str
    domain_results: List[DomainResult]
    citation_map: Dict[str, List[str]]
    legal_chain: List[str]
    domains_searched: int
    domains_relevant: int
    processing_time_sec: float
    confidence: float

_CHAIN_ORDER = [
    "constitution", "bns_criminal_law", "bnss_procedure",
    "sakshya_evidence", "case_law_sc_recent", "procedure_guides_db",
    "legal_templates_db", "consumer_law", "negotiable_instruments",
    "domestic_violence", "rti", "contract_law", "property_law",
]

_CHAIN_PROMPT = """\
You are an expert Indian legal research assistant with access to multiple legal databases.

USER QUESTION: {question}

LEGAL RESEARCH RESULTS BY DOMAIN:
{domain_contexts}

Build a complete legal answer tracing the FULL LEGAL CHAIN:
- Constitutional foundation (if any Article applies)
- Relevant statute/criminal law provision with exact section
- Procedural requirements
- Evidence rules
- Landmark case precedents

Cite only from the provided context. Structure with headings per domain.
End with a plain-language summary.
"""

_RELEVANCE_PROMPT = """\
Does this legal text contain relevant information to answer this question?
Question: {question}
Text: {text}
Reply ONLY with: RELEVANT or NOT_RELEVANT
"""

class LegalChainAnalyzer:
    def __init__(self, query_router, query_component):
        self.router = query_router
        self.qc = query_component
        self.llm = query_component.llm
        self._chain_prompt = ChatPromptTemplate.from_template(_CHAIN_PROMPT)
        self._rel_prompt = ChatPromptTemplate.from_template(_RELEVANCE_PROMPT)

    def _is_relevant(self, question: str, docs: List[Document]):
        if not docs: return False, 0.0
        try:
            resp = (self._rel_prompt | self.llm).invoke(
                {"question": question, "text": docs[0].page_content[:400]}
            )
            relevant = "RELEVANT" in resp.content.upper()
            return relevant, 0.7 if relevant else 0.1
        except Exception:
            return bool(docs), 0.5

    def analyze(self, question: str, top_k_per_domain: int = 2,
                domains: List[str] = None) -> LegalChainResult:
        t0 = time.perf_counter()
        available = self.router.get_all_available_domains()
        search_domains = [d for d in _CHAIN_ORDER if d in available]
        if domains:
            search_domains = [d for d in search_domains if d in domains]

        domain_results: List[DomainResult] = []
        for domain in search_domains:
            try:
                old_db = self.qc.faiss_db
                self.qc.faiss_db = self.router.load_domain_index(domain)
                docs = self.qc.retrieve_docs(question, top_k=top_k_per_domain, domain=domain)
                self.qc.faiss_db = old_db
                relevant, score = self._is_relevant(question, docs)
                context = self.qc.get_context(docs, max_tokens=300) if docs else ""
                domain_results.append(DomainResult(domain, docs, context, relevant, score))
                logger.info("Domain '%s': %d docs relevant=%s", domain, len(docs), relevant)
            except Exception as exc:
                logger.warning("Domain '%s' failed: %s", domain, exc)

        relevant_domains = [r for r in domain_results if r.relevant and r.context]
        if not relevant_domains:
            return LegalChainResult(
                query=question, chain_answer="No relevant legal information found across any domain.",
                domain_results=domain_results, citation_map={}, legal_chain=[],
                domains_searched=len(search_domains), domains_relevant=0,
                processing_time_sec=round(time.perf_counter()-t0, 2), confidence=0.0,
            )

        domain_contexts = "\n\n".join(
            f"=== {r.domain.upper().replace('_',' ')} ===\n{r.context}"
            for r in relevant_domains
        )
        response = (self._chain_prompt | self.llm).invoke(
            {"question": question, "domain_contexts": domain_contexts}
        )
        citation_map = {}
        for r in relevant_domains:
            cites = re.findall(r'\b(?:Article|Section|Rule|Schedule)\s+\d+[A-Za-z]?', r.context)
            if cites:
                citation_map[r.domain] = list(dict.fromkeys(cites))[:5]

        legal_chain = [c for cites in citation_map.values() for c in cites][:10]
        avg_conf = sum(r.relevance_score for r in relevant_domains) / len(relevant_domains)

        return LegalChainResult(
            query=question, chain_answer=response.content,
            domain_results=domain_results, citation_map=citation_map,
            legal_chain=legal_chain, domains_searched=len(search_domains),
            domains_relevant=len(relevant_domains),
            processing_time_sec=round(time.perf_counter()-t0, 2),
            confidence=round(avg_conf, 3),
        )
