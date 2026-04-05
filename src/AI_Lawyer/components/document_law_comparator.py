"""
document_law_comparator.py - Clause-by-clause document vs law comparison
Splits uploaded document into clauses, checks each against all legal indices,
returns RED/YELLOW/GREEN risk report with exact citations.
"""
from __future__ import annotations
import re, time
from dataclasses import dataclass
from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from AI_Lawyer.utils.logging_setup import logger

@dataclass
class ClauseAnalysis:
    clause_number: int
    clause_text: str
    risk_level: str   # HIGH | MEDIUM | LOW | COMPLIANT
    relevant_laws: List[str]
    explanation: str
    source_chunks: List[str]

@dataclass
class DocumentComparisonResult:
    document_name: str
    total_clauses: int
    high_risk: int
    medium_risk: int
    low_risk: int
    compliant: int
    clause_analyses: List[ClauseAnalysis]
    overall_assessment: str
    recommended_actions: List[str]
    processing_time_sec: float

_SPLIT_PROMPT = """\
Split this legal document into individual clauses or key provisions.
Return ONLY numbered clauses, one per line: 1. <clause text>
Keep each to one complete thought. Maximum 12 clauses.

Document:
{document_text}
"""

_CLAUSE_PROMPT = """\
Analyze this clause against the legal provisions provided.

CLAUSE: {clause}

RELEVANT LEGAL PROVISIONS:
{legal_context}

Reply in this EXACT format:
RISK_LEVEL: <HIGH|MEDIUM|LOW|COMPLIANT>
RELEVANT_LAWS: <comma-separated sections/articles>
EXPLANATION: <2-3 sentences>
"""

_OVERALL_PROMPT = """\
Document analysis: {total} clauses — {high} high-risk, {medium} medium, {low} low, {compliant} compliant.
Key issues: {issues}

Provide:
1. Two-sentence overall legal assessment
2. Three numbered recommended actions
"""

class DocumentLawComparator:
    def __init__(self, query_router, query_component):
        self.router = query_router
        self.qc = query_component
        self.llm = query_component.llm

    def _split_clauses(self, text: str) -> List[str]:
        try:
            prompt = ChatPromptTemplate.from_template(_SPLIT_PROMPT)
            resp = (prompt | self.llm).invoke({"document_text": text[:3000]})
            lines = [l.strip() for l in resp.content.splitlines() if l.strip()]
            clauses = []
            for line in lines:
                cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
                if len(cleaned) > 20:
                    clauses.append(cleaned)
            return clauses[:12]
        except Exception:
            parts = re.split(r"\n{2,}|\d+\.\s+", text)
            return [p.strip() for p in parts if len(p.strip()) > 30][:12]

    def _analyze_clause(self, clause: str, num: int) -> ClauseAnalysis:
        try:
            all_docs: List[Document] = []
            for domain in ["bns_criminal_law", "constitution", "bnss_procedure",
                           "sakshya_evidence", "consumer_law", "contract_law"]:
                try:
                    old = self.qc.faiss_db
                    self.qc.faiss_db = self.router.load_domain_index(domain)
                    docs = self.qc.retrieve_docs(clause, top_k=2, domain=domain)
                    self.qc.faiss_db = old
                    all_docs.extend(docs)
                except Exception:
                    pass

            if not all_docs:
                return ClauseAnalysis(num, clause, "LOW", [],
                    "No specific legal provisions found.", [])

            context = self.qc.get_context(all_docs[:4], max_tokens=600)
            prompt = ChatPromptTemplate.from_template(_CLAUSE_PROMPT)
            resp = (prompt | self.llm).invoke({"clause": clause, "legal_context": context})
            text = resp.content
            risk = "LOW"
            rm = re.search(r"RISK_LEVEL:\s*(HIGH|MEDIUM|LOW|COMPLIANT)", text, re.IGNORECASE)
            lm = re.search(r"RELEVANT_LAWS:\s*(.+)", text)
            em = re.search(r"EXPLANATION:\s*(.+?)(?=\n[A-Z_]+:|$)", text, re.DOTALL)
            if rm: risk = rm.group(1).upper()
            laws = [l.strip() for l in lm.group(1).split(",")] if lm else []
            explanation = em.group(1).strip() if em else text[:200]
            return ClauseAnalysis(num, clause, risk, laws, explanation,
                                  [d.page_content[:250] for d in all_docs[:2]])
        except Exception as exc:
            logger.error("Clause %d error: %s", num, exc)
            return ClauseAnalysis(num, clause, "LOW", [],
                "Analysis failed — manual review recommended.", [])

    def compare(self, document_text: str,
                document_name: str = "document") -> DocumentComparisonResult:
        t0 = time.perf_counter()
        clauses = self._split_clauses(document_text)
        logger.info("Comparing %d clauses for '%s'", len(clauses), document_name)
        analyses = [self._analyze_clause(c, i+1) for i, c in enumerate(clauses)]
        counts = {"HIGH":0,"MEDIUM":0,"LOW":0,"COMPLIANT":0}
        for a in analyses:
            counts[a.risk_level] = counts.get(a.risk_level,0) + 1
        issues = "; ".join(
            f"Clause {a.clause_number}: {a.explanation[:60]}"
            for a in analyses if a.risk_level == "HIGH"
        ) or "None"
        try:
            prompt = ChatPromptTemplate.from_template(_OVERALL_PROMPT)
            resp = (prompt | self.llm).invoke({
                "total": len(analyses), "high": counts["HIGH"],
                "medium": counts["MEDIUM"], "low": counts["LOW"],
                "compliant": counts["COMPLIANT"], "issues": issues,
            })
            overall = " ".join(
                l for l in resp.content.splitlines()
                if l.strip() and not re.match(r"^\d+\.", l)
            )[:400]
            actions = re.findall(r"\d+\.\s+(.+)", resp.content)[:3]
        except Exception:
            overall = f"Document has {counts['HIGH']} high-risk clauses requiring review."
            actions = ["Consult a licensed advocate.", "Review flagged clauses carefully."]
        return DocumentComparisonResult(
            document_name=document_name, total_clauses=len(analyses),
            high_risk=counts["HIGH"], medium_risk=counts["MEDIUM"],
            low_risk=counts["LOW"], compliant=counts["COMPLIANT"],
            clause_analyses=analyses, overall_assessment=overall,
            recommended_actions=actions,
            processing_time_sec=round(time.perf_counter()-t0, 2),
        )
