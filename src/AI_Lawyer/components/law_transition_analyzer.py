"""
law_transition_analyzer.py - IPC vs BNS transition analysis
Retrieves exact BNS text from indexed PDFs and explains what changed from IPC.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional
from langchain_core.prompts import ChatPromptTemplate
from AI_Lawyer.utils.logging_setup import logger

@dataclass
class TransitionAnalysis:
    old_law_ref: str
    new_law_ref: str
    old_text: str
    new_text: str
    changes: List[str]
    punishment_change: str
    key_difference: str
    has_equivalent: bool

_IPC_TO_BNS = {
    "302":  ("103", "murder punishment death imprisonment"),
    "304":  ("105", "culpable homicide not amounting to murder"),
    "304a": ("106", "causing death by negligence rash negligent act"),
    "304b": ("80",  "dowry death"),
    "306":  ("108", "abetment of suicide"),
    "307":  ("109", "attempt to murder"),
    "376":  ("64",  "rape sexual assault punishment"),
    "354":  ("74",  "assault outraging modesty of woman"),
    "378":  ("303", "theft dishonest taking"),
    "379":  ("304", "punishment for theft"),
    "392":  ("309", "robbery"),
    "395":  ("312", "dacoity"),
    "406":  ("316", "criminal breach of trust"),
    "420":  ("318", "cheating fraud"),
    "498a": ("85",  "cruelty by husband relatives dowry"),
    "323":  ("115", "voluntarily causing hurt"),
    "326":  ("118", "voluntarily causing grievous hurt"),
    "341":  ("126", "wrongful restraint"),
    "363":  ("137", "kidnapping"),
    "366":  ("140", "kidnapping abduction woman compel marriage"),
}

_COMPARE_PROMPT = """\
You are an expert on Indian law reform. The IPC was replaced by BNS in 2023.

BNS Section {bns_sec} (replaced IPC Section {ipc_sec}) — actual text from the law:
{bns_text}

Explain concisely:
CHANGES:
- <specific change from IPC to BNS>
- <another change if applicable>
PUNISHMENT_CHANGE: <how punishment changed, or "Unchanged">
KEY_DIFFERENCE: <one sentence — most important change for a lawyer to know>
"""

class LawTransitionAnalyzer:
    def __init__(self, query_router, query_component):
        self.router = query_router
        self.qc = query_component
        self.llm = query_component.llm
        self._prompt = ChatPromptTemplate.from_template(_COMPARE_PROMPT)

    def _get_bns_text(self, section_query: str) -> str:
        try:
            old = self.qc.faiss_db
            self.qc.faiss_db = self.router.load_domain_index("bns_criminal_law")
            docs = self.qc.retrieve_docs(section_query, top_k=2, domain="bns_criminal_law")
            self.qc.faiss_db = old
            return docs[0].page_content[:800] if docs else ""
        except Exception:
            return ""

    def analyze_transition(self, ipc_section: str) -> TransitionAnalysis:
        clean = ipc_section.lower().strip().replace("ipc","").replace("section","").strip()
        if clean not in _IPC_TO_BNS:
            return TransitionAnalysis(
                old_law_ref=f"IPC {ipc_section}", new_law_ref="No direct equivalent",
                old_text="", new_text="",
                changes=["This IPC provision has no direct BNS equivalent or was restructured."],
                punishment_change="See BNS for nearest provision",
                key_difference="Provision was restructured or removed in BNS 2023.",
                has_equivalent=False,
            )
        bns_sec, desc = _IPC_TO_BNS[clean]
        bns_text = self._get_bns_text(f"section {bns_sec} {desc}")
        try:
            resp = (self._prompt | self.llm).invoke({
                "bns_sec": bns_sec, "ipc_sec": clean,
                "bns_text": bns_text or f"Section {bns_sec} covers: {desc}",
            })
            text = resp.content
            changes = re.findall(r"-\s+(.+)", text)
            pm = re.search(r"PUNISHMENT_CHANGE:\s*(.+)", text)
            km = re.search(r"KEY_DIFFERENCE:\s*(.+)", text)
        except Exception:
            changes = [f"Renumbered from IPC {clean} to BNS {bns_sec}"]
            pm = km = None
        return TransitionAnalysis(
            old_law_ref=f"IPC Section {clean.upper()}",
            new_law_ref=f"BNS Section {bns_sec}",
            old_text=f"IPC provision covering: {desc}",
            new_text=bns_text,
            changes=changes[:4] if changes else [f"Renumbered to BNS {bns_sec}"],
            punishment_change=pm.group(1).strip() if pm else "See BNS text",
            key_difference=km.group(1).strip() if km else f"Renumbered from IPC {clean} to BNS {bns_sec}",
            has_equivalent=True,
        )

    def bulk_transition_report(self, ipc_sections: List[str]) -> List[TransitionAnalysis]:
        return [self.analyze_transition(s) for s in ipc_sections]
