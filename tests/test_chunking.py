"""
Chunking strategy tests — verify each strategy produces correct chunks.
Runs without FAISS or LLM.
"""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "../src"))

from langchain_core.documents import Document
from AI_Lawyer.components.chunking_component import (
    _article_based_split, _section_based_split,
    _case_based_split, _rule_based_split, _article_num,
)

CONST = (
    "\n20. Protection in respect of conviction for offences.(1) No person shall be convicted "
    "of any offence except for violation of a law in force at the time of commission.\n"
    "21. Protection of life and personal liberty. No person shall be deprived of his life "
    "or personal liberty except according to procedure established by law.\n"
    "21A. Right to education. The State shall provide free and compulsory education.\n"
    "22. Protection against arrest and detention.(1) No person who is arrested shall be "
    "detained without being informed of the grounds for arrest.\n"
)

BNS = (
    "CHAPTER VI\nOF OFFENCES\n"
    "Causing death 100.(1) If a person commits culpable homicide causing death.\n"
    "Culpable 101.If a person commits culpable homicide not amounting to murder.\n"
    "Punishment 103.(1) Whoever commits murder shall be punished with death or imprisonment "
    "for life, and shall also be liable to fine.\n"
    "Culpable 104.Whoever commits culpable homicide not amounting to murder shall be punished "
    "with imprisonment for life.\n"
)

CASES = (
    "LANDMARK JUDGMENTS\n\n"
    "KESAVANANDA BHARATI v. STATE OF KERALA\nAIR 1973 SC 1461\n"
    "Held: Parliament cannot alter the basic structure of the Constitution.\n\n"
    "MANEKA GANDHI v. UNION OF INDIA\nAIR 1978 SC 597\n"
    "Held: Article 21 protects right to travel abroad as part of personal liberty.\n"
)

RULES = (
    "THE CRIMINAL RULES OF PRACTICE, 1990\n\n"
    "Chapter I - Preliminary\n"
    "Rule 1. These rules may be called the Criminal Rules of Practice, 1990. "
    "They shall come into force at once and apply to all courts in the State.\n"
    "Rule 2. Expressions used shall have the same meaning as in the Code of Criminal Procedure.\n"
    "Rule 3. The Presiding Officer shall keep all the registers prescribed by these rules.\n\n"
    "Chapter II - Records\n"
    "Rule 10. Every Criminal Court shall maintain a general diary in Form No. 1. "
    "In which shall be entered a continuous record of all matters connected with the court.\n"
    "Rule 11. Every court shall maintain a register of cases in Form No. 2.\n"
)


def make(text, domain):
    return [Document(page_content=text, metadata={"source_file": f"{domain}.pdf", "domain": domain})]


def test_article_based_isolates_article21():
    chunks = _article_based_split(make(CONST, "constitution"), "constitution", 700, 80)
    art21 = [c for c in chunks if re.match(r"^\s*21\.", c.page_content.strip())
             and "21A" not in c.page_content[:10]]
    assert len(art21) >= 1, "Article 21 not isolated"
    assert "procedure" in art21[0].page_content.lower()


def test_article_based_no_cross_contamination():
    chunks = _article_based_split(make(CONST, "constitution"), "constitution", 700, 80)
    art21 = [c for c in chunks if re.match(r"^\s*21\.", c.page_content.strip())
             and "21A" not in c.page_content[:10]]
    assert art21, "Art21 chunk not found"
    assert "arrest" not in art21[0].page_content.lower(), "Art21 mixed with Art22"


def test_section_based_isolates_103():
    chunks = _section_based_split(make(BNS, "bns_criminal_law"), "bns_criminal_law", 600, 50)
    sec103 = [c for c in chunks if "103." in c.page_content[:15]]
    assert sec103, "Section 103 not isolated"
    assert "murder" in sec103[0].page_content.lower()
    assert "104." not in sec103[0].page_content[:200], "Sec103 mixed with Sec104"


def test_case_based_isolates_judgments():
    chunks = _case_based_split(make(CASES, "case_law_sc_recent"), "case_law_sc_recent", 1000, 120)
    kesav  = [c for c in chunks if "KESAVANANDA" in c.page_content]
    maneka = [c for c in chunks if "MANEKA GANDHI" in c.page_content]
    assert kesav and maneka, "Judgments not isolated into separate chunks"


def test_metadata_injected():
    chunks = _article_based_split(make(CONST, "constitution"), "constitution", 700, 80)
    for c in chunks:
        assert c.metadata.get("domain") == "constitution"
        assert c.metadata.get("chunking_strategy", "").startswith("article_based")
        assert isinstance(c.metadata.get("chunk_index"), int)


def test_article_num_formats():
    assert _article_num("103.(1) Whoever commits") == "103"
    assert _article_num("21. Protection of life") == "21"
    assert _article_num("21A. Right to education") == "21A"


def test_rule_based_multiple_chunks():
    chunks = _rule_based_split(make(RULES, "procedure_guides_db"), "procedure_guides_db", 800, 100)
    assert len(chunks) >= 2, f"Expected multiple rule chunks, got {len(chunks)}"
