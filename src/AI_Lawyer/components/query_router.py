"""
Query Router — routes queries to the correct legal domain.

Priority:
  1. Fast-path regex  — unambiguous domain signals (highest priority, ordered)
  2. Keyword scoring  — weighted multi/single-word keyword counts
  3. Semantic cosine  — embedding similarity fallback
"""

import re
from typing import Tuple, Dict, List
from pathlib import Path
from langchain_community.vectorstores import FAISS
try:
    from langchain_community.vectorstores import Qdrant as QdrantStore
    from qdrant_client import QdrantClient
except ImportError:
    QdrantStore = None
    QdrantClient = None
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from AI_Lawyer.config.configuration import ConfigurationManager
from AI_Lawyer.utils.logging_setup import logger


# =============================================================================
# Fast-path patterns — checked in ORDER, first match wins.
# =============================================================================

_FAST_PATHS: List[Tuple[str, re.Pattern, float]] = [

    # 1. Consumer Law — checked FIRST to catch "procedure to file a consumer complaint"
    ("consumer_law", re.compile(
        r"\b(procedure\s+(?:to|for)\s+file\s+(?:a\s+)?consumer|"
        r"consumer\s+(?:complaint|protection|forum|court|rights?|dispute)|"
        r"defective\s+(?:product|goods|service)|"
        r"ncdrc|state\s+commission|district\s+forum|"
        r"unfair\s+trade\s+practice|misleading\s+advertisement|"
        r"e.commerce\s+complaint|builder\s+default|"
        r"consumer\s+protection\s+act)\b",
        re.IGNORECASE), 0.92),

    # 2. BNSS / Criminal Procedure
    ("bnss_procedure", re.compile(
        r"\b(bnss|bharatiya\s+nagarik\s+suraksha\s+sanhita|"
        r"(?:code\s+of\s+)?criminal\s+procedure\s+(?:code|sanhita)|crpc|"
        r"fir|first\s+information\s+report|"
        r"charge\s+(?:sheet|framing)|"
        r"(?:police\s+)?(?:remand|custody)|"
        r"cognizable\s+(?:offence|case)|non.cognizable|"
        r"cognizance|takes?\s+cognizance|"
        r"(?:judicial|police)\s+(?:custody|remand)|"
        r"anticipatory\s+bail|bail\s+bond|"
        r"bail\s+(?:application\s+)?under\s+(?:bnss|crpc|section\s+(?:437|438|439|480|482))|"
        r"magistrate\s+(?:order|direction|jurisdiction|cognizance)|"
        r"summons|warrant\s+(?:of\s+arrest|case)|"
        r"section\s+(?:41|46|57|167|173|174|175|176|177|437|438|439|480|482)"
        r"\s+(?:of\s+)?(?:crpc|bnss))\b",
        re.IGNORECASE), 0.93),

    # 3. Legal Templates — requires explicit drafting-intent word
    ("legal_templates_db", re.compile(
        r"\b(?:draft|drafting|write|create|prepare|generate|make)"
        r"\s+(?:a\s+|an\s+|the\s+)?"
        r"(?:bail\s+application|vakalatnama|affidavit|legal\s+notice|rti\s+application|"
        r"power\s+of\s+attorney|writ\s+petition|divorce\s+petition|"
        r"sale\s+deed|rent\s+agreement|lease\s+deed|anticipatory\s+bail\s+application|"
        r"memorandum\s+of\s+(?:understanding|association)|name\s+change\s+affidavit)\b|"
        r"\b(?:template|format|sample)\s+(?:for|of)\s+\w+|"
        r"\b(?:vakalatnama|rent\s+agreement|lease\s+deed)\b",
        re.IGNORECASE), 0.95),

    # 4. Constitution
    ("constitution", re.compile(
        r"\b(article\s+\d+[A-Za-z]?|"
        r"amendment\s+\d+|"
        r"fundamental\s+right|"
        r"directive\s+principle|"
        r"constitutional\s+(?:right|provision|amendment|validity|law|remedy)|"
        r"constitution\s+of\s+india|"
        r"preamble\s+(?:of|to)\s+(?:the\s+)?constitution|"
        r"right\s+to\s+(?:life|equality|education|speech|religion|property)|"
        r"habeas\s+corpus|mandamus|certiorari|quo\s+warranto|"
        r"article\s+(?:14|15|16|17|19|20|21|21a|22|32|44|51a|226|356|368))\b",
        re.IGNORECASE), 0.95),

    # 5. Supreme Court Case Law
    ("case_law_sc_recent", re.compile(
        r"\b(landmark\s+(?:judgment|case|ruling|decision)|"
        r"supreme\s+court\s+(?:held|ruling|judgment|case|decided|order)|"
        r"AIR\s+\d{4}\s+SC|\d{4}\s+\(\d+\)\s+SCC|"
        r"ratio\s+decidendi|obiter\s+dictum|"
        r"(?:kesavananda|maneka\s+gandhi|vishaka|shah\s+bano|olga\s+tellis|"
        r"navtej\s+singh|puttaswamy|minerva\s+mills|golaknath|indira\s+gandhi)\b|"
        r"held\s+by\s+(?:the\s+)?supreme\s+court|"
        r"overruled\s+(?:the\s+)?(?:earlier|previous)\s+(?:judgment|decision))\b",
        re.IGNORECASE), 0.92),

    # 6. Procedure Guides — "how to file", "steps for", court fees, forms
    ("procedure_guides_db", re.compile(
        r"\b(how\s+to\s+(?:file|register|submit|apply|obtain|challenge)|"
        r"steps?\s+(?:to|for)\s+(?:file|filing|register|apply|obtain)|"
        r"process\s+(?:of|for)\s+(?:filing|appeal|registration|divorce|complaint)|"
        r"procedure\s+(?:for|to)\s+(?:file|filing|appeal|challenge|obtain)|"
        r"criminal\s+rules\s+of\s+practice|"
        r"court\s+(?:fee|fees|stamp|form\s+no|register|diary)|"
        r"form\s+no\s*\.?\s*\d+|"
        r"(?:filing|submission)\s+(?:fee|deadline|requirement|document))\b",
        re.IGNORECASE), 0.90),

    # 7. Sakshya / Evidence
    ("sakshya_evidence", re.compile(
        r"\b(sakshya|bharatiya\s+sakshya|(?:indian\s+)?evidence\s+act|"
        r"burden\s+of\s+proof|"
        r"admissib(?:le|ility)|"
        r"hearsay\s+(?:evidence|rule)|"
        r"(?:oral|documentary|circumstantial|electronic)\s+evidence|"
        r"expert\s+(?:witness|opinion|testimony)|"
        r"examination.in.chief|cross.examination|re.examination|"
        r"confess(?:ion|ed)|dying\s+declaration|res\s+gestae)\b",
        re.IGNORECASE), 0.92),

    # 8. BNS / Criminal Law
    ("bns_criminal_law", re.compile(
        r"\b(bns\b|bharatiya\s+nyaya\s+sanhita|"
        r"ipc\s+\d+[A-Za-z]?|section\s+\d+\s+(?:of\s+)?(?:ipc|bns|indian\s+penal)|"
        r"(?:punishment|sentence)\s+for\s+(?:murder|rape|theft|robbery|"
        r"dacoity|cheating|fraud|assault|kidnapping|extortion|hurt)|"
        r"(?:murder|culpable\s+homicide|rape|theft|robbery|dacoity|"
        r"extortion|kidnapping|abduction|cheating|fraud|forgery|"
        r"defamation|sedition|obscenity|assault|grievous\s+hurt)\s+"
        r"(?:under|punish|offence|section|law)|"
        r"section\s+(?:103|104|105|106|64|65|80|85|115|118|137|140|"
        r"232|303|304|305|309|312|316|318|356)\s*(?:\(|\s+(?:of|bns|ipc)))\b",
        re.IGNORECASE), 0.90),

    # 9. Negotiable Instruments / Cheque bounce
    ("negotiable_instruments", re.compile(
        r"\b(cheque\s+(?:bounce|dishonour|dishonor|return)|"
        r"section\s+138|ni\s+act|negotiable\s+instruments|"
        r"demand\s+notice.*cheque|cheque.*demand\s+notice|"
        r"insufficient\s+funds|stop\s+payment|"
        r"138.*negotiable|dishonoured\s+cheque)\b",
        re.IGNORECASE), 0.93),

    # 10. Domestic Violence
    ("domestic_violence", re.compile(
        r"\b(domestic\s+violence|pwdva|protection\s+order|"
        r"residence\s+order|monetary\s+relief.*domestic|"
        r"domestic\s+violence\s+act|protection\s+of\s+women|"
        r"shared\s+household|abused\s+(?:wife|woman|spouse))\b",
        re.IGNORECASE), 0.92),

    # 11. RTI
    ("rti", re.compile(
        r"\b(right\s+to\s+information|rti\s+(?:application|appeal|request)|"
        r"public\s+information\s+officer|pio\s+(?:response|reply)|"
        r"central\s+information\s+commission|state\s+information\s+commission|"
        r"information\s+exempt|rti\s+act|30\s+day.*information)\b",
        re.IGNORECASE), 0.92),

    # 12. Contract Law
    ("contract_law", re.compile(
        r"\b(breach\s+of\s+contract|void\s+(?:agreement|contract)|"
        r"voidable\s+contract|specific\s+performance|"
        r"indian\s+contract\s+act|contract\s+act\s+1872|"
        r"offer\s+and\s+acceptance|consideration.*contract|"
        r"contract.*consideration|liquidated\s+damages|"
        r"indemnity|guarantee.*contract|contract.*guarantee)\b",
        re.IGNORECASE), 0.90),

    # 13. Property Law
    ("property_law", re.compile(
        r"\b(transfer\s+of\s+property\s+act|\btpa\b|"
        r"mortgage\s+(?:deed|property|immovable)|"
        r"immovable\s+property\s+(?:transfer|sale|lease|gift)|"
        r"transfer\s+of\s+(?:immovable\s+)?property|"
        r"mortgagor|mortgagee|"
        r"easement\s+(?:right|property)|"
        r"covenant.*property\s+law)\b",
        re.IGNORECASE), 0.90),
]


# =============================================================================
# Keyword lists — fallback scoring when no fast-path matches
# =============================================================================

_DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "constitution": [
        "article", "constitution", "fundamental rights", "directive principles",
        "preamble", "amendment", "right to life", "freedom of speech",
        "habeas corpus", "writ", "constitutional", "citizenship",
    ],
    "bns_criminal_law": [
        "bns", "ipc", "offence", "murder", "theft", "rape", "fraud",
        "kidnapping", "robbery", "assault", "hurt", "conviction",
        "imprisonment", "culpable", "negligence", "penal", "crime",
    ],
    "bnss_procedure": [
        "bnss", "crpc", "fir", "first information report", "charge sheet",
        "remand", "custody", "cognizable", "anticipatory bail",
        "magistrate", "summons", "warrant", "investigation",
    ],
    "sakshya_evidence": [
        "evidence", "sakshya", "witness", "testimony", "admission",
        "confession", "hearsay", "expert opinion", "burden of proof",
        "admissibility", "documentary", "dying declaration",
    ],
    "case_law_sc_recent": [
        "judgment", "ruling", "case law", "supreme court", "precedent",
        "landmark", "writ petition", "verdict", "scc", "ratio decidendi",
        "obiter", "overruled", "held",
    ],
    "procedure_guides_db": [
        "how to file", "filing procedure", "court fee", "steps to",
        "process of filing", "criminal rules", "form no",
        "documentation", "guideline",
    ],
    "legal_templates_db": [
        "template", "draft", "sample", "deed", "agreement",
        "affidavit", "power of attorney", "legal notice",
        "vakalatnama", "rti", "memorandum",
    ],
    "consumer_law": [
        "consumer", "consumer complaint", "consumer forum", "ncdrc",
        "defective product", "unfair trade practice", "consumer protection",
    ],
    "negotiable_instruments": [
        "cheque bounce", "cheque dishonour", "section 138", "ni act",
        "negotiable instruments", "demand notice", "dishonoured cheque",
    ],
    "domestic_violence": [
        "domestic violence", "pwdva", "protection order",
        "residence order", "shared household",
    ],
    "rti": [
        "right to information", "rti", "public information officer",
        "information commission", "rti application",
    ],
    "contract_law": [
        "contract", "breach of contract", "void agreement",
        "indian contract act", "consideration", "specific performance",
    ],
    "property_law": [
        "transfer of property", "tpa", "mortgage deed",
        "immovable property", "mortgagor", "mortgagee",
    ],
}


class QueryRouter:

    DOMAIN_KEYWORDS = _DOMAIN_KEYWORDS

    def __init__(
        self,
        config_manager: ConfigurationManager = None,
        embedding_model: SentenceTransformer = None,
    ):
        self.config_manager = config_manager or ConfigurationManager()
        self.embedding_model = embedding_model

        if not self.embedding_model:
            cfg = self.config_manager.get_embeddings_config()
            self.embedding_model = SentenceTransformer(cfg.model)

        self.vdb_config = self.config_manager.get_vector_db_config()
        self.faiss_indices: Dict[str, FAISS] = {}
        logger.info("QueryRouter initialized")

    # ── Classification ────────────────────────────────────────────────────────

    def classify_query(self, query: str) -> Tuple[str, float]:
        q = query.strip()

        # Step 1: fast-path
        for domain, pattern, confidence in _FAST_PATHS:
            if pattern.search(q):
                logger.info(
                    "Fast-path: domain='%s' conf=%.2f query='%s'",
                    domain, confidence, q[:80],
                )
                return domain, confidence

        # Step 2: keyword scoring
        q_lower = q.lower()
        scores: Dict[str, float] = {
            domain: sum(
                2.0 if len(kw.split()) > 1 else 1.0
                for kw in kws if kw in q_lower
            )
            for domain, kws in _DOMAIN_KEYWORDS.items()
        }

        max_score = max(scores.values()) if scores else 0
        if max_score >= 1:
            top = max(scores, key=scores.get)
            conf = min(0.92, 0.60 + max_score * 0.08)
            logger.info(
                "Keyword: domain='%s' score=%.1f conf=%.2f", top, max_score, conf
            )
            return top, conf

        # Step 3: semantic fallback
        try:
            q_emb = self.embedding_model.encode(q_lower)
            sims = {
                d: float(
                    cosine_similarity(
                        [q_emb],
                        [self.embedding_model.encode(" ".join(kws[:8]))]
                    )[0][0]
                )
                for d, kws in _DOMAIN_KEYWORDS.items()
            }
            top = max(sims, key=sims.get)
            conf = max(0.50, min(0.85, sims[top]))
            logger.info("Semantic: domain='%s' sim=%.3f", top, sims[top])
            return top, conf
        except Exception as exc:
            logger.error("Semantic fallback failed: %s", exc)
            return "bns_criminal_law", 0.50

    # ── Index loading ─────────────────────────────────────────────────────────

    def _get_provider(self) -> str:
        try:
            return getattr(self.config_manager.get_vector_db_config(), "provider", "faiss")
        except Exception:
            return "faiss"

    def _get_qdrant_settings(self):
        try:
            vdb = self.config_manager.get_vector_db_config()
            return getattr(vdb, "qdrant_host", "localhost"), getattr(vdb, "qdrant_port", 6333)
        except Exception:
            return "localhost", 6333

    def load_domain_index(self, domain: str, force_reload: bool = False):
        """Load FAISS or Qdrant index depending on config.yaml provider."""
        if domain in self.faiss_indices and not force_reload:
            return self.faiss_indices[domain]

        provider = self._get_provider()

        if provider == "qdrant":
            if QdrantClient is None:
                raise ImportError("pip install qdrant-client langchain-community")
            host, port = self._get_qdrant_settings()
            try:
                client = QdrantClient(host=host, port=port)
                collections = [c.name for c in client.get_collections().collections]
                if domain not in collections:
                    raise FileNotFoundError(
                        f"Qdrant collection '{domain}' not found. "
                        "Run 'python main.py' to rebuild."
                    )
                store = QdrantStore(
                    client=client,
                    collection_name=domain,
                    embeddings=self.embedding_model,
                )
                self.faiss_indices[domain] = store
                logger.info("Loaded Qdrant collection: '%s'", domain)
                return store
            except Exception as exc:
                logger.warning("Qdrant load failed for '%s': %s — falling back to FAISS", domain, exc)
                provider = "faiss"

        # FAISS path
        domain_path = self.config_manager.get_domain_vector_db_path(domain)
        if not (domain_path / "index.faiss").exists():
            raise FileNotFoundError(
                f"FAISS index not found for domain '{domain}' at {domain_path}. "
                "Please run 'python main.py' first."
            )
        faiss_db = FAISS.load_local(
            str(domain_path), self.embedding_model,
            allow_dangerous_deserialization=True,
        )
        self.faiss_indices[domain] = faiss_db
        logger.info("Loaded FAISS index: '%s'", domain)
        return faiss_db

    def get_domain_config(self, domain: str) -> Dict:
        try:
            dc = self.config_manager.get_domain_chunking_config(domain)
            return {
                "domain": domain, "chunk_size": dc.chunk_size,
                "chunk_overlap": dc.chunk_overlap,
                "strategy": dc.strategy, "description": dc.description,
            }
        except Exception as exc:
            logger.warning("Could not load domain config for '%s': %s", domain, exc)
            return {
                "domain": domain, "chunk_size": 1000,
                "chunk_overlap": 200, "strategy": "default",
                "description": f"Default config for {domain}",
            }

    def route_query(self, query: str) -> Tuple[str, FAISS, Dict]:
        domain, confidence = self.classify_query(query)
        try:
            faiss_index = self.load_domain_index(domain)
        except FileNotFoundError:
            available = self.get_all_available_domains()
            if not available:
                raise RuntimeError(
                    "No vector store indices found. "
                    "Run 'python main.py' to build the vector store."
                )
            logger.warning(
                "Index missing for '%s', falling back to '%s'", domain, available[0]
            )
            domain = available[0]
            faiss_index = self.load_domain_index(domain)

        domain_config = self.get_domain_config(domain)
        domain_config["classification_confidence"] = confidence
        logger.info("Routed to '%s' (conf=%.2f)", domain, confidence)
        return domain, faiss_index, domain_config

    def get_all_available_domains(self) -> List[str]:
        base = Path(self.vdb_config.base_path)
        available = [
            d for d in self.vdb_config.domains
            if (base / d / "index.faiss").exists()
        ]
        logger.info("Available domains: %s", available)
        return available

    def clear_cache(self):
        self.faiss_indices.clear()
        logger.info("Cleared FAISS index cache")

    def preprocess_query(self, query: str) -> str:
        return re.sub(r"\s+", " ", query.lower().strip())

    def apply_domain_boosters(self, scores: Dict, query: str) -> Dict:
        return scores