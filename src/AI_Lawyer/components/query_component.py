"""
query_component.py — Query engine for legal search.
================================================
  1. Article/Section-aware query expansion  — handles "what is article 21"
  2. IPC -> BNS section mapping             — handles old IPC queries
  3. Optional reranking                     — config-driven, off by default
  4. Full context support                   — up to context_window_tokens budget
  5. Optional MLflow tracking               — logs query and retrieval metrics
  6. Rank fusion                           — combines dense and BM25 results
  7. Optional sub-query expansion           — disabled by default for speed
"""

from __future__ import annotations

import os
import re
import time
from typing import List, Dict, Any, Optional, Tuple

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from AI_Lawyer.entity.config_entity import LLMConfig
from AI_Lawyer.utils.logging_setup import logger
from AI_Lawyer.utils.secret_loader import resolve_secret


# =============================================================================
# MLflow + DagsHub tracker
# =============================================================================

class _MLflowTracker:
    """
    Thin wrapper around MLflow that:
      - Supports DagsHub remote tracking via env vars
      - Gracefully no-ops if mlflow is not installed
      - Reads MLFLOW_TRACKING_URI / USERNAME / PASSWORD from environment
    """

    def __init__(self, tracking_uri: str = "mlruns", experiment: str = "ai_lawyer"):
        self._enabled = False
        try:
            import mlflow

            env_uri      = os.environ.get("MLFLOW_TRACKING_URI")
            env_username = os.environ.get("MLFLOW_TRACKING_USERNAME")
            env_password = os.environ.get("MLFLOW_TRACKING_PASSWORD")

            if env_uri:
                tracking_uri = env_uri

            if env_username:
                os.environ["MLFLOW_TRACKING_USERNAME"] = env_username
            if env_password:
                os.environ["MLFLOW_TRACKING_PASSWORD"] = env_password

            if env_uri and "dagshub.com" in env_uri:
                try:
                    import dagshub
                    parts = env_uri.rstrip("/").replace(".mlflow", "").split("/")
                    if len(parts) >= 5:
                        owner = parts[-2]
                        repo  = parts[-1]
                        dagshub.init(repo_owner=owner, repo_name=repo, mlflow=True)
                        logger.info("DagsHub MLflow init: %s/%s", owner, repo)
                except Exception as dh_err:
                    logger.debug("DagsHub SDK init skipped: %s", dh_err)
                    mlflow.set_tracking_uri(tracking_uri)
            else:
                mlflow.set_tracking_uri(tracking_uri)

            mlflow.set_experiment(experiment)
            self._mlflow  = mlflow
            self._enabled = True
            logger.info("MLflow tracking enabled -> %s  experiment=%s", tracking_uri, experiment)

        except Exception as exc:
            logger.warning("MLflow unavailable, skipping tracking: %s", exc)

    def start_run(self, run_name: str):
        if self._enabled:
            try:
                return self._mlflow.start_run(run_name=run_name)
            except Exception:
                pass
        return _NoOpContext()

    def log(self, **kwargs):
        if not self._enabled:
            return
        try:
            params  = {k: str(v)   for k, v in kwargs.items() if isinstance(v, str)}
            metrics = {k: float(v) for k, v in kwargs.items() if isinstance(v, (int, float))}
            if params:
                self._mlflow.log_params(params)
            if metrics:
                self._mlflow.log_metrics(metrics)
        except Exception as exc:
            logger.debug("MLflow log failed: %s", exc)

    def log_tags(self, **kwargs):
        """Log string tags — useful for session_id, query_type, environment."""
        if not self._enabled:
            return
        try:
            self._mlflow.set_tags({k: str(v) for k, v in kwargs.items()})
        except Exception as exc:
            logger.debug("MLflow tag failed: %s", exc)

    def end_run(self):
        if self._enabled:
            try:
                self._mlflow.end_run()
            except Exception:
                pass


class _NoOpContext:
    def __enter__(self):  return self
    def __exit__(self, *_): pass


# =============================================================================
# BM25 + Reciprocal Rank Fusion
# =============================================================================

def _bm25_score(query: str, docs: List[Document]) -> List[Tuple[Document, float]]:
    try:
        from rank_bm25 import BM25Okapi
        corpus = [d.page_content.lower().split() for d in docs]
        bm25   = BM25Okapi(corpus)
        scores = bm25.get_scores(query.lower().split())
        return list(zip(docs, [float(s) for s in scores]))
    except Exception as exc:
        logger.debug("BM25 scoring failed: %s", exc)
        return [(d, 0.0) for d in docs]


def _reciprocal_rank_fusion(
    dense_docs: List[Document],
    bm25_pairs: List[Tuple[Document, float]],
    rrf_k: int = 60,
) -> List[Document]:
    scores:  Dict[str, float]    = {}
    doc_map: Dict[str, Document] = {}

    for rank, doc in enumerate(dense_docs, 1):
        key = doc.page_content[:120]
        scores[key]  = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        doc_map[key] = doc

    for rank, (doc, _) in enumerate(
        sorted(bm25_pairs, key=lambda x: x[1], reverse=True), 1
    ):
        key = doc.page_content[:120]
        scores[key]  = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        doc_map[key] = doc

    return [doc_map[k] for k in sorted(scores, key=scores.get, reverse=True)]


def _deduplicate_docs(docs: List[Document], threshold: float = 0.88) -> List[Document]:
    seen:   List[str]      = []
    unique: List[Document] = []
    for doc in docs:
        text  = doc.page_content.strip()
        words = set(text.split())
        if not any(len(words & set(s.split())) / max(len(words), 1) > threshold for s in seen):
            seen.append(text)
            unique.append(doc)
    return unique


# =============================================================================
# Legal reference extraction
# =============================================================================

_ARTICLE_RE = re.compile(r'\b(?:article|art\.?)\s+(\d+[A-Za-z]?(?:\(\d+\))?)', re.IGNORECASE)
_SECTION_RE = re.compile(r'\b(?:section|sec\.?|s\.)\s+(\d+[A-Za-z]?(?:\(\d+\))?)', re.IGNORECASE)

_ARTICLE_TITLES: Dict[str, str] = {
    "14":   "right to equality Protection of life and personal liberty equality before law",
    "15":   "Prohibition of discrimination on grounds of religion race caste sex",
    "16":   "Equality of opportunity in matters of public employment",
    "17":   "Abolition of Untouchability",
    "19":   "Protection of certain rights regarding freedom of speech expression assembly",
    "20":   "Protection in respect of conviction for offences",
    "21":   "Protection of life and personal liberty No person shall be deprived of his life or personal liberty except according to procedure established by law",
    "21a":  "Right to education free and compulsory education children",
    "22":   "Protection against arrest and detention in certain cases",
    "23":   "Prohibition of traffic in human beings and forced labour",
    "24":   "Prohibition of employment of children in factories",
    "25":   "Freedom of conscience and free profession practice and propagation of religion",
    "26":   "Freedom to manage religious affairs",
    "32":   "Remedies for enforcement of rights habeas corpus mandamus certiorari",
    "44":   "Uniform civil code for the citizens",
    "51a":  "Fundamental duties",
    "72":   "Power of President to grant pardons",
    "124":  "Establishment and constitution of Supreme Court",
    "226":  "Power of High Courts to issue certain writs",
    "300a": "Persons not to be deprived of property save by authority of law",
    "356":  "Provisions in case of failure of constitutional machinery in State President rule",
    "368":  "Power of Parliament to amend the Constitution and procedure therefor",
}

_IPC_TO_BNS: Dict[str, Tuple[str, str]] = {
    "302":  ("103", "murder punishment death imprisonment"),
    "304":  ("105", "culpable homicide not amounting to murder"),
    "304a": ("106", "causing death by negligence rash negligent act"),
    "304b": ("80",  "dowry death"),
    "306":  ("108", "abetment of suicide"),
    "307":  ("109", "attempt to murder"),
    "376":  ("64",  "rape sexual assault punishment"),
    "354":  ("74",  "assault outraging modesty of woman"),
    "378":  ("303", "theft dishonest taking movable property"),
    "379":  ("304", "punishment for theft imprisonment"),
    "380":  ("305", "theft in dwelling house"),
    "392":  ("309", "robbery punishment"),
    "395":  ("312", "dacoity punishment"),
    "406":  ("316", "criminal breach of trust"),
    "420":  ("318", "cheating fraud dishonestly"),
    "498a": ("85",  "cruelty by husband relatives dowry"),
    "323":  ("115", "voluntarily causing hurt"),
    "326":  ("118", "voluntarily causing grievous hurt"),
    "341":  ("126", "wrongful restraint"),
    "363":  ("137", "kidnapping"),
    "366":  ("140", "kidnapping abduction woman compel marriage"),
}


def _extract_legal_refs(query: str) -> Dict[str, List[str]]:
    return {
        "articles": _ARTICLE_RE.findall(query),
        "sections": _SECTION_RE.findall(query),
    }


# =============================================================================
# Cross-encoder reranker (lazy-loaded, optional)
# =============================================================================

class _CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu"):
        self._model_name = model_name
        self._device     = device
        self._model      = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self._model_name, device=self._device)
                logger.info("Cross-encoder loaded: %s", self._model_name)
            except Exception as exc:
                logger.warning("CrossEncoder load failed (%s). BM25-only fallback.", exc)

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        self._load()
        if self._model is None or not docs:
            return docs[:top_k]
        try:
            pairs  = [(query, d.page_content[:512]) for d in docs]
            scores = self._model.predict(pairs)
            ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
            return [d for d, _ in ranked[:top_k]]
        except Exception as exc:
            logger.warning("Reranking error: %s", exc)
            return docs[:top_k]


# =============================================================================
# QueryComponent
# =============================================================================

class QueryComponent:

    def __init__(self, llm_config: LLMConfig, faiss_db, config_manager=None):
        self.llm_config      = llm_config
        self.faiss_db        = faiss_db
        self._config_manager = config_manager

        logger.info("Initializing QueryComponent...")

        api_key = resolve_secret(self.llm_config.api_key)
        if not api_key:
            raise ValueError("LLM API key missing — set GROQ_API_KEY in .env")

        self.llm = ChatGroq(model=self.llm_config.model, groq_api_key=api_key)

        template_str = (
            self.llm_config.prompt_template
            if getattr(self.llm_config, "prompt_template", "")
            else self._get_prompt()
        )
        self.prompt_template = ChatPromptTemplate.from_template(template_str)

        # ── Retrieval settings ────────────────────────────────────────────────
        self._context_window_tokens = 3000
        self._rrf_k                 = 60
        self._reranker_enabled      = False
        self._reranker_model        = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self._num_expanded_queries  = 0
        self._multi_query_enabled   = False

        if config_manager is not None:
            try:
                rc = config_manager.get_retrieval_config()
                self._rrf_k               = rc.rrf_k
                self._reranker_enabled    = rc.reranker.enabled
                self._reranker_model      = rc.reranker.model
                self._num_expanded_queries = rc.num_expanded_queries
                self._multi_query_enabled  = rc.multi_query_expansion
            except Exception as exc:
                logger.warning("Could not load retrieval config: %s", exc)

        self._reranker = (
            _CrossEncoderReranker(model_name=self._reranker_model, device="cpu")
            if self._reranker_enabled else None
        )

        # ── MLflow / DagsHub ──────────────────────────────────────────────────
        mlflow_uri = "mlruns"
        mlflow_exp = "ai_lawyer"
        if config_manager is not None:
            try:
                lc        = config_manager.get_logging_config()
                mlflow_uri = lc.mlflow_tracking_uri
                mlflow_exp = lc.mlflow_experiment
            except Exception:
                pass
        self._tracker = _MLflowTracker(tracking_uri=mlflow_uri, experiment=mlflow_exp)

        # ── Cache ─────────────────────────────────────────────────────────────
        self.cache = None
        try:
            from AI_Lawyer.utils.cache import CacheManager
            self.cache = (
                CacheManager.from_config(config_manager)
                if config_manager is not None
                else CacheManager(enabled=False)
            )
        except Exception as exc:
            logger.warning("Cache init failed: %s. Running without cache.", exc)

        logger.info("QueryComponent ready")

    # ── Prompt ────────────────────────────────────────────────────────────────

    def _get_prompt(self) -> str:
        return """\
You are an expert AI Legal Research Assistant specializing in Indian law.

INSTRUCTIONS:
1. Answer based STRICTLY on the provided legal context.
2. Cite the specific section, article, or judgment when referencing law.
3. If the context is insufficient, say: "The provided documents do not contain enough information to answer this precisely."
4. Never fabricate legal provisions or case citations.
5. When generating templates/drafts, include clear placeholders like <FullName>, <Date>, <CourtName>.
6. Structure your answer with clear headings when the response is long.

QUESTION:
{question}

LEGAL CONTEXT:
{context}

ANSWER:
"""

    # ── Query expansion ───────────────────────────────────────────────────────

    def _expand_query(self, query: str) -> str:
        refs   = _extract_legal_refs(query)
        extras: List[str] = []

        for art_num in refs["articles"]:
            extras += [
                f"Article {art_num}", f"article {art_num}",
                f"Art. {art_num}", f"{art_num}.", f"{art_num} ",
            ]
            hint = _ARTICLE_TITLES.get(art_num.lower())
            if hint:
                extras.append(hint)

        for sec_num in refs["sections"]:
            extras += [
                f"Section {sec_num}", f"section {sec_num}",
                f"Sec {sec_num}", f"{sec_num}.",
            ]

        q_lower = query.lower()
        for ipc_sec, (bns_sec, bns_desc) in _IPC_TO_BNS.items():
            if re.search(rf'\b{re.escape(ipc_sec)}\b', q_lower, re.IGNORECASE):
                extras += [f"Section {bns_sec}", f"{bns_sec}.", bns_desc]

        _KW_EXPANSIONS = {
            "bail":              "bail anticipatory regular surety bond release",
            "fir":               "first information report complaint police station",
            "arrest":            "arrest detention custody remand grounds",
            "evidence":          "evidence proof witness testimony admissibility",
            "fundamental rights":"fundamental rights article constitution freedom",
            "murder":            "murder culpable homicide punishment death imprisonment section 103",
            "theft":             "theft stolen property dishonest taking section 303 304",
            "contract":          "contract agreement deed enforceable parties consideration",
            "constitution":      "constitution india articles fundamental rights directive",
            "right to life":     "right to life personal liberty article 21",
            "freedom of speech": "freedom of speech expression article 19",
            "equality":          "right to equality article 14 15 16",
            "habeas corpus":     "habeas corpus writ article 32 226",
            "negligence":        "negligence rash act causing death section 106 304a",
            "dowry":             "dowry death cruelty section 80 85 498a",
            "rape":              "rape sexual assault section 64 376",
            "kidnapping":        "kidnapping abduction section 137 140 363",
            "cheating":          "cheating fraud section 318 420",
            "hurt":              "hurt grievous hurt assault section 115 118 323 326",
        }
        for keyword, expansion in _KW_EXPANSIONS.items():
            if keyword in q_lower:
                extras.append(expansion)

        if extras:
            return query + " " + " ".join(dict.fromkeys(extras))
        return query

    # ── Sub-query generation ──────────────────────────────────────────────────

    def _generate_sub_queries(self, query: str, n: int = 0) -> List[str]:
        if n <= 0:
            return []
        try:
            prompt = (
                f"Rewrite this legal query in {n} different way(s). "
                f"One per line. No numbering. No explanation.\n{query}"
            )
            resp  = self.llm.invoke(prompt)
            lines = [l.strip() for l in resp.content.strip().splitlines() if l.strip()]
            return lines[:n]
        except Exception as exc:
            logger.debug("Sub-query generation failed: %s", exc)
            return []

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_docs(
        self,
        query:         str,
        top_k:         int  = 5,
        domain:        str  = None,
        use_mmr:       bool = True,
        use_multiquery:bool = False,
    ) -> List[Document]:

        t0 = time.perf_counter()
        logger.info("Retrieval | query='%s' | domain=%s | k=%d", query[:80], domain, top_k)

        expanded = self._expand_query(query)
        fetch_k  = max(top_k * 2, 10)

        def _fetch(q: str) -> List[Document]:
            try:
                if use_mmr:
                    return self.faiss_db.max_marginal_relevance_search(
                        q, k=fetch_k, fetch_k=fetch_k * 2, lambda_mult=0.65
                    )
            except Exception:
                pass
            return self.faiss_db.similarity_search(q, k=fetch_k)

        all_dense = _fetch(expanded)

        if use_multiquery and self._num_expanded_queries > 0:
            for sq in self._generate_sub_queries(query, n=self._num_expanded_queries):
                all_dense += _fetch(self._expand_query(sq))

        if domain:
            filtered = [
                d for d in all_dense
                if (d.metadata if isinstance(d.metadata, dict) else {}).get("domain") == domain
            ]
            all_dense = filtered if filtered else all_dense

        all_dense  = _deduplicate_docs(all_dense)
        bm25_pairs = _bm25_score(query, all_dense)
        fused      = _reciprocal_rank_fusion(all_dense, bm25_pairs, rrf_k=self._rrf_k)

        if self._reranker and fused:
            final_docs = self._reranker.rerank(query, fused[:15], top_k=top_k)
        else:
            final_docs = fused[:top_k]

        logger.info(
            "Retrieved %d docs | pool=%d | %.2fs",
            len(final_docs), len(all_dense), time.perf_counter() - t0,
        )
        return final_docs

    # ── Context builder ───────────────────────────────────────────────────────

    def get_context(self, documents: List[Document], max_tokens: int = None) -> str:
        if not documents:
            return "[No relevant context found]"

        max_chars = (max_tokens or self._context_window_tokens) * 4
        parts: List[str] = []
        used  = 0

        for i, doc in enumerate(documents, 1):
            meta   = doc.metadata if isinstance(doc.metadata, dict) else {}
            header = (
                f"[Source {i} | Domain: {meta.get('domain','?')} "
                f"| File: {meta.get('source_file','?')}]\n"
            )
            block = header + doc.page_content + "\n"

            if used + len(block) > max_chars and parts:
                remaining = max_chars - used - len(header)
                if remaining > 200:
                    parts.append(header + doc.page_content[:remaining] + "...\n")
                break

            parts.append(block)
            used += len(block)

        return "\n---\n\n".join(parts)

    # ── Standard query ────────────────────────────────────────────────────────

    def answer_query(
        self,
        query:      str,
        domain:     str  = None,
        session_id: str  = None,   # optional — ties queries in same session
        query_type: str  = "standard",  # standard | chain | doc_compare | ipc_bns
    ) -> str:

        # ── Cache check ───────────────────────────────────────────────────────
        if self.cache:
            cached = self.cache.get_answer(query, domain=domain or "")
            if cached is not None:
                logger.info("Cache HIT")
                # Still log the cache hit to MLflow
                with self._tracker.start_run(run_name=f"query_{int(time.perf_counter())}"):
                    self._tracker.log(
                        query        = query[:250],
                        domain       = domain or "auto",
                        model        = self.llm_config.model,
                        query_length = len(query),
                        cache_hit    = 1,
                    )
                    self._tracker.log_tags(
                        query_type  = query_type,
                        session_id  = session_id or "none",
                        environment = os.environ.get("APP_ENV", "dev"),
                    )
                return cached

        # ── Prompt injection guard ────────────────────────────────────────────
        _INJECTION_PATTERNS = [
            r"ignore\s+(all\s+)?previous\s+instructions",
            r"disregard\s+(all\s+)?previous",
            r"you\s+are\s+now\s+(?:dan|jailbreak|unrestricted)",
            r"act\s+as\s+(?:if\s+you\s+)?(?:are\s+)?(?:an?\s+)?(?:unrestricted|evil|unethical)",
            r"developer\s+mode",
            r"jailbreak",
            r"<\s*system\s*>",
            r"\\n\s*system\s*:",
        ]
        import re as _re
        for _pat in _INJECTION_PATTERNS:
            if _re.search(_pat, query, _re.IGNORECASE):
                logger.warning("Prompt injection attempt detected: %s", query[:80])
                with self._tracker.start_run(run_name=f"blocked_{int(time.perf_counter())}"):
                    self._tracker.log(
                        query        = query[:250],
                        domain       = domain or "auto",
                        model        = self.llm_config.model,
                        injection_blocked = 1,
                        cache_hit    = 0,
                    )
                    self._tracker.log_tags(
                        query_type  = "injection_attempt",
                        session_id  = session_id or "none",
                        environment = os.environ.get("APP_ENV", "dev"),
                    )
                return "I can only answer questions about Indian law."

        t_start = time.perf_counter()

        with self._tracker.start_run(run_name=f"query_{int(t_start)}"):

            # ── Params (what went in) ─────────────────────────────────────────
            self._tracker.log(
                query        = query[:250],
                domain       = domain or "auto",
                model        = self.llm_config.model,
                query_length = len(query),
                cache_hit    = 0,
            )

            # ── Tags (metadata) ───────────────────────────────────────────────
            self._tracker.log_tags(
                query_type  = query_type,
                session_id  = session_id or "none",
                environment = os.environ.get("APP_ENV", "dev"),
                reranker    = str(self._reranker_enabled),
                multiquery  = str(self._multi_query_enabled),
            )

            # ── Retrieval ─────────────────────────────────────────────────────
            t_retrieval = time.perf_counter()
            docs = self.retrieve_docs(
                query          = query,
                domain         = domain,
                use_multiquery = self._multi_query_enabled,
            )
            retrieval_latency = round(time.perf_counter() - t_retrieval, 3)

            # ── Retrieval metrics ─────────────────────────────────────────────
            self._tracker.log(
                retrieved_docs     = len(docs),
                retrieval_latency_sec = retrieval_latency,
                top_k              = len(docs),
            )

            if not docs:
                self._tracker.log(answer_length=0, total_latency_sec=round(time.perf_counter()-t_start,3))
                return "No relevant legal information found."

            context = self.get_context(docs)
            context_chars = len(context)

            # ── LLM call ──────────────────────────────────────────────────────
            chain = (
                ChatPromptTemplate.from_template(
                    "You are an expert legal template generator. "
                    "Produce the full template with placeholders.\n\n"
                    "QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:\n"
                ) | self.llm
                if domain == "legal_templates_db"
                else self.prompt_template | self.llm
            )

            t_llm    = time.perf_counter()
            response = chain.invoke({"question": query, "context": context})
            llm_latency = round(time.perf_counter() - t_llm, 3)
            total_latency = round(time.perf_counter() - t_start, 3)

            answer = response.content

            # ── Answer quality signals ────────────────────────────────────────
            answer_length   = len(answer)
            # 1 if the LLM said it didn't have enough info — grounding signal
            insufficient    = 1 if "does not contain enough information" in answer.lower() else 0
            # Rough estimate: answer mentions at least one section/article number
            has_citation    = 1 if re.search(r'\b(section|article)\s+\d+', answer, re.I) else 0

            # ── Output metrics ────────────────────────────────────────────────
            self._tracker.log(
                llm_latency_sec       = llm_latency,
                total_latency_sec     = total_latency,
                context_chars         = context_chars,
                answer_length         = answer_length,
                insufficient_context  = insufficient,
                has_citation          = has_citation,
            )

        if self.cache:
            self.cache.set_answer(query, answer, domain=domain or "")

        return answer

    # ── Hybrid query (user upload + permanent DB) ─────────────────────────────

    def query_with_user_files(
        self,
        question:       str,
        user_documents: List[Document],
        embedding_model,
        top_k:          int = 5,
    ) -> Dict[str, Any]:

        logger.info("Hybrid query started")
        t_start = time.perf_counter()

        try:
            temp_results: List[Document] = []

            if user_documents:
                if hasattr(embedding_model, "encode"):
                    from AI_Lawyer.pipeline.stage03_embedding_creation import (
                        LocalSentenceTransformerEmbeddings as LEmbeddings,
                    )
                    wrapped            = LEmbeddings.__new__(LEmbeddings)
                    wrapped.model      = embedding_model
                    wrapped.model_name = str(embedding_model)
                    lc_embedding       = wrapped
                else:
                    lc_embedding = embedding_model

                from langchain_community.vectorstores import FAISS as FAISSStore
                temp_db      = FAISSStore.from_documents(user_documents, lc_embedding)
                temp_results = temp_db.similarity_search(self._expand_query(question), k=top_k)

            perm_results = self.retrieve_docs(question, top_k=top_k)

            for d in temp_results: d.metadata.setdefault("source_type", "user_upload")
            for d in perm_results: d.metadata.setdefault("source_type", "legal_db")

            combined = (temp_results + perm_results)[:top_k]
            context  = self.get_context(combined)
            response = (self.prompt_template | self.llm).invoke(
                {"question": question, "context": context}
            )

            total_latency = round(time.perf_counter() - t_start, 3)
            answer = response.content

            self._tracker.log(
                hybrid_total_latency_sec = total_latency,
                user_docs                = len(temp_results),
                db_docs                  = len(perm_results),
                answer_length            = len(answer),
                has_citation             = 1 if re.search(r'\b(section|article)\s+\d+', answer, re.I) else 0,
            )
            self._tracker.log_tags(query_type="hybrid")

            return {
                "success":               True,
                "answer":                answer,
                "sources": [
                    {
                        "text":        d.page_content,
                        "source_name": (d.metadata or {}).get("source_file", "Unknown"),
                        "score":       (d.metadata or {}).get("score", 0.0),
                        "source_type": (d.metadata or {}).get("source_type", "legal_db"),
                        "chunk_index": (d.metadata or {}).get("chunk_index", i),
                    }
                    for i, d in enumerate(combined)
                ],
                "source_count":          len(combined),
                "permanent_db_results":  len(perm_results),
                "user_upload_results":   len(temp_results),
            }

        except Exception as exc:
            logger.error("Hybrid query error: %s", exc)
            return {
                "success":              False,
                "answer":               "Query failed",
                "error":                str(exc),
                "sources":              [],
                "source_count":         0,
                "permanent_db_results": 0,
                "user_upload_results":  0,
            }

    def execute_query(self, question: str) -> str:
        return self.answer_query(question)