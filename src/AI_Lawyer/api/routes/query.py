"""
Query / RAG endpoint — fixes:
  - Pass domain to answer_query so the correct vector context is used
  - Single retrieval call (was calling retrieve_docs twice)
  - config_manager passed to QueryComponent so MLflow + reranker are active
  - Clear error messages instead of silent "No relevant information found"
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import List
import time, tempfile, os

from AI_Lawyer.api.models.requests import QueryRequest
from AI_Lawyer.api.models.responses import QueryResponse, HybridQueryResponse, QueryResult
from AI_Lawyer.components.file_extractor import FileExtractor
from AI_Lawyer.components.user_upload_processor import UserUploadProcessor
from AI_Lawyer.components.query_component import QueryComponent
from AI_Lawyer.config.configuration import ConfigurationManager
from AI_Lawyer.utils.logging_setup import logger

router = APIRouter(prefix="/query", tags=["query"])

# ── Singletons ────────────────────────────────────────────────────────────────
_config_manager  = None
_embedding_model = None
_query_router    = None


def _get_shared():
    """Lazy-init shared resources (config, embedding model, router)."""
    global _config_manager, _embedding_model, _query_router

    if _config_manager is None:
        _config_manager = ConfigurationManager()
        logger.info("ConfigurationManager initialised")

    if _embedding_model is None:
        from AI_Lawyer.pipeline.stage03_embedding_creation import LocalSentenceTransformerEmbeddings
        emb_cfg = _config_manager.get_embeddings_config()
        _embedding_model = LocalSentenceTransformerEmbeddings(emb_cfg.model)
        logger.info("Embedding model loaded: %s", emb_cfg.model)

    if _query_router is None:
        from AI_Lawyer.components.query_router import QueryRouter
        _query_router = QueryRouter(_config_manager, _embedding_model)
        logger.info("QueryRouter initialised")

    return _config_manager, _embedding_model, _query_router


# ── Standard query ────────────────────────────────────────────────────────────

@router.post("/ask", response_model=QueryResponse)
async def ask_query(request: QueryRequest):
    t0 = time.time()
    try:
        logger.info("Query received: %s", request.query[:100])
        config_manager, embedding_model, query_router = _get_shared()

        # Route to domain and load the correct FAISS index
        domain, faiss_index, domain_config = query_router.route_query(request.query)
        logger.info("Routed to domain '%s'", domain)

        if faiss_index is None:
            raise HTTPException(status_code=503,
                detail=f"Vector index for domain '{domain}' is not available. "
                       "Please run the ingestion pipeline first (python main.py).")

        # Build a fresh QueryComponent per request — cheap, config-driven
        qc = QueryComponent(
            llm_config=config_manager.get_llm_config(),
            faiss_db=faiss_index,
            config_manager=config_manager,   # enables MLflow + reranker from config
        )

        # Answer query — pass domain so context stays domain-scoped
        answer = qc.answer_query(request.query, domain=domain)

        # Single retrieve call for source display
        docs = qc.retrieve_docs(request.query, top_k=request.top_k, domain=domain)

        results = [
            QueryResult(
                text=d.page_content[:500],
                source=d.metadata.get("source_file", "Unknown"),
                score=0.0,
                source_type="legal_db",
                metadata=d.metadata,
            )
            for d in docs
        ]

        return QueryResponse(
            success=True,
            message="Query processed successfully",
            query=request.query,
            answer=answer,
            results=results,
            result_count=len(results),
            processing_time_seconds=round(time.time() - t0, 3),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")


# ── Hybrid query ──────────────────────────────────────────────────────────────

@router.post("/hybrid", response_model=HybridQueryResponse)
async def hybrid_query(
    query: str = Form(...),
    files: List[UploadFile] = File(default=[]),
    top_k: int = Form(5),
):
    t0 = time.time()
    try:
        config_manager, embedding_model, query_router = _get_shared()

        domain, faiss_index, _ = query_router.route_query(query)

        if faiss_index is None:
            raise HTTPException(status_code=503,
                detail=f"Vector index for domain '{domain}' is not available.")

        qc = QueryComponent(
            llm_config=config_manager.get_llm_config(),
            faiss_db=faiss_index,
            config_manager=config_manager,
        )

        # Process uploaded files
        user_documents = []
        if files:
            file_extractor = FileExtractor(config_manager.get_file_extractor_config())
            files_dict = {}
            for uf in files:
                content = await uf.read()
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uf.filename)[1]) as tmp:
                    tmp.write(content)
                    tmp_path = tmp.name
                try:
                    text = file_extractor.extract_from_file(tmp_path)
                    if text and text.strip():
                        files_dict[uf.filename] = text
                finally:
                    os.remove(tmp_path)

            if files_dict:
                up = UserUploadProcessor(config_manager.get_user_upload_processor_config())
                user_documents = up.process_uploaded_files(files_dict)

        result = qc.query_with_user_files(
            question=query,
            user_documents=user_documents,
            top_k=top_k,
            embedding_model=embedding_model,
        )

        results = [
            QueryResult(
                text=s["text"],
                source=s["source_name"],
                score=s["score"],
                source_type=s["source_type"],
                metadata={"chunk_index": s.get("chunk_index", 0)},
            )
            for s in result.get("sources", [])
        ]

        return HybridQueryResponse(
            success=result.get("success", False),
            message="Hybrid query processed successfully",
            query=query,
            answer=result.get("answer", ""),
            results=results,
            result_count=result.get("source_count", 0),
            permanent_db_results=result.get("permanent_db_results", 0),
            user_upload_results=result.get("user_upload_results", 0),
            processing_time_seconds=round(time.time() - t0, 3),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Hybrid query failed")
        raise HTTPException(status_code=500, detail=f"Hybrid query failed: {exc}")


# ── Status ────────────────────────────────────────────────────────────────────

@router.get("/status")
async def query_status():
    try:
        config_manager, _, query_router = _get_shared()
        available = query_router.get_all_available_domains()
        return {
            "operational": len(available) > 0,
            "embedding_model": config_manager.get_embeddings_config().model,
            "llm_model": config_manager.get_llm_config().model,
            "available_domains": available,
            "total_domains": len(available),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
