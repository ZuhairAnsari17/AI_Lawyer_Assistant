"""
stage03_embedding_creation.py
==============================
Handles embedding creation and vector store management.
Supports two backends controlled by config.yaml → vector_db.provider:

  provider: faiss   → local FAISS index (dev / offline)
  provider: qdrant  → Qdrant collection (production)

The same LocalSentenceTransformerEmbeddings class is used for both.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document

from AI_Lawyer.entity.config_entity import EmbeddingConfig
from AI_Lawyer.utils.logging_setup import logger

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
except ImportError:
    SentenceTransformer = None


# =============================================================================
# Embeddings wrapper — shared by FAISS and Qdrant paths
# =============================================================================

class LocalSentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible wrapper around sentence-transformers."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        if SentenceTransformer is None:
            raise ImportError("pip install sentence-transformers")
        self.model_name = model_name
        logger.info("Initializing local SentenceTransformer model: %s", model_name)
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            if embeddings.ndim == 1:
                embeddings = np.expand_dims(embeddings, 0)
            return [emb.tolist() for emb in embeddings]
        except Exception as exc:
            logger.error("embed_documents error: %s", exc)
            raise

    def embed_query(self, text: str) -> List[float]:
        try:
            return self.model.encode(text, convert_to_numpy=True).tolist()
        except Exception as exc:
            logger.error("embed_query error: %s", exc)
            raise


def validate_index_dimension(embedding_model, expected_dim: int) -> bool:
    """Check that the model output dimension matches config."""
    test_emb = embedding_model.embed_query("test")
    actual = len(test_emb)
    if actual != expected_dim:
        logger.warning(
            "Dimension mismatch: model=%d config=%d — update config.yaml embeddings.dimension",
            actual, expected_dim,
        )
        return False
    return True


# =============================================================================
# FAISS backend
# =============================================================================

def _create_faiss(text_chunks: List[Document],
                  embedding_model: LocalSentenceTransformerEmbeddings,
                  db_path: Path):
    from langchain_community.vectorstores import FAISS
    logger.info("Creating FAISS index at %s", db_path)
    faiss_db = FAISS.from_documents(text_chunks, embedding_model)
    db_path.mkdir(parents=True, exist_ok=True)
    faiss_db.save_local(str(db_path))
    logger.info("FAISS saved: %s (%d vectors)", db_path, faiss_db.index.ntotal)
    return faiss_db


def _load_faiss(embedding_model: LocalSentenceTransformerEmbeddings,
                db_path: Path):
    from langchain_community.vectorstores import FAISS
    if not (db_path / "index.faiss").exists():
        raise FileNotFoundError(f"FAISS index not found at {db_path}")
    return FAISS.load_local(
        str(db_path), embedding_model,
        allow_dangerous_deserialization=True,
    )


# =============================================================================
# Qdrant backend
# =============================================================================

def _create_qdrant(text_chunks: List[Document],
                   embedding_model: LocalSentenceTransformerEmbeddings,
                   collection_name: str,
                   host: str = "localhost",
                   port: int = 6333,
                   dimension: int = 768):
    """
    Create (or recreate) a Qdrant collection and upsert all chunks.
    Each chunk's metadata is stored as Qdrant payload for filtering.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct,
    )
    import uuid

    client = QdrantClient(host=host, port=port)

    # Recreate collection — idempotent for rebuilds
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    logger.info("Qdrant collection '%s' created (dim=%d)", collection_name, dimension)

    # Batch upsert
    batch_size = 64
    points = []
    for i, doc in enumerate(text_chunks):
        vector = embedding_model.embed_query(doc.page_content)
        payload = {
            "page_content": doc.page_content,
            "domain":       doc.metadata.get("domain", collection_name),
            "source_file":  doc.metadata.get("source_file", ""),
            "chunk_index":  doc.metadata.get("chunk_index", i),
            "page_number":  doc.metadata.get("page_number", ""),
            "strategy":     doc.metadata.get("chunking_strategy", ""),
        }
        points.append(PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload))

        if len(points) >= batch_size:
            client.upsert(collection_name=collection_name, points=points)
            logger.info("Upserted batch — total so far: %d", i + 1)
            points = []

    if points:
        client.upsert(collection_name=collection_name, points=points)

    total = client.count(collection_name).count
    logger.info("Qdrant '%s': %d vectors stored", collection_name, total)
    return client


def _load_qdrant(collection_name: str,
                 host: str = "localhost",
                 port: int = 6333):
    """Return a LangChain-compatible QdrantVectorStore for retrieval."""
    from langchain_community.vectorstores import Qdrant
    from qdrant_client import QdrantClient

    client = QdrantClient(host=host, port=port)
    # Verify collection exists
    collections = [c.name for c in client.get_collections().collections]
    if collection_name not in collections:
        raise FileNotFoundError(
            f"Qdrant collection '{collection_name}' not found. "
            "Run 'python main.py' to rebuild."
        )
    return client   # QueryRouter will wrap in LangChain Qdrant store


# =============================================================================
# EmbeddingCreator — unified entry point used by main.py
# =============================================================================

class EmbeddingCreator:
    """
    Creates or loads a vector store for a single legal domain.
    Backend selected by config.yaml → vector_db.provider (faiss | qdrant).
    """

    def __init__(self, config: EmbeddingConfig, domain: str = None,
                 config_manager=None):
        self.config         = config
        self.model_name     = config.model or "BAAI/bge-base-en-v1.5"
        self.domain         = domain
        self.config_manager = config_manager

        # FAISS path
        base_path = Path(config.vector_store_path)
        if domain and config_manager:
            self.db_path = config_manager.get_domain_vector_db_path(domain)
        elif domain:
            self.db_path = base_path / domain
        else:
            self.db_path = base_path

        # Qdrant settings
        self._provider  = "faiss"
        self._qdrant_host = "localhost"
        self._qdrant_port = 6333
        self._dimension   = 768

        if config_manager:
            try:
                vdb = config_manager.get_vector_db_config()
                self._provider    = getattr(vdb, "provider", "faiss")
                self._qdrant_host = getattr(vdb, "qdrant_host", "localhost")
                self._qdrant_port = getattr(vdb, "qdrant_port", 6333)
            except Exception:
                pass
            try:
                emb_cfg = config_manager.get_embeddings_config()
                self._dimension = getattr(emb_cfg, "dimension", 768)
            except Exception:
                pass

        logger.info(
            "EmbeddingCreator | domain=%s | provider=%s | path=%s",
            domain, self._provider, self.db_path,
        )

    def get_embedding_model(self) -> LocalSentenceTransformerEmbeddings:
        logger.info("Initializing embedding model: %s", self.model_name)
        return LocalSentenceTransformerEmbeddings(self.model_name)

    def create_vector_store(self, text_chunks: List[Document]):
        """Build and persist the vector store. Returns the store object."""
        embedding_model = self.get_embedding_model()

        if self._provider == "qdrant":
            return _create_qdrant(
                text_chunks, embedding_model,
                collection_name=self.domain or "default",
                host=self._qdrant_host,
                port=self._qdrant_port,
                dimension=self._dimension,
            )
        else:
            return _create_faiss(text_chunks, embedding_model, self.db_path)

    def main(self, text_chunks: List[Document]):
        return self.create_vector_store(text_chunks)
