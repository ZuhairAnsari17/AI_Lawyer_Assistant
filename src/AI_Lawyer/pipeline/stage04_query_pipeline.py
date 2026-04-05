"""
stage04_query_pipeline.py — Enhanced Query Pipeline with MLflow Tracking
=========================================================================
Wraps QueryComponent.answer_query() and logs run metadata to MLflow.
The tracker inside QueryComponent handles per-query metrics; this module
adds pipeline-level metadata (stage name, config snapshot, etc.).
"""

from __future__ import annotations

import time
from typing import Optional

from AI_Lawyer.config.configuration import ConfigurationManager
from AI_Lawyer.components.query_component import QueryComponent
from AI_Lawyer.utils.logging_setup import logger
from langchain_community.vectorstores import FAISS

STAGE_NAME = "Stage 04 — Query Pipeline"


def start_query_pipeline(
    question: str,
    faiss_db,
    domain: Optional[str] = None,
    config_manager: Optional[ConfigurationManager] = None,
) -> str:
    """
    Run a single query through the enhanced query pipeline.

    Args:
        question:       User's natural-language question.
        faiss_db:       Pre-loaded FAISS index (from QueryRouter or Stage 03).
        domain:         Optional domain name to restrict retrieval.
        config_manager: Shared ConfigurationManager instance (avoids re-loading).

    Returns:
        Answer string from the model.
    """
    try:
        logger.info(f"===== {STAGE_NAME} START =====")
        t_start = time.perf_counter()

        if config_manager is None:
            config_manager = ConfigurationManager()

        llm_config = config_manager.get_llm_config()

        # QueryComponent initialises its own _MLflowTracker internally
        query_component = QueryComponent(
            llm_config=llm_config,
            faiss_db=faiss_db,
            config_manager=config_manager,
        )

        response = query_component.answer_query(question, domain=domain)

        elapsed = round(time.perf_counter() - t_start, 3)
        logger.info(f"===== {STAGE_NAME} DONE in {elapsed}s =====")
        return response

    except Exception as e:
        logger.exception(f"{STAGE_NAME} failed: {e}")
        raise
