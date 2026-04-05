"""
Cache management endpoints.
Allows inspecting and clearing the query/retrieval cache.
"""

from fastapi import APIRouter, HTTPException
from AI_Lawyer.utils.logging_setup import logger

router = APIRouter(prefix="/cache", tags=["cache"])


def _get_cache():
    """Get the cache from the active QueryComponent (if initialised)."""
    try:
        from AI_Lawyer.api.routes.query import _query_component
        if _query_component and hasattr(_query_component, "cache"):
            return _query_component.cache
        return None
    except Exception:
        return None


@router.get("/status")
async def cache_status():
    """
    Return cache backend type, size, and TTL settings.
    Also reports whether Redis is reachable when Redis backend is configured.
    """
    cache = _get_cache()
    if cache is None:
        return {
            "enabled": False,
            "reason": "QueryComponent not yet initialised or cache disabled.",
        }
    stats = cache.stats()
    if stats["backend"] == "redis":
        stats["redis_alive"] = cache.is_redis_alive()
    return stats


@router.post("/flush")
async def cache_flush():
    """
    Flush (clear) all cached queries and retrievals.
    Useful after re-ingesting documents so stale answers are not served.
    """
    cache = _get_cache()
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache not available.")
    try:
        cache.flush()
        return {"success": True, "message": "Cache flushed successfully."}
    except Exception as e:
        logger.error(f"Cache flush failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
