# =============================================================================
# Dockerfile — AI Lawyer Production Image
# Base: Python 3.11-slim  |  Model: BAAI/bge-base-en-v1.5
# =============================================================================
FROM python:3.11-slim

# Build args
ARG APP_DIR=/app
WORKDIR ${APP_DIR}

# System deps — tesseract for OCR, curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        curl \
        && rm -rf /var/lib/apt/lists/*

# Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application source
COPY src/      src/
COPY config/   config/
COPY main.py   .
COPY app.py    .
COPY api_server.py .
COPY setup.py  .

# Pre-download the embedding model so the container starts instantly
# (no internet needed at runtime on AWS)
RUN python -c "from sentence_transformers import SentenceTransformer; \
               SentenceTransformer('BAAI/bge-base-en-v1.5')"

# vector_db is mounted at runtime via docker-compose volume
# Do NOT bake FAISS indices into the image — they are environment-specific

# Non-root user for security
RUN useradd -m -u 1001 appuser \
    && chown -R appuser:appuser ${APP_DIR}
USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=15s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI
CMD ["python", "api_server.py"]
