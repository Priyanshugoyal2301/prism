FROM python:3.11-slim

LABEL description="prism — streaming live RAG with cited answers from your own documents"

# Non-root user for security
RUN groupadd -r raguser && useradd -r -g raguser raguser

WORKDIR /app

# curl for the health check only; no compiler needed for slim deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Slim BM25-only dependencies for free-tier hosting (512 MB RAM).
# Dense retrieval (BGE-small + FAISS) is optional: install
# requirements.lock instead on a host with >512 MB and the engine
# enables it automatically; without it, BM25-only fallback applies.
# Production image: docker build --build-arg REQUIREMENTS=requirements-prod.txt .
# (adds pgvector/redis/gunicorn + dense stack; needs >=2 GiB RAM)
ARG REQUIREMENTS=requirements-deploy.txt
COPY requirements-deploy.txt requirements.lock requirements-prod.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS}

# Copy application code
COPY app/ ./app/
COPY frontend/ ./frontend/
COPY bench/ ./bench/
COPY data/ ./data/
COPY .env.example ./

# Create directories
RUN mkdir -p data/corpus logs && \
    chown -R raguser:raguser /app

USER raguser

# Hosting platforms (Render etc.) inject $PORT; default 8000 locally.
# X-Forwarded-* is trusted only from loopback by default, so clients
# cannot rotate X-Forwarded-For to bypass per-IP rate limits. Behind a
# proxy you control (e.g. Render's edge), set TRUST_PROXY=true (app
# rate-limit identity) and FORWARDED_ALLOW_IPS=* (uvicorn peer rewrite).
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f "http://localhost:${PORT}/health" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WORKERS:-1} --timeout-graceful-shutdown ${SHUTDOWN_TIMEOUT_S:-25} --proxy-headers --forwarded-allow-ips=${FORWARDED_ALLOW_IPS:-127.0.0.1} --ws-ping-interval 20 --ws-ping-timeout 20"]
