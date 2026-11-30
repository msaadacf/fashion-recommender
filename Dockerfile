# API image for Google Cloud Run. Small on purpose (no PyTorch) so it fits
# Artifact Registry's free 0.5 GB and cold-starts quickly.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src PORT=8080
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/

# Artifacts are downloaded from R2 at startup (ARTIFACTS_URI=s3://bucket/prefix).
EXPOSE 8080
CMD exec uvicorn fashionrec.serving.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 30
