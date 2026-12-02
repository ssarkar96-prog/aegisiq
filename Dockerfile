FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface AEGIS_DATA_DIR=/app/data

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image small
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY aegisiq ./aegisiq
COPY data_raw ./data_raw
COPY tests ./tests
COPY pyproject.toml README.md ./

# Pre-download the embedding model and build the IPL knowledge base at build time
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" \
 && python -m aegisiq.data.seed

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "aegisiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
