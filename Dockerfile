# Explainable BAF fraud-detection app: production image
# Build:  docker build -t baf-fraud-xai .
# Run:    docker run -p 8501:8501 baf-fraud-xai      (or use docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # writable caches for the non-root user (matplotlib fonts, numba JIT used by shap)
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# libgomp1: OpenMP runtime required by xgboost / lightgbm wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# dependencies first (cached layer while only code/artifacts change)
COPY requirements.txt .
RUN pip install -r requirements.txt

# application code + trained artifacts (no dataset, no training code: the app never retrains)
COPY .streamlit ./.streamlit
COPY src ./src
COPY app ./app
COPY artifacts ./artifacts

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
