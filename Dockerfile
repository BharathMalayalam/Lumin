FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Torch build index. CPU by default; override for GPU training/inference, e.g.
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 .
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 --retries 10 --extra-index-url ${TORCH_INDEX_URL} -r requirements.txt

# Copy server, scripts, and web UI
COPY server.py download_mistral.py humanizer.html env.js ./

# Environment variables
ENV PORT=8000
ENV MISTRAL_MODEL_DIR=/app/mistral_models/7B-Instruct-v0.3

EXPOSE 8000

CMD ["python", "server.py"]
