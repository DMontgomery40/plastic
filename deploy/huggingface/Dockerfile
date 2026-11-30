FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY dashboard/package*.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

# GPU target (Google Cloud Run L4): CUDA PyTorch + pinned TTT-MLP 760M chat checkpoint in bf16.
# Build with: docker build --target gpu -f deploy/huggingface/Dockerfile .
FROM python:3.12-slim AS gpu
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash curl wget procps git git-lfs \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.14.0
COPY pyproject.toml README.md LICENSE ./
COPY plastic/ ./plastic/
RUN pip install --no-cache-dir '.[pretrained]'
COPY deploy/ ./deploy/
ARG PUBLIC_MODEL=ttt
ENV PUBLIC_MODEL=${PUBLIC_MODEL} PUBLIC_DTYPE=bfloat16 PUBLIC_SANDBOX=1
RUN python -m deploy.huggingface.pretrained --download /opt/public-model
COPY --from=frontend /build/dist ./dashboard/dist
RUN useradd --uid 1000 --create-home demo && chown -R demo:demo /app
USER demo
ENV PYTHONUNBUFFERED=1 PORT=8080 PUBLIC_CHECKPOINT=/opt/public-model
EXPOSE 8080
CMD ["python", "-m", "deploy.huggingface.app"]

# Default CPU target (Hugging Face Space cpu-basic): CPU-only PyTorch wheel prevents OOMKill (exit 137)
# and serves real fast-weight PlasticCore (lm_wikitext_l4) in Guarded mode with zero CUDA wheel bloat.
FROM python:3.12-slim AS cpu
WORKDIR /app
# Required by Hugging Face Dev Mode's SSH and editor processes.
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash curl wget procps git git-lfs \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
COPY pyproject.toml README.md LICENSE ./
COPY plastic/ ./plastic/
RUN pip install --no-cache-dir .
COPY deploy/ ./deploy/
ARG PUBLIC_MODEL=plastic
ENV PUBLIC_MODEL=${PUBLIC_MODEL} PUBLIC_SANDBOX=1
COPY text/ ./text/
COPY --from=frontend /build/dist ./dashboard/dist
RUN useradd --uid 1000 --create-home demo && chown -R demo:demo /app
USER demo
ENV PYTHONUNBUFFERED=1 PORT=7860 PUBLIC_CHECKPOINT=/opt/public-model
EXPOSE 7860
CMD ["python", "-m", "deploy.huggingface.app"]
