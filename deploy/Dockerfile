# Build from the repository root:  docker build -f deploy/Dockerfile -t isl .
FROM node:24-slim AS web
WORKDIR /app
COPY frontend/package*.json frontend/
RUN cd frontend && npm ci
COPY frontend frontend
COPY contracts contracts
RUN cd frontend && NEXT_TELEMETRY_DISABLED=1 npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU wheel by default. For a GPU host: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY pyproject.toml .env.example ./
COPY config config
COPY ml ml
COPY backend backend
RUN pip install --no-cache-dir -e .
COPY scripts scripts
COPY --from=web /app/frontend/out frontend/out
RUN python scripts/setup.py && rm -f .env
# Put a trained model at models/current (bake it in or mount a volume).
ENV ISL_HOST=0.0.0.0 ISL_PORT=8000 ISL_ENABLE_RECORDING=0
RUN useradd -m app && mkdir -p data models/current && chown -R app data models
USER app
EXPOSE 8000
CMD ["python", "-m", "islserver"]
