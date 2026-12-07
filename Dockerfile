# syntax=docker/dockerfile:1

FROM node:22-alpine AS web-builder
WORKDIR /repo
COPY claims.yaml ./claims.yaml
COPY web/package.json web/package-lock.json ./web/
RUN npm --prefix web ci
COPY web ./web
RUN npm --prefix web run build

FROM python:3.11-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY engine ./engine
COPY scripts ./scripts
COPY contracts ./contracts
COPY results ./results
COPY docs ./docs
COPY claims.yaml ./claims.yaml
COPY --from=web-builder /repo/web/dist ./web/dist

RUN uv pip install --system --no-cache .

ENV DEMO_OFFLINE=1
ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
