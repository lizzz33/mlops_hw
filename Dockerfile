# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt .
# список полный (с транзитивными пинами) -> --no-deps, иначе tokenizers
# притащит huggingface-hub, который сервису не нужен
RUN pip install --no-deps -r requirements.txt

FROM python:3.12-slim

LABEL org.opencontainers.image.title="mlops-sentiment-grpc" \
      org.opencontainers.image.description="Инференс-сервис сентимента русского текста (KServe Open Inference Protocol, gRPC)"

RUN useradd --create-home svc

COPY --from=builder /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER svc
WORKDIR /app
COPY service/ service/
COPY models/ models/

EXPOSE 8081

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-m", "service.healthcheck"]

CMD ["python", "-m", "service.server"]
