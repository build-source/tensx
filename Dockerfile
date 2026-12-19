# Multi-stage Dockerfile para o motor nativo TensX (Rust + CUDA C++, zero Python/PyTorch)
FROM rust:1.83-slim-bookworm AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config && rm -rf /var/lib/apt/lists/*
COPY engine/ /build/engine/
WORKDIR /build/engine
RUN cargo build --release --bin tensx

FROM nvidia/cuda:12.6.0-runtime-ubuntu22.04
LABEL org.opencontainers.image.title="TensX Native Rust+CUDA Engine"
LABEL org.opencontainers.image.description="BF16 lossless WXE1 inference server (Ollama + OpenAI + MCP + Vision)"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cuda-nvrtc-12-6 libcublas-12-6 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/engine/target/release/tensx /usr/local/bin/tensx
EXPOSE 11434

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://127.0.0.1:11434/health || exit 1

ENTRYPOINT ["/usr/local/bin/tensx"]
CMD ["serve", "--models-dir", "/models", "--host", "0.0.0.0", "--port", "11434", "--max-seq", "4096", "--expert-cache", "1220", "--prewarm", "--spec-k", "1"]
