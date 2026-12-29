# Stage 1: Download BAAI/bge-small-en-v1.5 ONNX (MIT) and quantize to INT8 (~33 MB)
FROM python:3.12-slim AS model-builder

WORKDIR /build
RUN pip install --no-cache-dir \
    onnxruntime==1.21.0 \
    onnx \
    tokenizers \
    numpy

COPY features.py export_onnx.py /build/
RUN python3 /build/export_onnx.py --out-dir /model --skip-bench

# Stage 2: Slim CPU-only runtime (~130 MiB RAM, 0 GPU VRAM, 0 NPU)
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="nemochonk-thinking-router"
LABEL org.opencontainers.image.description="CPU-only dynamic thinking level classifier and OpenAI/Halogen router for NemoChonk"
LABEL org.opencontainers.image.source="https://github.com/OffsiteGuru/nemochonk-thinking-router"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app
RUN pip install --no-cache-dir \
    onnxruntime==1.21.0 \
    tokenizers \
    numpy \
    fastapi \
    uvicorn \
    httpx

COPY --from=model-builder /model /app/model
COPY data/router_head.json data/labeled_train.jsonl data/labeled_eval.jsonl /app/seed_data/
COPY features.py refit_router.py server.py nightly_audit.py /app/

RUN mkdir -p /app/data /app/logs

EXPOSE 11436
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:11436/health', timeout=3)" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "11436", "--log-level", "warning"]
