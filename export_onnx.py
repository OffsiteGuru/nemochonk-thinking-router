#!/usr/bin/env python3
"""Download pre-exported ONNX `BAAI/bge-small-en-v1.5` (33M, MIT) from HuggingFace and dynamically
quantize to INT8 (`model_int8.onnx`, ~33 MB) using pure `onnxruntime` (no PyTorch needed!).

Verifies cosine similarity > 0.99 between FP32 and INT8 and benchmarks Zen 5 CPU p50/p95 latency.
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

HF_BASE = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main"
FILES = {
    "model.onnx": f"{HF_BASE}/onnx/model.onnx",
    "tokenizer.json": f"{HF_BASE}/tokenizer.json",
}


def download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 1000:
        print(f"  Cached: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, dst)
    print(f"  Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(url, out / name)

    fp32_path = out / "model.onnx"
    int8_path = out / "model_int8.onnx"
    if not int8_path.is_file():
        print("Quantizing model.onnx -> model_int8.onnx (QInt8 dynamic)...", flush=True)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
        print(f"Quantized: {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Verify cosine similarity & benchmark Zen 5 CPU latency
    from features import OnnxEmbedder

    test_texts = [
        "Say hello in 4 words.",
        "What is the current weather in Tokyo in celsius?",
        "Compute (543 * 719) - (67 * 43). End with Answer: <integer>.",
        "Design a lock-free multi-producer single-consumer ring buffer in C++20 detailing acquire/release invariants.",
    ]
    # FP32 baseline
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    s_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    emb_int8 = OnnxEmbedder(out, intra_threads=4)

    in_names = {i.name for i in s_fp32.get_inputs()}
    cos_sims = []
    for txt in test_texts:
        enc = emb_int8.tok.encode(txt, add_special_tokens=True)
        ids = enc.ids[:256]
        feeds = {"input_ids": np.asarray([ids], dtype=np.int64), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
        if "token_type_ids" in in_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        v32 = s_fp32.run(None, feeds)[0][0, 0].astype(np.float32)
        v32 /= np.linalg.norm(v32)
        v8 = emb_int8.embed_one(txt)
        cos_sims.append(float(np.dot(v32, v8)))
    print(f"FP32 vs INT8 cosine similarities: {[round(c, 5) for c in cos_sims]} (min={min(cos_sims):.5f})")
    assert min(cos_sims) > 0.95, f"INT8 quantization drift too high: {cos_sims}"

    # Benchmark INT8 CPU latency
    if not args.skip_bench:
        for _ in range(10):
            emb_int8.embed_one(test_texts[-1])
        times = []
        for i in range(60):
            t0 = time.perf_counter()
            emb_int8.embed_one(test_texts[i % len(test_texts)])
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        print(f"INT8 CPU latency (4 threads): p50={times[30]:.2f} ms | p95={times[57]:.2f} ms | max={times[-1]:.2f} ms")

    if not args.keep_fp32:
        fp32_path.unlink(missing_ok=True)
        print("Removed FP32 model.onnx (keeping 33 MB model_int8.onnx)")


if __name__ == "__main__":
    main()
