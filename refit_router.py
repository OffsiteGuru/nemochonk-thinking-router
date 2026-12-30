#!/usr/bin/env python3
"""Continuous-learning trainer & atomic hot-reload promoter for the NemoChonk thinking router.

Combines:
  1. Seed empirical dataset (`data/labeled_train.jsonl`)
  2. Real-world logged decisions (`logs/decisions.jsonl`) via implicit feedback signals:
       - Identical prompt re-sent within 60s (regenerate/retry) -> escalate +1 tier
       - Explicit correction follow-up ("no, that's wrong", "try again") -> escalate prior turn +1
       - Tool/JSON parse error or truncated thinking -> escalate +1
       - Over-thought (`low`/`high` with < 35 think tokens & short answer) -> downshift -1
  3. Optional nightly shadow-audit labels (`data/audit_labels.jsonl`)
  4. Optional manual overrides (`data/overrides.jsonl`, 3.0x weight)

Trains L2-regularized multinomial logistic regression in pure NumPy (~1s on CPU, 0 GPU),
validates against held-out `data/labeled_eval.jsonl`, and atomically swaps `router_head.json`
only if validation meets the safety gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from features import (
    STRUCTURAL_DIM,
    TIER_NAMES,
    OnnxEmbedder,
    RouterHead,
    extract_structural,
    get_latest_user_text,
    stage0_fastpath,
)

_CORRECTION_RE = re.compile(
    r"^\s*(no[,!.\s]|wrong|incorrect|that'?s wrong|try again|actually[, ]|wait[, ]|check again)",
    re.IGNORECASE,
)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_or_embed(texts: List[str], embedder: OnnxEmbedder, cache_path: Path) -> np.ndarray:
    cache: Dict[str, np.ndarray] = {}
    if cache_path.is_file():
        npz = np.load(cache_path)
        for k in npz.files:
            cache[k] = npz[k]
    missing_idx = []
    hashes = [_text_hash(t) for t in texts]
    for i, h in enumerate(hashes):
        if h not in cache:
            missing_idx.append(i)
    if missing_idx:
        print(f"  Embedding {len(missing_idx)} uncached prompts on CPU...", flush=True)
        for i in missing_idx:
            cache[hashes[i]] = embedder.embed_one(texts[i])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **cache)
    return np.stack([cache[h] for h in hashes], axis=0).astype(np.float32)


def extract_live_feedback(log_path: Path, exclude_hashes: set[str] | None = None) -> List[Dict[str, Any]]:
    """Derive weak real-world training labels from logged `:auto` traffic."""
    if not log_path.is_file():
        return []
    excluded = exclude_hashes or set()
    recs = []
    for line in log_path.read_text().splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    derived: List[Dict[str, Any]] = []
    for i, r in enumerate(recs):
        prompt_text = r.get("user_text") or ""
        if not prompt_text or r.get("tier") is None:
            continue
        if _text_hash(prompt_text.strip()) in excluded:
            continue
        tier = int(r["tier"])
        new_tier = None
        weight = 0.0
        why = ""

        # Signal 1: Explicit retry / regenerate (flagged by server within 60s)
        if r.get("is_retry"):
            new_tier = min(3, tier + 1)
            weight = 1.5
            why = "live_retry"
        # Signal 2: Truncated inside thinking or empty length-exhausted response
        elif r.get("finish_reason") == "length" and (
            int(r.get("think_chars") or 0) > 200
            or (int(r.get("content_chars") or 0) == 0 and not r.get("tool_calls_seen"))
        ):
            new_tier = min(3, tier + 1)
            weight = 1.2
            why = "live_think_trunc"
        # Signal 3: Next logged turn in same session is an immediate correction
        elif i + 1 < len(recs) and recs[i + 1].get("conv_id") == r.get("conv_id"):
            nxt_txt = recs[i + 1].get("user_text") or ""
            if _CORRECTION_RE.match(nxt_txt):
                new_tier = min(3, tier + 1)
                weight = 1.5
                why = "live_correction"
        # Signal 4: Over-thinking waste (low/high used tiny thinking & short actual output)
        elif (
            tier >= 2
            and int(r.get("think_chars") or 0) < 120
            and (
                (0 < int(r.get("comp_toks") or 0) < 80)
                or (0 < int(r.get("content_chars") or 0) < 280 and not r.get("tool_calls_seen"))
            )
        ):
            new_tier = max(0, tier - 1)
            weight = 0.8
            why = "live_overthink"

        if new_tier is not None and new_tier != tier:
            derived.append({
                "messages": [{"role": "user", "content": prompt_text}],
                "tools": [{"type": "function"}] * int(r.get("n_tools") or 0) if r.get("n_tools") else None,
                "tier": new_tier,
                "weight": weight,
                "source": why,
            })
    return derived


def fit_multinomial_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    num_classes: int = 4,
    l2: float = 0.8,
    steps: int = 500,
    lr: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Adam optimizer for weighted L2-regularized multinomial logistic regression.
    Deterministic, convex, converges to global optimum in ~0.4s for N=500..10000."""
    N, D = X.shape
    W = np.zeros((num_classes, D), dtype=np.float64)
    b = np.zeros((num_classes,), dtype=np.float64)
    Y_oh = np.zeros((N, num_classes), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0
    sw = (sample_w / np.sum(sample_w)).astype(np.float64)  # normalized weights

    X64 = X.astype(np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        logits = X64 @ W.T + b[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=1, keepdims=True)
        diff = (P - Y_oh) * sw[:, None]  # [N, C]
        gW = diff.T @ X64 + (l2 / N) * W
        gb = np.sum(diff, axis=0)

        mW = beta1 * mW + (1 - beta1) * gW
        vW = beta2 * vW + (1 - beta2) * (gW * gW)
        mb = beta1 * mb + (1 - beta1) * gb
        vb = beta2 * vb + (1 - beta2) * (gb * gb)
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t
        step_lr = lr * (0.5 * (1.0 + np.cos(np.pi * t / steps)))
        W -= step_lr * (mW / bc1) / (np.sqrt(vW / bc2) + eps)
        b -= step_lr * (mb / bc1) / (np.sqrt(vb / bc2) + eps)

    return W.astype(np.float32), b.astype(np.float32)


def build_feature_matrix(
    records: List[dict],
    embedder: OnnxEmbedder,
    cache_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    texts = [get_latest_user_text(r["messages"]) for r in records]
    embs = load_or_embed(texts, embedder, cache_path)
    structs = np.stack([extract_structural(r["messages"], r.get("tools")) for r in records], axis=0)
    ys = np.array([int(r["tier"]) for r in records], dtype=np.int64)
    ws = np.array([float(r.get("weight", 1.0)) for r in records], dtype=np.float32)
    return embs, structs, ys, ws


def evaluate_head(
    head: RouterHead,
    records: List[dict],
    embs: np.ndarray,
    structs: np.ndarray,
    ys: np.ndarray,
) -> Dict[str, float]:
    preds = []
    for i, r in enumerate(records):
        exact, floor, _ = stage0_fastpath(r["messages"], r.get("tools"))
        if exact is not None:
            p = exact
        else:
            probs = head.predict_probs(embs[i], structs[i])
            p = head.choose_tier(probs, min_floor=floor)
        preds.append(p)
    preds_arr = np.array(preds, dtype=np.int64)
    exact_acc = float(np.mean(preds_arr == ys))
    safe_rate = float(np.mean(preds_arr >= ys))  # never under-thought!
    severe_under = float(np.mean((ys >= 2) & (preds_arr == 0)))
    within1 = float(np.mean(np.abs(preds_arr - ys) <= 1))
    dist = Counter(TIER_NAMES[p] for p in preds)
    return {
        "exact_acc": exact_acc,
        "safe_rate": safe_rate,
        "within1": within1,
        "severe_under": severe_under,
        "pred_dist": dict(dist),
        "preds": preds,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ROUTER_MODEL_DIR", "/app/model")))
    ap.add_argument("--data-dir", type=Path, default=Path("/app/data"))
    ap.add_argument("--log-path", type=Path, default=Path(os.environ.get("ROUTER_LOG_PATH", "/app/logs/decisions.jsonl")))
    ap.add_argument("--out-head", type=Path, default=Path(os.environ.get("ROUTER_HEAD_PATH", "/app/data/router_head.json")))
    ap.add_argument("--l2", type=float, default=1.2)
    ap.add_argument("--force", action="store_true", help="Promote even if replacing no prior head")
    args = ap.parse_args()

    t0 = time.perf_counter()
    embedder = OnnxEmbedder(args.model_dir, intra_threads=4)
    cache_path = args.data_dir / "embed_cache.npz"

    # 1. Load seed train + eval
    train_recs = [json.loads(l) for l in (args.data_dir / "labeled_train.jsonl").read_text().splitlines() if l.strip()]
    eval_recs = [json.loads(l) for l in (args.data_dir / "labeled_eval.jsonl").read_text().splitlines() if l.strip()]
    eval_hashes = {_text_hash(get_latest_user_text(r["messages"]).strip()) for r in eval_recs}
    for r in train_recs:
        r.setdefault("weight", 1.0)

    # 2. Merge optional nightly audit labels, live feedback, and manual overrides
    audit_path = args.data_dir / "audit_labels.jsonl"
    if audit_path.is_file():
        audit_recs = [
            r for r in (json.loads(l) for l in audit_path.read_text().splitlines() if l.strip())
            if _text_hash(get_latest_user_text(r["messages"]).strip()) not in eval_hashes
        ]
        for r in audit_recs:
            r.setdefault("weight", 1.5)
        train_recs.extend(audit_recs)
        print(f"Loaded {len(audit_recs)} nightly audit labels")

    if args.log_path:
        live_recs = extract_live_feedback(args.log_path, exclude_hashes=eval_hashes)
        if live_recs:
            train_recs.extend(live_recs)
            print(f"Extracted {len(live_recs)} implicit real-world feedback samples from {args.log_path}")

    fb_path = args.data_dir / "feedback.jsonl"
    if fb_path.is_file():
        fb_recs: List[Dict[str, Any]] = []
        for ln in fb_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if "messages" not in r and r.get("user_text"):
                r["messages"] = [{"role": "user", "content": str(r["user_text"])}]
            if "messages" not in r or r.get("tier") is None:
                continue
            if _text_hash(get_latest_user_text(r["messages"]).strip()) in eval_hashes:
                continue
            if "tools" not in r and int(r.get("n_tools") or 0) > 0:
                r["tools"] = [{"type": "function"}] * int(r["n_tools"])
            w = float(r.get("weight", 1.8))
            r["weight"] = min(3.0, max(0.5, w))
            fb_recs.append(r)
        if fb_recs:
            train_recs.extend(fb_recs)
            print(f"Loaded {len(fb_recs)} explicit API feedback samples from {fb_path}")

    ov_path = args.data_dir / "overrides.jsonl"
    if ov_path.is_file():
        ov_recs = [json.loads(l) for l in ov_path.read_text().splitlines() if l.strip()]
        for r in ov_recs:
            if "messages" not in r and "user_text" in r:
                r["messages"] = [{"role": "user", "content": r["user_text"]}]
            r.setdefault("weight", 3.0)
        train_recs.extend(ov_recs)
        print(f"Loaded {len(ov_recs)} manual overrides (3x weight)")

    print(f"Training set: n={len(train_recs)} | tier counts={dict(Counter(TIER_NAMES[int(r['tier'])] for r in train_recs))}")
    print(f"Held-out eval: n={len(eval_recs)} | tier counts={dict(Counter(TIER_NAMES[int(r['tier'])] for r in eval_recs))}")

    tr_emb, tr_str, tr_y, tr_w = build_feature_matrix(train_recs, embedder, cache_path)
    ev_emb, ev_str, ev_y, _ = build_feature_matrix(eval_recs, embedder, cache_path)

    # Class-balanced mild reweighting (sqrt inverse frequency) so rare tiers (minimal/high) stay sharp!
    cls_counts = np.bincount(tr_y, minlength=4).astype(np.float32)
    cls_bal = np.where(cls_counts > 0, np.sqrt(len(tr_y) / (4.0 * np.maximum(cls_counts, 1.0))), 1.0)
    fit_w = tr_w * cls_bal[tr_y]

    feat_mean = tr_str.mean(axis=0)
    feat_std = np.maximum(tr_str.std(axis=0), 1e-4)
    X_tr = np.concatenate([tr_emb, np.clip((tr_str - feat_mean) / feat_std, -4.0, 4.0)], axis=1)

    W, b = fit_multinomial_logistic(X_tr, tr_y, fit_w, num_classes=4, l2=args.l2, steps=500, lr=0.08)

    # Evaluate candidate head on held-out eval split
    tmp_path = args.out_head.with_suffix(".tmp.json")
    version = f"v{int(time.time())}"
    doc = {
        "version": version,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_train": len(train_recs),
        "W": W.tolist(),
        "b": b.tolist(),
        "feat_mean": feat_mean.tolist(),
        "feat_std": feat_std.tolist(),
    }
    args.out_head.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text(json.dumps(doc))

    cand_head = RouterHead(tmp_path)
    cand_m = evaluate_head(cand_head, eval_recs, ev_emb, ev_str, ev_y)
    # Composite quality score: value exact tier + safety against severe under-thinking
    cand_score = cand_m["exact_acc"] + 0.5 * cand_m["safe_rate"] - 2.0 * cand_m["severe_under"]
    print(
        f"\nCandidate head ({version}, fit in {time.perf_counter()-t0:.2f}s):\n"
        f"  Held-out exact_acc   = {100*cand_m['exact_acc']:.1f}%\n"
        f"  Held-out safe_rate   = {100*cand_m['safe_rate']:.1f}% (pred >= true)\n"
        f"  Held-out within-1    = {100*cand_m['within1']:.1f}%\n"
        f"  Severe under-think   = {100*cand_m['severe_under']:.1f}% (true>=2 routed to none)\n"
        f"  Predicted tier dist  = {cand_m['pred_dist']}\n"
        f"  Composite score      = {cand_score:.4f}"
    )

    # Confusion matrix by category
    by_cat: Dict[str, Counter] = {}
    for r, p in zip(eval_recs, cand_m["preds"]):
        by_cat.setdefault(r["category"], Counter())[TIER_NAMES[p]] += 1
    print("  Predicted tiers by held-out category:")
    for cat in sorted(by_cat):
        print(f"    {cat:10s}: {dict(by_cat[cat])}")

    # Safety gate vs existing promoted head
    promote = args.force or not args.out_head.is_file()
    if not promote:
        cur_head = RouterHead(args.out_head)
        cur_m = evaluate_head(cur_head, eval_recs, ev_emb, ev_str, ev_y)
        cur_score = cur_m["exact_acc"] + 0.5 * cur_m["safe_rate"] - 2.0 * cur_m["severe_under"]
        print(f"  Existing head ({cur_head.version}) composite score = {cur_score:.4f}")
        if cand_score >= cur_score - 0.005:
            promote = True
        else:
            print("  GATE REJECTED: candidate regressed vs existing head; keeping existing router_head.json")
            tmp_path.unlink(missing_ok=True)
            return

    os.replace(tmp_path, args.out_head)
    print(f"PROMOTED -> {args.out_head} ({args.out_head.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
