#!/usr/bin/env python3
"""Nightly shadow-audit & continuous-learning job for the NemoChonk thinking router.

Runs off-hours against live Halogen:
  1. Checks `/health` (`in_flight == 0`, `queued == 0`, `busy == False`) before each sample
     so shadow replays never compete with live user requests.
  2. Samples up to `--max-samples` Turn-1 `low`/`high` prompts from `logs/decisions.jsonl`,
     strictly excluding any prompt from held-out `data/labeled_eval.jsonl` (eval-leak guard).
  3. Replays each candidate at `:none` and `:minimal`, judges equivalence with Halogen, and
     appends verified labels to `data/audit_labels.jsonl`.
  4. Runs `refit_router.py` (CPU-only ~1s, held-out safety gate + atomic hot-reload).
  5. Appends a compact JSON summary record to `logs/cron_runs.jsonl` for progress tracking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set

from features import get_latest_user_text


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def load_eval_hashes(data_dir: Path) -> Set[str]:
    hashes: Set[str] = set()
    ev_path = data_dir / "labeled_eval.jsonl"
    if not ev_path.is_file():
        return hashes
    for ln in ev_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rec = json.loads(ln)
                hashes.add(_text_hash(get_latest_user_text(rec.get("messages") or [])))
            except Exception:
                continue
    return hashes


def is_upstream_idle(upstream: str) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(f"{upstream}/health", timeout=5) as r:
            d = json.loads(r.read())
        busy = bool(d.get("busy", False))
        in_flight = int(d.get("in_flight", 0) or 0)
        queued = int(d.get("queued", 0) or 0)
        if busy or in_flight > 0 or queued > 0:
            return False, f"busy={busy} in_flight={in_flight} queued={queued}"
        return True, "idle"
    except Exception as e:
        return False, f"health_error={e}"


def call_llm(api: str, model: str, effort: str, prompt: str, max_tokens: int) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        api,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        d = json.loads(resp.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def judge_equivalent(api: str, base_model: str, prompt: str, ref_ans: str, cand_ans: str) -> bool:
    judge_prompt = (
        "Compare two answers to the user prompt below. Return ONLY `YES` if Candidate is factually accurate "
        "and substantially as good/complete as Reference (ignoring minor phrasing differences), or `NO` if "
        "Candidate misses key facts, logic, edge cases, or correctness.\n\n"
        f"USER PROMPT:\n{prompt[:1000]}\n\nREFERENCE:\n{ref_ans[:1500]}\n\nCANDIDATE:\n{cand_ans[:1500]}"
    )
    # Use max_tokens=2048 so Halogen 0.26.0's 1024-token answer room leaves 1024 tokens for thinking.
    verdict = call_llm(api, base_model, "low", judge_prompt, max_tokens=2048)
    return verdict.strip().upper().startswith("YES")


def parse_refit_summary(output: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    patterns = {
        "head_version": r"Candidate head \((v\d+),",
        "eval_exact_acc": r"Held-out exact_acc\s*=\s*([\d.]+)%",
        "eval_safe_rate": r"Held-out safe_rate\s*=\s*([\d.]+)%",
        "eval_within1": r"Held-out within-1\s*=\s*([\d.]+)%",
        "eval_severe_under": r"Severe under-think\s*=\s*([\d.]+)%",
        "composite_score": r"Composite score\s*=\s*([\d.-]+)",
        "live_feedback_count": r"Extracted (\d+) implicit real-world feedback",
        "audit_total_count": r"Loaded (\d+) nightly audit labels",
    }
    for k, pat in patterns.items():
        m = re.search(pat, output)
        if m:
            val = m.group(1)
            out[k] = val if k == "head_version" else float(val)
    out["promoted"] = "PROMOTED ->" in output
    out["gate_rejected"] = "GATE REJECTED:" in output
    return out


def _discover_adapter(upstream: str, base_model: str, suffix: str, env_name: str) -> str:
    override = os.environ.get(env_name, "").strip()
    if override and override.lower() != "auto":
        return override
    cand = f"{base_model}:{suffix}"
    try:
        with urllib.request.urlopen(f"{upstream}/v1/models", timeout=5) as r:
            ids = {str(m.get("id") or "") for m in (json.loads(r.read()).get("data") or []) if isinstance(m, dict)}
        if cand in ids:
            return cand
    except Exception:
        pass
    return base_model


def main() -> None:
    t0 = time.perf_counter()
    default_upstream = os.environ.get("ROUTER_UPSTREAM", "http://localhost:11435").rstrip("/")
    base_model = os.environ.get("ROUTER_BASE_MODEL", "Quat3rnion/nemochonk")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", default=default_upstream)
    ap.add_argument("--log-path", type=Path, default=Path(os.environ.get("ROUTER_LOG_PATH", "/app/logs/decisions.jsonl")))
    ap.add_argument("--data-dir", type=Path, default=Path("/app/data"))
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ROUTER_MODEL_DIR", "/app/model")))
    ap.add_argument("--out-head", type=Path, default=Path(os.environ.get("ROUTER_HEAD_PATH", "/app/data/router_head.json")))
    ap.add_argument("--history-log", type=Path, default=Path("/app/logs/cron_runs.jsonl"))
    ap.add_argument("--max-samples", type=int, default=20)
    ap.add_argument("--skip-audit", action="store_true", help="Skip GPU shadow replay and run CPU refit only")
    args = ap.parse_args()

    upstream = args.upstream.rstrip("/")
    tier0_model = _discover_adapter(upstream, base_model, "none", "ROUTER_TIER0_MODEL")
    tier1_model = _discover_adapter(upstream, base_model, "minimal", "ROUTER_TIER1_MODEL")
    api = f"{upstream}/v1/chat/completions"
    print(
        f"[{_ts()}] === Nightly thinking-router job start (upstream={upstream}, "
        f"tier0={tier0_model}, tier1={tier1_model}) ===",
        flush=True,
    )

    eval_hashes = load_eval_hashes(args.data_dir)
    audit_path = args.data_dir / "audit_labels.jsonl"
    seen: Set[str] = set()
    if audit_path.is_file():
        for ln in audit_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    seen.add(json.loads(ln).get("hash", ""))
                except Exception:
                    continue

    decisions_total = 0
    cands = []
    if args.log_path.is_file():
        for ln in args.log_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            decisions_total += 1
            try:
                r = json.loads(ln)
            except Exception:
                continue
            txt = (r.get("user_text") or "").strip()
            if not txt or r.get("turn") != 1 or r.get("n_tools", 0) > 0 or int(r.get("tier", 0)) < 2:
                continue
            h = _text_hash(txt)
            if h in eval_hashes or h in seen:
                continue
            cands.append((h, txt, int(r["tier"])))
            seen.add(h)

    random.shuffle(cands)
    cands = cands[: args.max_samples]
    print(
        f"[{_ts()}] Decisions logged: {decisions_total} | eligible new audit candidates: {len(cands)} "
        f"(excluded {len(eval_hashes)} held-out eval hashes)",
        flush=True,
    )

    added = 0
    skipped_busy = False
    audit_tiers: Dict[str, int] = {}

    if args.skip_audit:
        print(f"[{_ts()}] Shadow audit skipped (--skip-audit).", flush=True)
    elif not cands:
        print(f"[{_ts()}] No new low/high Turn-1 prompts to audit.", flush=True)
    else:
        with audit_path.open("a", encoding="utf-8") as fh:
            for idx, (h, txt, orig_tier) in enumerate(cands, 1):
                idle, status_msg = is_upstream_idle(upstream)
                if not idle:
                    print(f"[{_ts()}] Upstream not idle ({status_msg}); stopping shadow audit early.", flush=True)
                    skipped_busy = True
                    break
                try:
                    ref_effort = "high" if orig_tier == 3 else "low"
                    ref = call_llm(api, base_model, ref_effort, txt, max_tokens=3072)
                    ans_none = call_llm(api, tier0_model, "none", txt, max_tokens=1536)
                    if judge_equivalent(api, base_model, txt, ref, ans_none):
                        tier = 0
                    else:
                        ans_min = call_llm(api, tier1_model, "minimal", txt, max_tokens=2048)
                        tier = 1 if judge_equivalent(api, base_model, txt, ref, ans_min) else orig_tier
                    fh.write(json.dumps({
                        "hash": h,
                        "ts": round(time.time(), 2),
                        "messages": [{"role": "user", "content": txt}],
                        "tools": None,
                        "tier": tier,
                        "orig_tier": orig_tier,
                        "weight": 1.5,
                        "source": "nightly_audit",
                    }, ensure_ascii=False) + "\n")
                    fh.flush()
                    added += 1
                    audit_tiers[str(tier)] = audit_tiers.get(str(tier), 0) + 1
                    print(f"[{_ts()}]   [{idx}/{len(cands)}] hash={h} orig={orig_tier} -> audited={tier}", flush=True)
                except Exception as e:
                    print(f"[{_ts()}]   [{idx}/{len(cands)}] skip {h}: {e}", flush=True)

    print(f"[{_ts()}] Shadow audit complete: added={added} skipped_busy={skipped_busy}. Running refit_router.py...", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "refit_router.py"),
            "--model-dir", str(args.model_dir),
            "--data-dir", str(args.data_dir),
            "--log-path", str(args.log_path),
            "--out-head", str(args.out_head),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr, flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    refit_summary = parse_refit_summary(proc.stdout or "")
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_time": _ts(),
        "decisions_total": decisions_total,
        "audit_candidates": len(cands),
        "audit_added": added,
        "audit_tiers": audit_tiers,
        "skipped_busy": skipped_busy,
        "refit_rc": proc.returncode,
        "duration_s": elapsed,
        **refit_summary,
    }
    args.history_log.parent.mkdir(parents=True, exist_ok=True)
    with args.history_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"[{_ts()}] === Nightly job done in {elapsed}s | promoted={refit_summary.get('promoted')} "
        f"| head={refit_summary.get('head_version')} | safe={refit_summary.get('eval_safe_rate')}% "
        f"| exact={refit_summary.get('eval_exact_acc')}% ===",
        flush=True,
    )
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
