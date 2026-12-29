#!/usr/bin/env python3
"""Empirical 4-tier early-exit labeler against a live Halogen server (`C=4`, zero downtime).

For each task in the 400 train + 100 eval suites:
  - Open-ended `deep` tasks use their rubric `forced_tier` (2=low or 3=high) directly.
  - Programmatically verifiable tasks run early-exit escalation:
      0. Try `Quat3rnion/nemochonk:none`    (effort=none)    -> if PASS, tier=0 (`none`)
      1. Try `Quat3rnion/nemochonk:minimal` (effort=minimal) -> if PASS, tier=1 (`minimal`)
      2. Try `Quat3rnion/nemochonk`         (effort=low)     -> if PASS, tier=2 (`low`)
      3. Else                               (effort=high)    -> tier=3 (`high`)
    (Note: `hard_math` / `hard_code` / `logic` where `:none` passes by luck on 1-shot are kept
     at tier=0 if truly easy, or escalated cleanly if `:none` fails!)

Resumable via `data/labeled_{train,eval}.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from hard_prompts import Task, build_router_datasets, verify_router_response

DEFAULT_API = "http://localhost:11435/v1/chat/completions"
DATA_DIR = Path(__file__).resolve().parent / "data"

TIER_SPECS = [
    (0, "none", "Quat3rnion/nemochonk:none", "none", 1536),
    (1, "minimal", "Quat3rnion/nemochonk:minimal", "minimal", 2048),
    (2, "low", "Quat3rnion/nemochonk", "low", 3072),
    (3, "high", "Quat3rnion/nemochonk", "high", 4096),
]


def query_tier(api_url: str, task: Task, model: str, effort: str, max_tokens: int) -> Tuple[bool, str, int, int, float]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": task.messages,
        "reasoning_effort": effort,
        "temperature": 0.0,
        "max_tokens": max_tokens if task.category in ("code", "hard_code", "math", "hard_math", "logic") else 512,
    }
    if task.tools:
        body["tools"] = task.tools
    req = urllib.request.Request(api_url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    ct = int((d.get("usage") or {}).get("completion_tokens") or 0)
    ok, why = verify_router_response(task, content, tcs)
    return ok, why, ct, len(reasoning), round(dt, 3)


def label_one(api_url: str, task: Task) -> Dict[str, Any]:
    if task.category == "deep":
        tier = int(task.meta["forced_tier"])
        return {
            "id": task.id,
            "split": task.split,
            "category": task.category,
            "messages": task.messages,
            "tools": task.tools,
            "tier": tier,
            "tier_name": TIER_SPECS[tier][1],
            "resolved": True,
            "trace": [{"tier": tier, "ok": True, "why": "rubric_deep"}],
        }

    trace = []
    chosen_tier = 3
    resolved = False
    for tier, tname, model, effort, max_toks in TIER_SPECS:
        try:
            ok, why, ct, th_c, dt = query_tier(api_url, task, model, effort, max_toks)
        except Exception as e:
            ok, why, ct, th_c, dt = False, f"exc({e})", 0, 0, 0.0
        trace.append({"tier": tier, "name": tname, "ok": ok, "why": why, "toks": ct, "think_c": th_c, "s": dt})
        if ok:
            chosen_tier = tier
            resolved = True
            break

    return {
        "id": task.id,
        "split": task.split,
        "category": task.category,
        "messages": task.messages,
        "tools": task.tools,
        "tier": chosen_tier,
        "tier_name": TIER_SPECS[chosen_tier][1],
        "resolved": resolved,
        "trace": trace,
    }


def run_split(api_url: str, tasks: List[Task], out_path: Path, concurrency: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[str, dict] = {}
    if out_path.is_file():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [t for t in tasks if t.id not in done]
    print(f"Labeling {out_path.name}: total={len(tasks)}, resumed={len(done)}, todo={len(todo)}, C={concurrency}", flush=True)
    t0 = time.perf_counter()
    if todo:
        with out_path.open("a") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = {ex.submit(label_one, api_url, t): t for t in todo}
                n = 0
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    done[rec["id"]] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
                    if n % 25 == 0 or n == len(todo):
                        el = time.perf_counter() - t0
                        tc = Counter(done[t.id]["tier_name"] for t in tasks if t.id in done)
                        print(f"  [{n:3d}/{len(todo)}] elapsed={el:.1f}s | tiers={dict(tc)}", flush=True)

    all_recs = [done[t.id] for t in tasks if t.id in done]
    by_cat: Dict[str, Counter] = {}
    for r in all_recs:
        by_cat.setdefault(r["category"], Counter())[r["tier_name"]] += 1
    print(f"\nTier distribution for {out_path.name} (n={len(all_recs)}):")
    for cat in sorted(by_cat):
        print(f"  {cat:10s}: {dict(by_cat[cat])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["train", "eval"])
    args = ap.parse_args()

    tr, ev = build_router_datasets()
    if "train" in args.splits:
        run_split(args.api, tr, DATA_DIR / "labeled_train.jsonl", args.concurrency)
    if "eval" in args.splits:
        run_split(args.api, ev, DATA_DIR / "labeled_eval.jsonl", args.concurrency)


if __name__ == "__main__":
    main()
