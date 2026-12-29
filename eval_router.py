#!/usr/bin/env python3
"""End-to-end 100-prompt held-out evaluation of `Quat3rnion/nemochonk:auto` through `:11436`
compared against fixed `:none` and fixed `low` baselines.

Measures:
  - Accuracy per category across all 100 held-out prompts (casual, json, tools, math, code, hard_math, logic, hard_code, deep)
  - Total completion tokens & wall-clock latency
  - Router CPU latency (p50 / p95) and routed tier distribution from `X-Thinking-Route` header
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from hard_prompts import Task, build_router_datasets, verify_router_response

DEFAULT_API = "http://localhost:11436/v1/chat/completions"


def eval_one(api: str, model: str, effort: str | None, task: Task) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": task.messages,
        "temperature": 0.0,
        "max_tokens": 3072 if task.category in ("hard_code", "hard_math", "logic", "deep") else (1536 if task.category in ("code", "math") else 512),
    }
    if effort is not None:
        body["reasoning_effort"] = effort
    if task.tools:
        body["tools"] = task.tools
    req = urllib.request.Request(api, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        hdr = resp.headers.get("X-Thinking-Route", "")
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    th = (msg.get("reasoning_content") or "").strip()
    co = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    ct = int((d.get("usage") or {}).get("completion_tokens") or 0)
    ok, why = verify_router_response(task, co, tcs)
    m_tier = re.search(r"tier=(\w+)", hdr)
    m_ms = re.search(r"ms=([\d.]+)", hdr)
    return {
        "id": task.id,
        "category": task.category,
        "ok": ok,
        "why": why,
        "routed_tier": m_tier.group(1) if m_tier else (effort or "default"),
        "router_ms": float(m_ms.group(1)) if m_ms else 0.0,
        "think_chars": len(th),
        "comp_toks": ct,
        "latency_s": round(dt, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--model", default="Quat3rnion/nemochonk:auto")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    _, ev_tasks = build_router_datasets()
    t0 = time.perf_counter()
    res: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(eval_one, args.api, args.model, args.effort, t) for t in ev_tasks]
        for fut in concurrent.futures.as_completed(futs):
            res.append(fut.result())
    wall = time.perf_counter() - t0

    by_cat = defaultdict(list)
    for r in res:
        by_cat[r["category"]].append(r)

    tot_ok = sum(r["ok"] for r in res)
    tot_toks = sum(r["comp_toks"] for r in res)
    tiers = Counter(r["routed_tier"] for r in res)
    rms = sorted(r["router_ms"] for r in res)
    p50 = rms[len(rms) // 2]
    p95 = rms[int(len(rms) * 0.95)]

    print(f"\n=== 100-Prompt Held-Out Eval: model={args.model} effort={args.effort} (wall={wall:.1f}s) ===")
    print(f"OVERALL: {tot_ok}/{len(res)} ({100*tot_ok/len(res):.1f}%) | total_toks={tot_toks} | router_ms p50={p50:.2f} p95={p95:.2f} | tiers={dict(tiers)}")
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        ok = sum(r["ok"] for r in rs)
        tk = sum(r["comp_toks"] for r in rs)
        tc = dict(Counter(r["routed_tier"] for r in rs))
        print(f"  {cat:10s}: {ok:2d}/{len(rs):2d} ({100*ok/len(rs):5.1f}%) | toks={tk:6d} | tiers={tc}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "model": args.model,
            "effort": args.effort,
            "wall_s": round(wall, 2),
            "overall_acc": tot_ok / len(res),
            "total_toks": tot_toks,
            "router_ms_p50": p50,
            "router_ms_p95": p95,
            "tiers": dict(tiers),
            "results": sorted(res, key=lambda x: x["id"]),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
