#!/usr/bin/env python3
"""CPU-only Dynamic Thinking Router & Classifier for NemoChonk on Halogen 0.27.0+.

Works in two modes (same container, zero GPU VRAM, zero NPU):
  1. **OpenAI / Halogen Proxy (`ROUTER_UPSTREAM=http://...`):**
     - Exposes `Quat3rnion/nemochonk:auto` in `/v1/models` alongside all upstream models.
     - Automatically discovers native Halogen 0.27.0 LoRA adapters (`:none`, `:minimal`) from
       upstream `/v1/models` (falling back to base `Quat3rnion/nemochonk` when absent).
     - Non-`:auto` models pass through transparently; direct `:none`/`:minimal` calls with omitted
       `reasoning_effort` auto-fill `"none"`/`"minimal"` so server defaults like `HALOGEN_REASONING_EFFORT=low`
       never force thinking onto no-think adapters.
     - Turn 1 routes freely across 4 tiers (`none`, `minimal`, `low`, `high`).
     - Turn 2+ keeps Turn 1's `[MODEL_SETTINGS]` / adapter pinned for KV prefix cache reuse,
       modulating thinking via Halogen's sampler-side `max_thinking_tokens`.
     - Logs decisions + implicit retry signals to `logs/decisions.jsonl` and hot-reloads
       `router_head.json` atomically on file change with zero downtime.
  2. **Standalone Classifier API (`POST /v1/classify`, works with or without `ROUTER_UPSTREAM`):**
     - Accepts `{"messages": [...], "tools": [...]}` or `{"text": "..."}` and returns the
       predicted tier, probabilities, recommended model/effort, and latency (~2–3 ms on CPU).
"""
from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import os
import shutil
import time
from collections import Counter, OrderedDict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from features import (
    TIER_NAMES,
    OnnxEmbedder,
    RouterHead,
    get_latest_user_text,
    route_prompt,
)

_raw_upstream = os.environ.get("ROUTER_UPSTREAM", "").strip()
UPSTREAM = "" if _raw_upstream.lower() in ("", "none", "disabled") else _raw_upstream.rstrip("/")
MODEL_DIR = Path(os.environ.get("ROUTER_MODEL_DIR", "/app/model"))
SEED_DATA_DIR = Path(os.environ.get("ROUTER_SEED_DATA_DIR", "/app/seed_data"))
HEAD_PATH = Path(os.environ.get("ROUTER_HEAD_PATH", "/app/data/router_head.json"))
KEYS_PATH = Path(os.environ.get("ROUTER_KEYS_PATH", "/app/data/keys.json"))
FEEDBACK_PATH = Path(os.environ.get("ROUTER_FEEDBACK_PATH", "/app/data/feedback.jsonl"))
LOG_PATH = Path(os.environ.get("ROUTER_LOG_PATH", "/app/logs/decisions.jsonl"))
BASE_MODEL_ID = os.environ.get("ROUTER_BASE_MODEL", "Quat3rnion/nemochonk")
AUTO_MODEL_ID = os.environ.get("ROUTER_AUTO_MODEL", f"{BASE_MODEL_ID}:auto")
INTRA_THREADS = int(os.environ.get("ROUTER_CPU_THREADS", "4"))

# Per-tier upstream model overrides.
# When unset or "auto", tiers 0/1 auto-discover native Halogen 0.27.0 `:none` / `:minimal`
# adapters from upstream `/v1/models`, falling back cleanly to `BASE_MODEL_ID` if not loaded.
def _env_tier_override(name: str) -> Optional[str]:
    v = os.environ.get(name, "").strip()
    return None if v.lower() in ("", "auto") else v


TIER_OVERRIDES: Dict[int, Optional[str]] = {
    0: _env_tier_override("ROUTER_TIER0_MODEL"),
    1: _env_tier_override("ROUTER_TIER1_MODEL"),
    2: _env_tier_override("ROUTER_TIER2_MODEL"),
    3: _env_tier_override("ROUTER_TIER3_MODEL"),
}

TIER_MODELS: Dict[int, str] = {
    0: TIER_OVERRIDES[0] or BASE_MODEL_ID,
    1: TIER_OVERRIDES[1] or BASE_MODEL_ID,
    2: TIER_OVERRIDES[2] or BASE_MODEL_ID,
    3: TIER_OVERRIDES[3] or BASE_MODEL_ID,
}

# Tier -> Turn-1 (upstream_model, reasoning_effort)
TURN1_DISPATCH: Dict[int, Tuple[str, str]] = {
    0: (TIER_MODELS[0], "none"),
    1: (TIER_MODELS[1], "minimal"),
    2: (TIER_MODELS[2], "low"),
    3: (TIER_MODELS[3], "high"),
}

EFFORT_TO_MODEL: Dict[str, str] = {
    "none": TIER_MODELS[0],
    "minimal": TIER_MODELS[1],
    "low": TIER_MODELS[2],
    "high": TIER_MODELS[3],
}

_adapters_checked_at: float = 0.0
_ADAPTER_REFRESH_S: float = 60.0


def _apply_tier_models(models_map: Dict[int, str]) -> None:
    TIER_MODELS.update(models_map)
    TURN1_DISPATCH[0] = (TIER_MODELS[0], "none")
    TURN1_DISPATCH[1] = (TIER_MODELS[1], "minimal")
    TURN1_DISPATCH[2] = (TIER_MODELS[2], "low")
    TURN1_DISPATCH[3] = (TIER_MODELS[3], "high")
    EFFORT_TO_MODEL["none"] = TIER_MODELS[0]
    EFFORT_TO_MODEL["minimal"] = TIER_MODELS[1]
    EFFORT_TO_MODEL["low"] = TIER_MODELS[2]
    EFFORT_TO_MODEL["high"] = TIER_MODELS[3]


async def _refresh_upstream_adapters(force: bool = False) -> None:
    """Auto-discover native Halogen 0.27.0 `:none` / `:minimal` adapters from `/v1/models`."""
    global _adapters_checked_at
    if client is None:
        return
    if not force and (time.monotonic() - _adapters_checked_at) < _ADAPTER_REFRESH_S:
        return
    try:
        r = await client.get("/v1/models", timeout=3.0)
        if r.status_code != 200:
            return
        ids = {str(m.get("id") or "") for m in (r.json().get("data") or []) if isinstance(m, dict)}
        resolved = {
            0: TIER_OVERRIDES[0] or (f"{BASE_MODEL_ID}:none" if f"{BASE_MODEL_ID}:none" in ids else BASE_MODEL_ID),
            1: TIER_OVERRIDES[1] or (f"{BASE_MODEL_ID}:minimal" if f"{BASE_MODEL_ID}:minimal" in ids else BASE_MODEL_ID),
            2: TIER_OVERRIDES[2] or BASE_MODEL_ID,
            3: TIER_OVERRIDES[3] or BASE_MODEL_ID,
        }
        changed = resolved != TIER_MODELS
        _apply_tier_models(resolved)
        _adapters_checked_at = time.monotonic()
        if changed:
            print(f"thinking-router adapters resolved from {UPSTREAM}: {TIER_MODELS}", flush=True)
    except Exception:
        pass

# Tier -> Turn-2+ sampler-side max_thinking_tokens when pinned on a thinking prefix (`low`/`high`)
TURN2_THINK_BUDGET: Dict[int, Optional[int]] = {
    0: 1,     # immediately closes [THINK] with 0 prompt token change -> KV cache hit
    1: 192,   # concise scratchpad cap
    2: 1024,  # standard reasoning cap
    3: None,  # unthrottled deep thinking
}

class KeyStore:
    """Optional hot-reloadable per-API-key model/LoRA allowlist store (`keys.json`).

    When `keys.json` does not exist, auth is disabled (open mode for zero-config installs).
    When `keys.json` exists:
      - `keys`: list of `{"name": str, "key": str, "models": [str, ...], "admin": bool (opt)}`
      - `default_models`: optional list of models allowed without a valid key (`[]` = strict 401).
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._mtime: float = -1.0
        self.enabled: bool = False
        self.default_models: List[str] = []
        self.entries: List[Dict[str, Any]] = []
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        if not self.path.is_file():
            if self.enabled or force:
                self.enabled = False
                self.default_models = []
                self.entries = []
                self._mtime = -1.0
            return
        try:
            st = self.path.stat()
            if not force and st.st_mtime == self._mtime:
                return
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self.default_models = [str(m) for m in (doc.get("default_models") or [])]
            parsed: List[Dict[str, Any]] = []
            for item in doc.get("keys") or []:
                k = str(item.get("key") or "")
                if not k:
                    continue
                models = [str(m) for m in (item.get("models") or [])]
                parsed.append({
                    "name": str(item.get("name") or "unnamed"),
                    "key": k,
                    "models": models,
                    "admin": bool(item.get("admin", "*" in models)),
                })
            self.entries = parsed
            self.enabled = True
            self._mtime = st.st_mtime
        except Exception as e:
            print(f"thinking-router WARNING: failed to reload {self.path}: {e}", flush=True)

    @staticmethod
    def extract_token(request: Request) -> str:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        xkey = request.headers.get("x-api-key") or ""
        return xkey.strip()

    def authenticate(self, request: Request) -> Optional[Dict[str, Any]]:
        self.reload(force=False)
        if not self.enabled:
            return {"name": "open", "models": ["*"], "admin": True}
        token = self.extract_token(request)
        if token:
            for entry in self.entries:
                if hmac.compare_digest(token, entry["key"]):
                    return entry
        if self.default_models:
            return {"name": "default", "models": self.default_models, "admin": False}
        return None

    @staticmethod
    def allows_model(principal: Dict[str, Any], model_id: str) -> bool:
        for pat in principal.get("models") or []:
            if pat == "*" or pat == model_id or fnmatch.fnmatchcase(model_id, pat):
                return True
        return False


app = FastAPI(title="NemoChonk Dynamic Thinking Router")

embedder: Optional[OnnxEmbedder] = None
head: Optional[RouterHead] = None
keystore: Optional[KeyStore] = None
client: Optional[httpx.AsyncClient] = None

# Conversation prefix -> pinned (model, effort) LRU for KV cache preservation
conv_pins: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
# Recent prompt hash -> timestamp (detects client regenerate / retry within 60s)
recent_prompts: "OrderedDict[str, float]" = OrderedDict()
# Telemetry counters
tier_counts: Counter = Counter()
classify_total: int = 0
feedback_total: int = 0
latencies_ms: deque = deque(maxlen=500)
_seen_feedback_ids: Optional[set[str]] = None

_TIER_NAME_TO_IDX = {name: i for i, name in enumerate(TIER_NAMES)}
_SIGNAL_ALIASES = {
    "confirm": "confirm",
    "up": "confirm",
    "good": "confirm",
    "thumbs_up": "confirm",
    "thumbsup": "confirm",
    "escalate": "escalate",
    "down": "escalate",
    "thumbs_down": "escalate",
    "thumbsdown": "escalate",
    "underthought": "escalate",
    "downshift": "downshift",
    "overthought": "downshift",
    "too_slow": "downshift",
}


def _parse_tier_value(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int) and 0 <= val <= 3:
        return val
    s = str(val).strip().lower()
    if s in _TIER_NAME_TO_IDX:
        return _TIER_NAME_TO_IDX[s]
    if s.isdigit() and 0 <= int(s) <= 3:
        return int(s)
    return None


def _load_seen_feedback_ids() -> set[str]:
    global _seen_feedback_ids
    if _seen_feedback_ids is not None:
        return _seen_feedback_ids
    seen: set[str] = set()
    if FEEDBACK_PATH.is_file():
        try:
            for ln in FEEDBACK_PATH.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                fid = d.get("id")
                if fid:
                    seen.add(str(fid))
        except Exception:
            pass
    _seen_feedback_ids = seen
    return seen


def _find_logged_decision(key_name: str, prompt_text: str, ts: Optional[float]) -> Optional[Dict[str, Any]]:
    """Find the closest matching entry in `decisions.jsonl` for an incoming feedback item."""
    if not LOG_PATH.is_file():
        return None
    needle = prompt_text.strip()[:400]
    if not needle:
        return None
    try:
        lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-5000:]
    except Exception:
        return None

    best: Optional[Dict[str, Any]] = None
    best_dt = float("inf")
    for ln in reversed(lines):
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if key_name != "open" and rec.get("key_name") not in (None, key_name):
            continue
        rec_txt = str(rec.get("user_text") or "").strip()[:400]
        if rec_txt != needle:
            continue
        if ts is None:
            return rec
        rec_ts = rec.get("ts")
        if rec_ts is None:
            continue
        dt = abs(float(rec_ts) - ts)
        if dt <= 600.0 and dt < best_dt:
            best = rec
            best_dt = dt
    return best


def _append_feedback(entry: Dict[str, Any]) -> None:
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _bootstrap_seed_data() -> None:
    """Populate persistent /app/data from baked-in /app/seed_data on first boot."""
    if not SEED_DATA_DIR.is_dir():
        return
    HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    for src in SEED_DATA_DIR.iterdir():
        if src.is_file():
            dst = HEAD_PATH.parent / src.name
            if not dst.exists():
                shutil.copy2(src, dst)


def _conv_fingerprint(messages: List[Dict[str, Any]]) -> str:
    """Stable hash of the conversation prefix (system + first user turn) to identify multi-turn sessions."""
    parts = []
    for m in messages:
        role = m.get("role", "")
        if role in ("system", "user"):
            parts.append(f"{role}:{str(m.get('content', ''))[:400]}")
            if role == "user":
                break
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _remember_pin(conv_id: str, target: Tuple[str, str]) -> None:
    conv_pins[conv_id] = target
    conv_pins.move_to_end(conv_id)
    while len(conv_pins) > 2048:
        conv_pins.popitem(last=False)


def _check_and_mark_retry(conv_id: str, user_text: str) -> bool:
    now = time.time()
    key = hashlib.sha256(f"{conv_id}|{user_text}".encode("utf-8")).hexdigest()[:16]
    prev = recent_prompts.get(key)
    recent_prompts[key] = now
    recent_prompts.move_to_end(key)
    while len(recent_prompts) > 2048:
        recent_prompts.popitem(last=False)
    return prev is not None and (now - prev) <= 60.0


def _append_log(entry: Dict[str, Any]) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _no_upstream_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "ROUTER_UPSTREAM is not configured (running in classifier-only mode). Use POST /v1/classify or set ROUTER_UPSTREAM.",
                "type": "service_unavailable",
            }
        },
    )


def _unauthorized_response() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
        content={
            "error": {
                "message": "Invalid or missing API key. Provide a valid Bearer token in the Authorization header.",
                "type": "authentication_error",
            }
        },
    )


def _forbidden_response(msg: str) -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={"error": {"message": msg, "type": "permission_error"}},
    )


@app.on_event("startup")
async def _startup() -> None:
    global embedder, head, keystore, client
    _bootstrap_seed_data()
    embedder = OnnxEmbedder(MODEL_DIR, intra_threads=INTRA_THREADS)
    head = RouterHead(HEAD_PATH)
    keystore = KeyStore(KEYS_PATH)
    if UPSTREAM:
        client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(600.0, connect=10.0))
        await _refresh_upstream_adapters(force=True)
    embedder.embed_one("warmup")
    mode = f"proxy({UPSTREAM})" if UPSTREAM else "classifier-only"
    auth_mode = f"enabled({len(keystore.entries)} keys, default={len(keystore.default_models)})" if keystore.enabled else "disabled"
    print(
        f"thinking-router UP: mode={mode}, auth={auth_mode}, model={AUTO_MODEL_ID}, head={head.version}, "
        f"tiers={TIER_MODELS}, threads={INTRA_THREADS}",
        flush=True,
    )


@app.on_event("shutdown")
async def _shutdown() -> None:
    if client:
        await client.aclose()


@app.get("/health")
async def health() -> Dict[str, Any]:
    assert head is not None and keystore is not None
    head.reload(force=False)
    keystore.reload(force=False)
    lats = sorted(latencies_ms)
    p50 = lats[len(lats) // 2] if lats else 0.0
    p95 = lats[int(len(lats) * 0.95)] if lats else 0.0
    if not UPSTREAM:
        return {
            "status": "ok",
            "mode": "classifier-only",
            "auth_enabled": keystore.enabled,
            "keys_loaded": len(keystore.entries),
            "upstream": None,
            "upstream_ok": None,
            "auto_model": AUTO_MODEL_ID,
            "head_version": head.version,
            "classify_total": classify_total,
            "feedback_total": feedback_total,
            "routed_total": sum(tier_counts.values()),
            "tier_counts": dict(tier_counts),
            "router_latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2)},
        }
    assert client is not None
    up_ok = False
    try:
        r = await client.get("/health", timeout=3.0)
        up_ok = r.status_code == 200
        if up_ok:
            await _refresh_upstream_adapters(force=False)
    except Exception:
        up_ok = False
    return {
        "status": "ok" if up_ok else "degraded",
        "mode": "proxy+classifier",
        "auth_enabled": keystore.enabled,
        "keys_loaded": len(keystore.entries),
        "upstream": UPSTREAM,
        "upstream_ok": up_ok,
        "auto_model": AUTO_MODEL_ID,
        "tier_models": {TIER_NAMES[i]: TIER_MODELS[i] for i in range(4)},
        "head_version": head.version,
        "classify_total": classify_total,
        "feedback_total": feedback_total,
        "routed_total": sum(tier_counts.values()),
        "tier_counts": dict(tier_counts),
        "router_latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2)},
    }


@app.post("/v1/classify")
@app.post("/classify")
async def classify(request: Request) -> JSONResponse:
    """Standalone prompt difficulty classifier endpoint (zero GPU/NPU, ~2-3 ms on CPU).

    Accepts either:
      - `{"messages": [{"role": "user", "content": "..."}], "tools": [...]}`
      - `{"text": "...", "tools": [...]}`
    """
    global classify_total
    assert embedder is not None and head is not None and keystore is not None
    principal = keystore.authenticate(request)
    if principal is None:
        return _unauthorized_response()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})

    messages = body.get("messages")
    if messages is None:
        text = body.get("text") or body.get("prompt")
        if not isinstance(text, str) or not text.strip():
            return JSONResponse(
                status_code=400,
                content={"error": "Provide either `messages` (OpenAI chat array) or non-empty `text`."},
            )
        messages = [{"role": "user", "content": text}]
    tools = body.get("tools")

    await _refresh_upstream_adapters(force=False)
    dec = route_prompt(messages, tools, embedder, head, need_embedding=False)
    rec_model, rec_effort = TURN1_DISPATCH[dec.tier]
    classify_total += 1
    latencies_ms.append(dec.latency_ms)

    return JSONResponse({
        "tier": dec.tier,
        "tier_name": dec.tier_name,
        "recommended_model": rec_model,
        "recommended_effort": rec_effort,
        "max_thinking_tokens_turn2": TURN2_THINK_BUDGET[dec.tier],
        "probs": {TIER_NAMES[i]: dec.probs[i] for i in range(len(TIER_NAMES))},
        "source": dec.source,
        "reason": dec.reason,
        "router_ms": dec.latency_ms,
        "head_version": head.version,
    })


@app.post("/v1/feedback")
@app.post("/feedback")
async def ingest_feedback(request: Request) -> JSONResponse:
    """Client-agnostic feedback ingestion endpoint for continuous learning.

    Accepts a single feedback object or `{"items": [...]}` (up to 500 items per call).
    Each item accepts:
      - `prompt` (or `user_text` / `messages`): the user prompt text
      - `signal`: `"confirm"` | `"escalate"` | `"downshift"` (aliases: `up`, `down`, `too_slow`, ...)
        OR explicit `tier`: `0..3` / `"none"|"minimal"|"low"|"high"`
      - Optional: `ts` (unix seconds to match `decisions.jsonl`), `routed_tier`, `n_tools`,
        `weight` (0.5..3.0, default 1.8), `id` (deduplication key), `note`.
    """
    global feedback_total
    assert embedder is not None and head is not None and keystore is not None
    principal = keystore.authenticate(request)
    if principal is None:
        return _unauthorized_response()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})

    if isinstance(body, dict) and isinstance(body.get("items"), list):
        items = body["items"]
    elif isinstance(body, dict):
        items = [body]
    else:
        return JSONResponse(status_code=400, content={"error": "Body must be a JSON object or {\"items\": [...]}"})

    if len(items) > 500:
        return JSONResponse(status_code=400, content={"error": "At most 500 feedback items per request"})

    seen_ids = _load_seen_feedback_ids()
    accepted = 0
    deduplicated = 0
    skipped = 0
    results: List[Dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            skipped += 1
            results.append({"status": "skipped", "error": "item is not an object"})
            continue

        fid = str(item.get("id") or "").strip() or None
        if fid and fid in seen_ids:
            deduplicated += 1
            results.append({"status": "deduplicated", "id": fid})
            continue

        raw_msgs = item.get("messages")
        if isinstance(raw_msgs, list) and raw_msgs:
            prompt_text = get_latest_user_text(raw_msgs)
        else:
            prompt_text = str(item.get("prompt") or item.get("user_text") or "").strip()
        if not prompt_text:
            skipped += 1
            results.append({"status": "skipped", "id": fid, "error": "missing prompt"})
            continue

        explicit_tier = _parse_tier_value(item.get("tier"))
        raw_sig = str(item.get("signal") or item.get("rating") or "").strip().lower()
        signal = _SIGNAL_ALIASES.get(raw_sig)
        if explicit_tier is None and signal is None:
            skipped += 1
            results.append({"status": "skipped", "id": fid, "error": "provide signal (confirm|escalate|downshift) or tier (0..3)"})
            continue

        ts_val: Optional[float] = None
        if item.get("ts") is not None:
            try:
                ts_val = float(item["ts"])
            except Exception:
                ts_val = None

        matched = _find_logged_decision(principal["name"], prompt_text, ts_val)
        n_tools = item.get("n_tools")
        if n_tools is None and matched is not None:
            n_tools = int(matched.get("n_tools") or 0)
        n_tools_int = max(0, int(n_tools or 0))

        routed_tier = _parse_tier_value(item.get("routed_tier"))
        match_source = "explicit"
        if routed_tier is None and matched is not None and matched.get("tier") is not None:
            routed_tier = int(matched["tier"])
            match_source = "decisions_log"
        if routed_tier is None and explicit_tier is None:
            fake_tools = [{"type": "function"}] * n_tools_int if n_tools_int else None
            dec = route_prompt([{"role": "user", "content": prompt_text}], fake_tools, embedder, head, need_embedding=False)
            routed_tier = dec.tier
            match_source = "predicted"

        if explicit_tier is not None:
            target_tier = explicit_tier
            eff_signal = "explicit"
        elif signal == "confirm":
            target_tier = int(routed_tier)
            eff_signal = "confirm"
        elif signal == "escalate":
            target_tier = min(3, int(routed_tier) + 1)
            eff_signal = "escalate"
        else:
            target_tier = max(0, int(routed_tier) - 1)
            eff_signal = "downshift"

        try:
            weight = float(item.get("weight", 1.8))
        except Exception:
            weight = 1.8
        weight = round(min(3.0, max(0.5, weight)), 2)

        record: Dict[str, Any] = {
            "ts": round(time.time(), 2),
            "event_ts": ts_val,
            "key_name": principal["name"],
            "user_text": prompt_text[:1500],
            "n_tools": n_tools_int,
            "routed_tier": routed_tier,
            "tier": target_tier,
            "tier_name": TIER_NAMES[target_tier],
            "signal": eff_signal,
            "match_source": match_source,
            "weight": weight,
        }
        if fid:
            record["id"] = fid
        if item.get("note"):
            record["note"] = str(item["note"])[:200]

        _append_feedback(record)
        if fid:
            seen_ids.add(fid)
        accepted += 1
        feedback_total += 1
        results.append({
            "status": "accepted",
            "id": fid,
            "routed_tier": routed_tier,
            "target_tier": target_tier,
            "target_tier_name": TIER_NAMES[target_tier],
            "match_source": match_source,
        })

    return JSONResponse({
        "accepted": accepted,
        "deduplicated": deduplicated,
        "skipped": skipped,
        "results": results,
    })


@app.get("/v1/models")
async def list_models(request: Request) -> Response:
    assert keystore is not None
    principal = keystore.authenticate(request)
    if principal is None:
        return _unauthorized_response()
    if client is None:
        return _no_upstream_response()
    r = await client.get("/v1/models")
    if r.status_code != 200:
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
    data = r.json()
    items = data.get("data")
    if isinstance(items, list):
        if not any(m.get("id") == AUTO_MODEL_ID for m in items):
            base = next((m for m in items if m.get("id") == BASE_MODEL_ID), None)
            entry = dict(base) if isinstance(base, dict) else {"object": "model"}
            entry.update({
                "id": AUTO_MODEL_ID,
                "display_name": AUTO_MODEL_ID,
                "created": int(time.time()),
                "owned_by": "thinking-router",
                "default_reasoning_level": "auto",
            })
            items.append(entry)
        if keystore.enabled:
            filtered = [m for m in items if KeyStore.allows_model(principal, str(m.get("id") or ""))]
            data["data"] = filtered
            if filtered:
                data["first_id"] = filtered[0].get("id")
                data["last_id"] = filtered[-1].get("id")
            else:
                data["first_id"] = None
                data["last_id"] = None
    return JSONResponse(data)


def _rewrite_model_in_sse(chunk: bytes, target_model: str, echo_model: str) -> bytes:
    if target_model == echo_model:
        return chunk
    return chunk.replace(f'"model":"{target_model}"'.encode(), f'"model":"{echo_model}"'.encode()).replace(
        f'"model": "{target_model}"'.encode(), f'"model": "{echo_model}"'.encode()
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    assert keystore is not None
    principal = keystore.authenticate(request)
    if principal is None:
        return _unauthorized_response()
    if client is None:
        return _no_upstream_response()
    assert embedder is not None and head is not None
    raw = await request.body()
    body = json.loads(raw)

    req_model = str(body.get("model") or "")
    if keystore.enabled and not KeyStore.allows_model(principal, req_model):
        return _forbidden_response(f"API key `{principal['name']}` is not authorized to access model `{req_model}`.")
    req_effort = body.get("reasoning_effort")
    wants_auto = (req_model == AUTO_MODEL_ID) or (str(req_effort or "").lower() == "auto")

    # Transparent pass-through for non-auto requests.
    # For direct `:none` / `:minimal` adapter calls on Halogen 0.27.0+, if the client omitted
    # reasoning controls, supply the matching `reasoning_effort` so a server-wide default
    # (e.g. `HALOGEN_REASONING_EFFORT=low`) doesn't force thinking onto no-think adapters.
    if not wants_auto:
        has_explicit_think = any(k in body for k in ("reasoning_effort", "reasoning", "enable_thinking", "thinking"))
        if not has_explicit_think:
            if req_model == f"{BASE_MODEL_ID}:none":
                body["reasoning_effort"] = "none"
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            elif req_model == f"{BASE_MODEL_ID}:minimal":
                body["reasoning_effort"] = "minimal"
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        return await _proxy_passthrough(request, raw, body)

    await _refresh_upstream_adapters(force=False)

    # If client explicitly sent a concrete NemoChonk reasoning_effort alongside :auto, honor it directly.
    # Treat "", "auto", and "medium" as auto-routed: NemoChonk has no "medium" level
    # (Halogen falls through to unthrottled "high"), and OpenAI-compat clients like Hermes
    # inject "medium" whenever a user leaves reasoning_effort unset.
    eff_norm = str(req_effort or "").strip().lower()
    if eff_norm and eff_norm not in ("auto", "medium"):
        body["model"] = EFFORT_TO_MODEL.get(eff_norm, BASE_MODEL_ID)
        body["reasoning_effort"] = eff_norm
        return await _proxy_routed(request, body, echo_model=req_model, route_hdr=f"tier={eff_norm};source=explicit;ms=0.0", log_meta=None)

    messages = body.get("messages") or []
    tools = body.get("tools")
    user_text = get_latest_user_text(messages)
    conv_id = _conv_fingerprint(messages)
    last_is_tool = bool(messages and messages[-1].get("role") == "tool")
    is_retry = False if last_is_tool else _check_and_mark_retry(conv_id, user_text)

    dec = route_prompt(messages, tools, embedder, head, need_embedding=False)
    tier = dec.tier
    # Live retry escalation: if user just hit Regenerate on the exact same prompt, bump +1 tier
    if is_retry and tier < 3:
        tier += 1

    has_prior_asst = any(m.get("role") == "assistant" for m in messages)
    cache_preserved = False

    if not has_prior_asst:
        # Turn 1 (fresh prompt): route freely to optimal tier & pin conversation prefix
        up_model, up_effort = TURN1_DISPATCH[tier]
        _remember_pin(conv_id, (up_model, up_effort))
        body["model"] = up_model
        body["reasoning_effort"] = up_effort
    else:
        # Turn 2+: preserve Turn-1 KV prefix cache
        pinned = conv_pins.get(conv_id)
        if pinned is None:
            pinned = (BASE_MODEL_ID, "low")
            _remember_pin(conv_id, pinned)
        p_model, p_effort = pinned
        if p_effort == "none" and tier >= 2:
            # Hard `none` cannot think; escalate prefix on genuinely hard follow-up
            up_model, up_effort = TURN1_DISPATCH[tier]
            _remember_pin(conv_id, (up_model, up_effort))
            body["model"] = up_model
            body["reasoning_effort"] = up_effort
            cache_preserved = False
        elif p_effort in ("low", "high"):
            # Keep prefix identical; modulate thinking purely via Halogen 0.26.0 max_thinking_tokens
            up_model, up_effort = p_model, p_effort
            body["model"] = up_model
            body["reasoning_effort"] = up_effort
            budget = TURN2_THINK_BUDGET[tier]
            if budget is not None and "max_thinking_tokens" not in body:
                body["max_thinking_tokens"] = budget
            cache_preserved = True
        else:
            up_model, up_effort = p_model, p_effort
            body["model"] = up_model
            body["reasoning_effort"] = up_effort
            cache_preserved = True

    tier_counts[TIER_NAMES[tier]] += 1
    latencies_ms.append(dec.latency_ms)

    route_hdr = (
        f"tier={TIER_NAMES[tier]};target={up_model}/{up_effort};source={dec.source};"
        f"ms={dec.latency_ms};cache={'hit' if cache_preserved else 'new'};"
        f"retry={int(is_retry)};p={dec.probs}"
    )
    log_meta = {
        "ts": round(time.time(), 2),
        "key_name": principal["name"],
        "conv_id": conv_id,
        "turn": sum(1 for m in messages if m.get("role") == "user"),
        "user_text": user_text[:1500],
        "n_tools": len(tools) if tools else 0,
        "tier": tier,
        "tier_name": TIER_NAMES[tier],
        "target_model": up_model,
        "target_effort": up_effort,
        "source": dec.source,
        "reason": dec.reason,
        "probs": dec.probs,
        "router_ms": dec.latency_ms,
        "cache_preserved": cache_preserved,
        "is_retry": is_retry,
    }
    return await _proxy_routed(request, body, echo_model=req_model, route_hdr=route_hdr, log_meta=log_meta)


async def _proxy_passthrough(request: Request, raw: bytes, body: dict) -> Response:
    assert client is not None
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "authorization", "x-api-key")}
    if body.get("stream"):
        req = client.build_request("POST", "/v1/chat/completions", content=raw, headers=headers)
        r = await client.send(req, stream=True)
        async def gen():
            try:
                async for chunk in r.aiter_raw():
                    yield chunk
            finally:
                await r.aclose()
        return StreamingResponse(gen(), status_code=r.status_code, media_type=r.headers.get("content-type", "text/event-stream"))
    r = await client.post("/v1/chat/completions", content=raw, headers=headers)
    return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type", "application/json"))


async def _proxy_routed(
    request: Request,
    body: dict,
    echo_model: str,
    route_hdr: str,
    log_meta: Optional[Dict[str, Any]],
) -> Response:
    assert client is not None
    up_model = str(body.get("model") or "")
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "authorization", "x-api-key")}
    headers["content-type"] = "application/json"

    if body.get("stream"):
        req = client.build_request("POST", "/v1/chat/completions", content=payload, headers=headers)
        r = await client.send(req, stream=True)
        out_headers = {"X-Thinking-Route": route_hdr, "Cache-Control": "no-store"}
        async def gen():
            think_chars = 0
            content_chars = 0
            tool_calls_seen = False
            comp_toks = 0
            finish = None
            try:
                async for chunk in r.aiter_raw():
                    if log_meta is not None:
                        for ln in chunk.splitlines():
                            if ln.startswith(b"data: ") and ln != b"data: [DONE]":
                                try:
                                    ev = json.loads(ln[6:])
                                    ch = (ev.get("choices") or [{}])[0]
                                    delta = ch.get("delta") or {}
                                    rc = delta.get("reasoning_content")
                                    if rc:
                                        think_chars += len(rc)
                                    ct = delta.get("content")
                                    if ct:
                                        content_chars += len(ct)
                                    if delta.get("tool_calls"):
                                        tool_calls_seen = True
                                    if ch.get("finish_reason"):
                                        finish = ch["finish_reason"]
                                    if ev.get("usage"):
                                        comp_toks = int(ev["usage"].get("completion_tokens") or comp_toks)
                                except Exception:
                                    pass
                    yield _rewrite_model_in_sse(chunk, up_model, echo_model)
            finally:
                await r.aclose()
                if log_meta is not None:
                    log_meta["think_chars"] = think_chars
                    log_meta["content_chars"] = content_chars
                    log_meta["tool_calls_seen"] = tool_calls_seen
                    log_meta["comp_toks"] = comp_toks
                    log_meta["finish_reason"] = finish
                    _append_log(log_meta)
        return StreamingResponse(gen(), status_code=r.status_code, headers=out_headers, media_type=r.headers.get("content-type", "text/event-stream"))

    r = await client.post("/v1/chat/completions", content=payload, headers=headers)
    out_headers = {"X-Thinking-Route": route_hdr}
    content = r.content
    if r.status_code == 200:
        try:
            d = r.json()
            if echo_model:
                d["model"] = echo_model
            if log_meta is not None:
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                log_meta["think_chars"] = len(msg.get("reasoning_content") or "")
                log_meta["content_chars"] = len(msg.get("content") or "")
                log_meta["tool_calls_seen"] = bool(msg.get("tool_calls"))
                log_meta["comp_toks"] = int((d.get("usage") or {}).get("completion_tokens") or 0)
                log_meta["finish_reason"] = ch.get("finish_reason")
                _append_log(log_meta)
            content = json.dumps(d, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass
    return Response(content=content, status_code=r.status_code, headers=out_headers, media_type="application/json")


_ADMIN_PREFIXES = ("metrics", "slots", "cache")


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def catch_all(path: str, request: Request) -> Response:
    """Transparently proxy any other Halogen endpoint (/v1/completions, /v1/responses, /metrics, /slots, ...)."""
    assert keystore is not None
    principal = keystore.authenticate(request)
    if principal is None:
        return _unauthorized_response()
    if client is None:
        return _no_upstream_response()
    norm = path.lstrip("/")
    if keystore.enabled and any(norm == p or norm.startswith(p + "/") for p in _ADMIN_PREFIXES):
        if not principal.get("admin"):
            return _forbidden_response(f"API key `{principal['name']}` is not authorized to access `/{norm}`.")
    raw = await request.body()
    if keystore.enabled and raw and request.method in ("POST", "PUT"):
        try:
            body = json.loads(raw)
            if isinstance(body, dict) and body.get("model"):
                req_model = str(body["model"])
                if not KeyStore.allows_model(principal, req_model):
                    return _forbidden_response(f"API key `{principal['name']}` is not authorized to access model `{req_model}`.")
        except Exception:
            pass
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "authorization", "x-api-key")}
    r = await client.request(request.method, f"/{path}", params=request.query_params, content=raw, headers=headers)
    return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
