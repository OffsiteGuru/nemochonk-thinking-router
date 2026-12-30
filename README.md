# NemoChonk Thinking Router

A lightweight, **CPU-only** dynamic thinking-level classifier and OpenAI/Halogen sidecar router trained specifically for **NemoChonk (`Quat3rnion/nemochonk`) on [Halogen](https://github.com/peonist-ai/halogen-flash-server)**.

It predicts how much reasoning effort each prompt actually needs (`none`, `minimal`, `low`, or `high`) in **~2–3 ms on CPU** (`~130 MiB` RAM, **0 GPU VRAM**, **0 NPU**), so simple chat, JSON extraction, and tool-calling prompts answer immediately without burning thousands of thinking tokens while hard coding, math, and architecture prompts automatically escalate to `low`/`high`.

---

## Two Ways to Run (Same Container)

1. **Drop-in OpenAI / Halogen Proxy (`ROUTER_UPSTREAM=http://...`):**
   - Exposes `Quat3rnion/nemochonk:auto` in `/v1/models` alongside all upstream Halogen models.
   - **Native Halogen `0.27.0+` LoRA adapter auto-discovery:** Automatically detects `:none` and `:minimal` adapters from upstream `/v1/models` (see **[OffsiteGuru/nemochonk-think-loras](https://github.com/OffsiteGuru/nemochonk-think-loras)** for the 9.0 MiB `:none`/`:minimal` LoRAs and 1-command patcher, or fall back seamlessly to stock `Quat3rnion/nemochonk` when absent), and defaults omitted `reasoning_effort` on direct `:none`/`:minimal` pass-through calls so server-wide `HALOGEN_REASONING_EFFORT=low` never forces thinking onto no-think adapters.
   - Non-`:auto` models and requests with an explicit `reasoning_effort` pass through with zero overhead.
   - **KV-cache-preserving multi-turn routing:** Turn 1 routes freely across all 4 tiers and pins the prefix (paired with Halogen `0.27.0`'s native per-adapter prefix caches in memory and on disk); Turn 2+ keeps Turn 1's `[MODEL_SETTINGS]` / adapter pinned and modulates thinking via Halogen's sampler-side `max_thinking_tokens` (`1` / `192` / `1024` / unthrottled) so prompt cache stays warm.
   - **Live Regenerate escalation:** Re-sending the exact same prompt within 60 seconds automatically bumps +1 tier (`retry=1`).
   - Adds an `X-Thinking-Route` response header (`tier=...;target=...;source=...;ms=...;cache=...;retry=...;p=[...]`).

2. **Standalone Classifier API (`POST /v1/classify`):**
   - Works in proxy mode **or** completely standalone (`ROUTER_UPSTREAM=none`) with no Halogen server required.
   - Returns predicted tier, probabilities, recommended effort/model, and Turn-2 thinking budget in ~2–3 ms on CPU.

---

## Quick Start

### Option A: Proxy in front of Halogen (Docker Compose)

```bash
cp .env.example .env
# Edit ROUTER_UPSTREAM in .env to point at your Halogen server (e.g. http://host.docker.internal:11435)
docker compose up -d
```

Then point your OpenAI client (LibreChat, OpenWebUI, etc.) at `http://<host>:11436/v1` and select **`Quat3rnion/nemochonk:auto`**.

> **Note for LibreChat / OpenWebUI users:** Make sure your client does **not** inject a hardcoded `reasoning_effort` (e.g., `"low"`) on `:auto` requests — an explicit `reasoning_effort` intentionally overrides dynamic routing. Also leave `max_tokens` unset (or `>= 2048`) on thinking tiers because Halogen `0.26.0` reserves `max(1024, 15% of max_tokens)` for the final answer.

### Option B: Standalone Classifier Only (Single `docker run`)

```bash
docker run -d --name thinking-router \
  -p 127.0.0.1:11436:11436 \
  -e ROUTER_UPSTREAM=none \
  ghcr.io/offsiteguru/nemochonk-thinking-router:latest
```

Test `/v1/classify`:

```bash
curl -s http://127.0.0.1:11436/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"text": "Design a lock-free MPSC ring buffer in C++20 and prove linearizability."}' | jq
```

```json
{
  "tier": 3,
  "tier_name": "high",
  "recommended_model": "Quat3rnion/nemochonk",
  "recommended_effort": "high",
  "max_thinking_tokens_turn2": null,
  "probs": {"none": 0.001, "minimal": 0.0, "low": 0.232, "high": 0.766},
  "source": "onnx",
  "reason": "stage1_needed",
  "router_ms": 2.45,
  "head_version": "v1798552170"
}
```

`/v1/classify` also accepts full OpenAI chat payloads (`{"messages": [...], "tools": [...]}`).

---

## How It Works

1. **Stage-0 Fast Path (`< 0.2 ms`):** Zero-allocation deterministic rules for unambiguous signals (e.g., greetings/acknowledgments, explicit reasoning/proof floor, deep-thinking keywords).
2. **Stage-1 CPU Encoder + Bayes Risk Head (`~1.2–3.5 ms`):**
   - Frozen INT8-quantized [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) ONNX encoder (`33 MB`, MIT) running via `onnxruntime` `CPUExecutionProvider` (4 threads, zero GPU/NPU).
   - `16` structural features (prompt length, code blocks, math/logic density, tool schemas, turn depth, etc.) concatenated with the `384-d` embedding (`400` dims total).
   - Pure-NumPy multinomial logistic regression head (`data/router_head.json`, `~35 KB`) paired with an asymmetric Bayes minimum-expected-risk cost matrix that heavily penalizes severe under-thinking (routing a hard prompt to `none`).

---

## Held-Out Benchmark (NemoChonk on Halogen `0.26.0`, 100 Prompts)

Evaluated on the 100-prompt strictly disjoint held-out suite (`data/labeled_eval.jsonl`) across 9 categories (`casual`, `tools`, `json`, `math`, `code`, `hard_math`, `logic`, `hard_code`, `deep`) at concurrency `C=4`:

| Metric | `:auto` (routed) | Fixed `low` | Delta |
|---|---:|---:|---:|
| Overall accuracy | **95 / 100 (95.0%)** | 96 / 100 (96.0%) | -1 prompt |
| Tool-calling accuracy (`tools`, n=15) | **15 / 15 (100%)** | 12 / 15 (80%) | **+20.0%** |
| Non-deep tokens (90 prompts) | **13,979 tok** | 22,293 tok | **-37.3%** |
| Total tokens (incl. 10 `deep` → `high`) | **44,236 tok** | 51,979 tok | **-14.9%** |
| Total wall clock (`C=4`) | **238.5 s** | 289.2 s | **-17.5%** |
| Router CPU latency (p50 / p95) | **3.51 ms / 5.82 ms** | — | 0 GPU / 0 NPU |
| Severe under-thinking (`true>=2 → none`) | **0.0%** | — | 0 / 100 |

*(Measured with dedicated `:none` and `:minimal` NemoChonk LoRA adapters enabled via `ROUTER_TIER0_MODEL` / `ROUTER_TIER1_MODEL`; stock `Quat3rnion/nemochonk` works out of the box using native `reasoning_effort`.)*

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `ROUTER_UPSTREAM` | *(empty = classifier-only)* | Upstream Halogen base URL (e.g. `http://host.docker.internal:11435`) |
| `ROUTER_BASE_MODEL` | `Quat3rnion/nemochonk` | Base model ID exposed by Halogen |
| `ROUTER_AUTO_MODEL` | `${ROUTER_BASE_MODEL}:auto` | Virtual auto-routed model ID added to `/v1/models` |
| `ROUTER_TIER0_MODEL` | `auto` | Tier 0 (`none`) model — auto-detects `${ROUTER_BASE_MODEL}:none` on Halogen `0.27.0+`, else base |
| `ROUTER_TIER1_MODEL` | `auto` | Tier 1 (`minimal`) model — auto-detects `${ROUTER_BASE_MODEL}:minimal` on Halogen `0.27.0+`, else base |
| `ROUTER_TIER2_MODEL` | `auto` | Tier 2 (`low`) model (defaults to `${ROUTER_BASE_MODEL}`) |
| `ROUTER_TIER3_MODEL` | `auto` | Tier 3 (`high`) model (defaults to `${ROUTER_BASE_MODEL}`) |
| `ROUTER_CPU_THREADS` | `4` | ONNX Runtime `intra_op_num_threads` |
| `ROUTER_HEAD_PATH` | `/app/data/router_head.json` | Path to hot-reloadable router head weights |
| `ROUTER_KEYS_PATH` | `/app/data/keys.json` | Optional per-API-key model/LoRA ACL file (auth disabled when absent) |
| `ROUTER_FEEDBACK_PATH` | `/app/data/feedback.jsonl` | Persisted client feedback samples from `POST /v1/feedback` |
| `ROUTER_LOG_PATH` | `/app/logs/decisions.jsonl` | Structured routing telemetry log |

On first boot, if `/app/data/router_head.json` does not exist (e.g., fresh mounted volume), the container automatically seeds `/app/data/` from the baked-in `/app/seed_data/` files.

---

## Optional Per-Key Model & LoRA ACLs

Halogen itself only supports a single global API key. To gate specific models or LoRA adapters (such as `:ablit`) per client, create `/app/data/keys.json` (see [`keys.example.json`](keys.example.json)):

- Auth is **disabled** when `keys.json` does not exist.
- When `keys.json` is present, clients authenticate via `Authorization: Bearer <key>` or `X-API-Key: <key>` (constant-time match).
- Set `"default_models": []` for strict mode (`401` on missing/invalid keys), or list models allowed for keyless clients.
- `/v1/models` automatically filters to each key's allowlist, `/v1/chat/completions` returns `403` for disallowed models/LoRAs, and admin endpoints (`/metrics`, `/slots`, `/cache`) require `"admin": true` (or `"*"`).
- `keys.json` hot-reloads automatically on file modification with zero restarts.

---

## Continuous Learning & Hot-Reload

The `35 KB` linear head can refit on CPU in **~1 second** and hot-reload with **zero downtime**:

1. **Implicit live feedback:** Proxy traffic logs to `/app/logs/decisions.jsonl` (including Regenerate retries, thinking truncation, immediate user corrections, and over-thinking waste).
2. **Explicit feedback API (`POST /v1/feedback`):** Any chat UI or client harness can submit thumbs-up / thumbs-down signals (single object or `{"items": [...]}` batch, with optional `id` for idempotent retries):
   ```bash
   curl -s http://127.0.0.1:11436/v1/feedback \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "Explain TCP slow start", "signal": "confirm", "ts": 1798592585, "id": "msg-123"}'
   ```
   Supported `signal` values: `"confirm"` (tier was sufficient), `"escalate"` (`+1` tier), `"downshift"` (`-1` tier), or an explicit `"tier"` (`0..3` / name). The router matches recent entries in `decisions.jsonl` by prompt and timestamp and stores records in `/app/data/feedback.jsonl` for `refit_router.py`.
3. **Manual overrides:** Append `{"messages": [{"role": "user", "content": "..."}], "tier": 0}` lines to `/app/data/overrides.jsonl` (`3x` training weight).
4. **Optional nightly shadow audit & refit:** Run `run_nightly.sh` from cron (e.g. `30 2 * * *`). It checks Halogen `/health` before every sample so it never competes with live traffic, excludes held-out eval prompts automatically, runs `refit_router.py`, and promotes the new `router_head.json` only if it passes the held-out safety gate.

```bash
# Manual 1-second CPU refit + atomic hot-reload
docker exec thinking-router python3 /app/refit_router.py
```

---

## License

MIT — see [LICENSE](LICENSE). The pre-baked encoder uses [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT license).
