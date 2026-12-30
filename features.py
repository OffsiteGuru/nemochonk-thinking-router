#!/usr/bin/env python3
"""Shared feature extraction, Stage-0 fast-path, CPU ONNX INT8 embedder (`bge-small-en-v1.5`),
and pure-NumPy hot-reloadable router head.

Used identically by `refit_router.py` (training) and `server.py` (live inference) to guarantee
zero train/serve skew, ~3 ms Zen 5 CPU latency, 0 GPU VRAM, and 0 NPU usage.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TIER_NAMES = ("none", "minimal", "low", "high")

# Stage-0 fast-path regexes
_SOCIAL_ACK_RE = re.compile(
    r"^(hi|hello|hey|thanks|thank you|thx|ty|ok|okay|got it|cool|great|awesome|"
    r"sounds good|good morning|good afternoon|good evening|good night|bye|goodbye|"
    r"appreciate it|perfect|nice|cheers|yes|no|yep|nope|sure|will do)[\s!.,]*$",
    re.IGNORECASE,
)
_FORCE_DEEP_RE = re.compile(
    r"\b(think carefully|think deeply|deep dive|prove rigorously|formal proof|"
    r"step[- ]by[- ]step proof|race condition|deadlock|threat model|zero[- ]downtime)\b",
    re.IGNORECASE,
)
_QUICK_HINT_RE = re.compile(
    r"\b(one word|number only|reply with|output only|tldr|tl;dr|just the|"
    r"translate|rewrite|summarize|fix the grammar|fix the typo|what does .+ stand for|"
    r"what port does|capital of|chemical symbol|currency of|extract just)\b",
    re.IGNORECASE,
)
_MATH_EXPR_RE = re.compile(
    r"(\d+\s*[\*\^\/\+]\s*\d+|\bmod\b|\bsolve for\b|\bequation\b|\bdivisible\b|\bchoose \d|\bsystem of equations\b)",
    re.IGNORECASE,
)
_CODE_HINT_RE = re.compile(
    r"(```|def\s+\w+|class\s+\w+|O\([nmlog\d\s\*\+]+\)|\bpython function\b|\balgorithm\b|\btraceback\b|\bstack trace\b)",
    re.IGNORECASE,
)
_CONSTRAINT_KW_RE = re.compile(
    r"\b(exact|exactly|count the|edge cases|invariant|without|at most|at least|"
    r"minimum|maximum|shortest|longest|lexicographically|strictly|optimal|all unique)\b",
    re.IGNORECASE,
)
_DEBUG_KW_RE = re.compile(
    r"\b(debug|diagnose|troubleshoot|root[- ]cause|page fault|memory leak|oom|"
    r"bisect|corrupt|stalls?|timeout|lockup|flaky|intermittent|race)\b",
    re.IGNORECASE,
)
_ARCH_KW_RE = re.compile(
    r"\b(design|architect|compare|trade[- ]?offs?|migration|consensus|raft|paxos|"
    r"lock[- ]free|wait[- ]free|compiler pass|roof[- ]?line|eviction policy|replication)\b",
    re.IGNORECASE,
)
_TOOL_ERR_RE = re.compile(
    r"(traceback|exception|error:|failed|errno|segmentation fault|syntaxerror|permission denied)",
    re.IGNORECASE,
)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def get_latest_user_text(messages: List[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return _content_text(m.get("content")).strip()
    return _content_text(messages[-1].get("content")).strip() if messages else ""


def stage0_fastpath(messages: List[Dict[str, Any]], tools: Optional[List[Any]] = None) -> Tuple[Optional[int], int, str]:
    """Sub-millisecond deterministic fast-path.
    Returns `(exact_tier_or_None, min_tier_floor, reason)`:
      - If `exact_tier` is not None, Stage 1 ONNX can be skipped entirely (`< 0.2 ms`).
      - Otherwise `min_tier_floor` (0..3) acts as a safety floor after Stage 1 ONNX.
    """
    if not messages:
        return 0, 0, "empty"

    n_tools = len(tools) if tools else 0
    total_chars = sum(len(_content_text(m.get("content"))) for m in messages)
    has_prior_asst = any(m.get("role") == "assistant" for m in messages)
    # Large agentic catalogs / long system prompts (e.g. 10+ MCP tools or >=12K chars)
    # must stay on base `low`/`high` on Turn 1 (short-prompt `:none`/`:minimal` LoRAs can
    # degrade or loop on huge tool schemas, and pinning base `low` keeps Turn 2+ KV cache warm).
    large_agentic = (n_tools >= 10) or (total_chars >= 12000)

    last_role = messages[-1].get("role", "")
    if last_role == "tool":
        tool_txt = _content_text(messages[-1].get("content"))
        if _TOOL_ERR_RE.search(tool_txt) or len(tool_txt) > 2000:
            return None, 2, "tool_error_or_large"
        if len(tool_txt) < 450:
            return 1, 1, "tool_short_clean"
        return None, 1, "tool_medium"

    text = get_latest_user_text(messages)
    words = text.split()
    n_words = len(words)

    # 1. Pure social / acknowledgment turn
    if n_words <= 6 and "?" not in text and not any(c.isdigit() for c in text) and _SOCIAL_ACK_RE.match(text):
        if large_agentic and not has_prior_asst:
            return 2, 2, "agentic_turn1_greeting"
        return 0, 0, "social_ack"

    base_floor = 0
    if large_agentic:
        base_floor = 1 if has_prior_asst else 2

    # 2. Explicit deep-reasoning user cues -> floor at Tier 2/3 (let ONNX pick 2 vs 3)
    if _FORCE_DEEP_RE.search(text):
        return None, max(2, base_floor), "explicit_deep_cue"

    # 3. Very short non-math, non-code, non-logic lookup/rewrite with quick cue
    if (
        not large_agentic
        and len(text) <= 150
        and _QUICK_HINT_RE.search(text)
        and not _MATH_EXPR_RE.search(text)
        and not _CODE_HINT_RE.search(text)
        and not _DEBUG_KW_RE.search(text)
        and not _ARCH_KW_RE.search(text)
        and "count the" not in text.lower()
    ):
        return 0, 0, "quick_lookup_cue"

    return None, base_floor, ("agentic_floor" if base_floor > 0 else "stage1_needed")


STRUCTURAL_DIM = 16


def extract_structural(messages: List[Dict[str, Any]], tools: Optional[List[Any]] = None) -> np.ndarray:
    """16 deterministic structural features capturing prompt complexity independent of semantics."""
    text = get_latest_user_text(messages)
    words = text.split()
    n_chars = len(text)
    n_words = len(words)
    n_tools = len(tools) if tools else 0
    # Always-attached MCP tool catalogs (10+ tools) are harness background, not simple
    # single-tool lookup cues; ignore them here so the classifier scores the prompt's true
    # difficulty (allowing deep prompts in agent harnesses to escalate cleanly to `high`).
    small_tool_count = n_tools if n_tools < 10 else 0
    n_digits = sum(c.isdigit() for c in text)
    n_sents = max(1, len(re.findall(r"[.!?\n]+", text)))
    turn_idx = sum(1 for m in messages if m.get("role") == "user")
    last_is_tool = 1.0 if (messages and messages[-1].get("role") == "tool") else 0.0
    last_tool_len = len(_content_text(messages[-1].get("content"))) if last_is_tool else 0

    feats = np.array([
        math.log1p(n_chars),
        math.log1p(n_words),
        1.0 if small_tool_count > 0 else 0.0,
        math.log1p(small_tool_count),
        1.0 if _CODE_HINT_RE.search(text) else 0.0,
        1.0 if _MATH_EXPR_RE.search(text) else 0.0,
        float(n_digits) / max(1.0, float(n_chars)),
        1.0 if "?" in text else 0.0,
        math.log1p(n_sents),
        float(len(_CONSTRAINT_KW_RE.findall(text))),
        float(len(_DEBUG_KW_RE.findall(text))),
        float(len(_ARCH_KW_RE.findall(text))),
        float(len(_QUICK_HINT_RE.findall(text))),
        math.log1p(max(0, turn_idx - 1)),
        last_is_tool,
        math.log1p(last_tool_len),
    ], dtype=np.float32)
    return feats


class OnnxEmbedder:
    """CPU-only INT8 `bge-small-en-v1.5` embedder (~3 ms on Zen 5 AVX-512, ~60 MB RAM, 0 GPU, 0 NPU)."""

    def __init__(self, model_dir: Path, intra_threads: int = 4, max_len: int = 256):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.max_len = max_len
        tok_path = model_dir / "tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        if hasattr(tok, "compile"):
            tok = tok.compile()
        self.tok = tok

        onnx_path = model_dir / "model_int8.onnx"
        if not onnx_path.is_file():
            onnx_path = model_dir / "model.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def embed_one(self, text: str) -> np.ndarray:
        enc = self.tok.encode(text, add_special_tokens=True)
        ids = enc.ids[: self.max_len]
        mask = [1] * len(ids)
        feeds: Dict[str, np.ndarray] = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        out = self.sess.run(None, feeds)[0]  # [1, L, 384]
        cls = out[0, 0].astype(np.float32)
        norm = float(np.linalg.norm(cls))
        if norm > 1e-12:
            cls = cls / norm
        return cls

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.stack([self.embed_one(t) for t in texts], axis=0)


@dataclass
class RouteDecision:
    tier: int
    tier_name: str
    source: str
    probs: List[float]
    latency_ms: float
    reason: str
    embedding: Optional[np.ndarray] = None
    structural: Optional[np.ndarray] = None


class RouterHead:
    """Pure-NumPy multinomial linear head (`[384 + 16] -> 4`) with atomic file mtime hot-reload."""

    def __init__(self, head_path: Path):
        self.head_path = head_path
        self._mtime: float = 0.0
        self.W: np.ndarray = np.zeros((4, 384 + STRUCTURAL_DIM), dtype=np.float32)
        self.b: np.ndarray = np.zeros((4,), dtype=np.float32)
        self.feat_mean: np.ndarray = np.zeros((STRUCTURAL_DIM,), dtype=np.float32)
        self.feat_std: np.ndarray = np.ones((STRUCTURAL_DIM,), dtype=np.float32)
        self.cost_matrix: np.ndarray = np.array([
            [0.0, 0.35, 0.70, 1.00],  # true=0 (none): mild over-think penalty
            [1.6, 0.00, 0.35, 0.70],  # true=1 (minimal): dislike dropping to none
            [2.8, 1.40, 0.00, 0.35],  # true=2 (low): strongly avoid under-thinking
            [4.0, 2.50, 1.10, 0.00],  # true=3 (high): never drop deep tasks to none
        ], dtype=np.float32)
        self.version: str = "unloaded"
        self.reload(force=True)

    def reload(self, force: bool = False) -> bool:
        if not self.head_path.is_file():
            return False
        mt = self.head_path.stat().st_mtime
        if not force and mt == self._mtime:
            return False
        doc = json.loads(self.head_path.read_text())
        self.W = np.asarray(doc["W"], dtype=np.float32)
        self.b = np.asarray(doc["b"], dtype=np.float32)
        self.feat_mean = np.asarray(doc["feat_mean"], dtype=np.float32)
        self.feat_std = np.asarray(doc["feat_std"], dtype=np.float32)
        if "cost_matrix" in doc:
            self.cost_matrix = np.asarray(doc["cost_matrix"], dtype=np.float32)
        self.version = str(doc.get("version", "v1"))
        self._mtime = mt
        return True

    def predict_probs(self, emb: np.ndarray, struct: np.ndarray) -> np.ndarray:
        self.reload(force=False)
        # Clamp z-scores to [-4, 4] so OOD structural counts (e.g. 50+ MCP tools) never saturate softmax.
        s_norm = np.clip((struct - self.feat_mean) / np.maximum(self.feat_std, 1e-6), -4.0, 4.0)
        x = np.concatenate([emb, s_norm], axis=0)  # [400]
        logits = self.W @ x + self.b
        logits = logits - float(np.max(logits))
        ex = np.exp(logits)
        return (ex / float(np.sum(ex))).astype(np.float32)

    def choose_tier(self, probs: np.ndarray, min_floor: int = 0) -> int:
        # Bayes-optimal minimum expected risk decision using asymmetric cost matrix:
        # expected_cost[pred] = sum_true probs[true] * cost_matrix[true, pred]
        expected_costs = probs @ self.cost_matrix  # [4]
        pred = int(np.argmin(expected_costs))
        return max(pred, min_floor)


def route_prompt(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Any]],
    embedder: OnnxEmbedder,
    head: RouterHead,
    need_embedding: bool = False,
) -> RouteDecision:
    t0 = time.perf_counter()
    exact_tier, min_floor, reason = stage0_fastpath(messages, tools)
    struct = extract_structural(messages, tools)

    if exact_tier is not None and not need_embedding:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        probs = [0.0, 0.0, 0.0, 0.0]
        probs[exact_tier] = 1.0
        return RouteDecision(exact_tier, TIER_NAMES[exact_tier], "stage0", probs, round(dt_ms, 2), reason, None, struct)

    text = get_latest_user_text(messages)
    emb = embedder.embed_one(text)
    if exact_tier is not None:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        probs = [0.0, 0.0, 0.0, 0.0]
        probs[exact_tier] = 1.0
        return RouteDecision(exact_tier, TIER_NAMES[exact_tier], "stage0", probs, round(dt_ms, 2), reason, emb, struct)

    probs_arr = head.predict_probs(emb, struct)
    tier = head.choose_tier(probs_arr, min_floor=min_floor)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return RouteDecision(
        tier=tier,
        tier_name=TIER_NAMES[tier],
        source="onnx",
        probs=[round(float(p), 3) for p in probs_arr],
        latency_ms=round(dt_ms, 2),
        reason=reason,
        embedding=emb,
        structural=struct,
    )
