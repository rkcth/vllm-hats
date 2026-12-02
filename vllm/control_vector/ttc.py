# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native in-process KV-shared parallel Test-Time Compute (TTC) for vLLM.

1-to-1 port of Radiance PR #772 (`435f3d64`, `core/server/ttc.{h,cpp}` & `server.cpp`):
- Strictly opt-in (`mode="off"`, `max_n=1` by default — stock requests are bit-exact unchanged!).
- Zero external proxy, zero `exec()`, 100% pure inference via in-process ASGI dispatch sharing
  vLLM's automatic prefix KV cache across parallel branches (`seed + 0..N-1`).
- Per-request JSON `"ttc": {"n", "mode", "elastic", "early_cancel"}` + CORS-allowed HTTP headers
  `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, `X-TTC-Early-Cancel` (JSON > headers > server defaults).
- Automatic bypass to `N=1` when `tools`/`functions` are present (`bypass:tools`), non-chat
  endpoints (`bypass:non_chat`), caller `n > 1` (`bypass:multi_n`), or internal judge calls
  (`bypass:internal`).
- Live in-flight active-branch tracker for Elastic `N` clamping (bounded by `max_ttc_seqs` and
  optional live KV headroom, stepping smoothly `<=25% -> N`, `25..55% -> <=2`, `>55% -> 1`).
- Nested-brace-safe `\boxed{...}` / `\fbox{...}` / `FINAL ANSWER:` math extraction & normalization,
  instant async cancellation of remaining sibling tasks/requests upon strict majority
  (`>= N // 2 + 1`), 1-shot non-recursive Verification Judge (math ties) / Listwise Critic
  (general/code) with clean fallback, accurate summed `usage`, telemetry headers, and full
  `stream: false` + `stream: true` SSE support with keepalives.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

# Request & telemetry header names (lowercase bytes for ASGI, canonical str for responses)
TTC_HEADER_N = "x-ttc-n"
TTC_HEADER_MODE = "x-ttc-mode"
TTC_HEADER_ELASTIC = "x-ttc-elastic"
TTC_HEADER_EARLY_CANCEL = "x-ttc-early-cancel"
TTC_HEADER_INTERNAL = "x-ttc-internal"

TTC_CORS_ALLOW_HEADERS = (
    "X-Control-Vector",
    "X-TTC-N",
    "X-TTC-Mode",
    "X-TTC-Elastic",
    "X-TTC-Early-Cancel",
)
TTC_CORS_EXPOSE_HEADERS = (
    "X-TTC-Effective-N",
    "X-TTC-Strategy",
    "X-TTC-Cancelled",
    "X-TTC-Winner",
    "X-TTC-Judge-Calls",
)


class TtcMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    MATH = "math"
    GENERAL = "general"


@dataclass
class TtcConfig:
    """Server-level TTC defaults (strictly opt-in: `mode=OFF`, `max_n=1`)."""

    mode: TtcMode = TtcMode.OFF
    max_n: int = 1
    elastic: bool = True
    early_cancel: bool = True
    effort_n: dict[str, int] = field(default_factory=dict)
    max_ttc_seqs: int = 0  # 0 = unlimited unless configured
    kv_safety_floor: float = 0.15
    kv_caution_floor: float = 0.30
    keepalive_interval_s: float = 1.0

    @classmethod
    def from_env(cls) -> "TtcConfig":
        raw_mode = os.environ.get("VLLM_CAST_V3_TTC_MODE", "off").strip()
        mode = ttc_parse_mode(raw_mode) or TtcMode.OFF

        raw_max_n = os.environ.get("VLLM_CAST_V3_TTC_MAX_N", "1").strip()
        try:
            max_n = max(1, min(16, int(raw_max_n)))
        except ValueError:
            max_n = 1

        raw_el = os.environ.get("VLLM_CAST_V3_TTC_ELASTIC", "true").strip()
        elastic = ttc_parse_bool(raw_el)
        if elastic is None:
            elastic = True

        raw_ec = os.environ.get("VLLM_CAST_V3_TTC_EARLY_CANCEL", "true").strip()
        early_cancel = ttc_parse_bool(raw_ec)
        if early_cancel is None:
            early_cancel = True

        raw_eff = os.environ.get("VLLM_CAST_V3_TTC_EFFORT_N", "").strip()
        effort_n = ttc_parse_effort_n(raw_eff) if raw_eff else {}

        raw_max_seqs = os.environ.get("VLLM_CAST_V3_MAX_TTC_SEQS", "0").strip()
        try:
            max_ttc_seqs = max(0, int(raw_max_seqs))
        except ValueError:
            max_ttc_seqs = 0

        return cls(
            mode=mode,
            max_n=max_n,
            elastic=elastic,
            early_cancel=early_cancel,
            effort_n=effort_n,
            max_ttc_seqs=max_ttc_seqs,
        )


@dataclass
class TtcRequestOptions:
    """Per-request TTC overrides resolved from JSON `"ttc"` > `X-TTC-*` headers."""

    n: int | None = None
    mode: TtcMode | None = None
    elastic: bool | None = None
    early_cancel: bool | None = None
    internal: bool = False

    def any_explicit(self) -> bool:
        return (
            self.n is not None
            or self.mode is not None
            or self.elastic is not None
            or self.early_cancel is not None
        )


@dataclass
class TtcElasticInput:
    """Live scheduler & KV snapshot fed into Elastic N admission."""

    requested_n: int = 1
    elastic: bool = True
    max_ttc_seqs: int = 0
    active_seqs: int = 0
    kv_tokens_used: int = 0
    kv_tokens_cached: int = 0
    kv_tokens_total: int = 0
    kv_safety_floor: float = 0.15
    kv_caution_floor: float = 0.30


@dataclass
class TtcResolved:
    """Resolved execution plan for a single chat request."""

    effective_n: int = 1
    mode: TtcMode = TtcMode.OFF  # MATH or GENERAL when active
    elastic: bool = True
    early_cancel: bool = True
    bypass_reason: str = ""

    @property
    def active(self) -> bool:
        return self.effective_n > 1 and self.mode != TtcMode.OFF


@dataclass
class TtcBranchSnapshot:
    index: int = 0
    closed: bool = False
    finished_stop: bool = False
    content: str = ""
    extracted: str = ""
    raw_response: dict[str, Any] | None = None
    error: str | None = None
    cancelled: bool = False


@dataclass
class TtcConsensusResult:
    has_majority: bool = False
    winner_index: int = -1
    winning_answer: str = ""
    majority_count: int = 0
    distinct_count: int = 0


@dataclass
class TtcJudgeCandidate:
    branch_index: int = 0
    answer_label: str = ""
    text: str = ""


# ---------------------------------------------------------------------------
# Pure Parsers, Classifier, Elastic N, Math Extractor & Consensus (1-to-1 C++)
# ---------------------------------------------------------------------------


def ttc_mode_name(m: TtcMode) -> str:
    return m.value


def ttc_parse_mode(s: str) -> TtcMode | None:
    lo = s.strip().lower()
    if lo in ("off", "none", "false", "0"):
        return TtcMode.OFF
    if lo == "auto":
        return TtcMode.AUTO
    if lo == "math":
        return TtcMode.MATH
    if lo in ("general", "code"):
        return TtcMode.GENERAL
    return None


def ttc_parse_bool(s: str) -> bool | None:
    lo = s.strip().lower()
    if lo in ("true", "on", "1", "yes"):
        return True
    if lo in ("false", "off", "0", "no"):
        return False
    return None


def ttc_parse_effort_n(raw: str) -> dict[str, int]:
    """Parse effort-to-N mapping like `'low:1,medium:2,high:3,xhigh:4'` or `'low=1,high=3'`."""
    out: dict[str, int] = {}
    for item in raw.split(","):
        part = item.strip()
        if not part:
            continue
        sep = ":" if ":" in part else ("=" if "=" in part else None)
        if sep is None:
            raise ValueError(f"invalid ttc_effort_n entry {part!r}; expected effort:n")
        k, v = part.split(sep, 1)
        ek = k.strip().lower()
        if ek not in ("low", "medium", "high", "xhigh"):
            raise ValueError(
                f"invalid ttc_effort_n key {k!r}; must be one of low, medium, high, xhigh"
            )
        try:
            nv = int(v.strip())
        except ValueError as exc:
            raise ValueError(f"invalid ttc_effort_n integer for {ek!r}: {v!r}") from exc
        if not (1 <= nv <= 16):
            raise ValueError(f"ttc_effort_n[{ek!r}] must be in [1, 16], got {nv}")
        out[ek] = nv
    return out


def ttc_parse_json(body: dict[str, Any], out: TtcRequestOptions | None = None) -> TtcRequestOptions:
    """Parse optional JSON `"ttc"` field from a chat request body. Raises `ValueError` on invalid."""
    opts = out if out is not None else TtcRequestOptions()
    if "ttc" not in body or body["ttc"] is None:
        return opts
    val = body["ttc"]
    if isinstance(val, bool):
        if not val:
            opts.mode = TtcMode.OFF
            opts.n = 1
        else:
            opts.mode = TtcMode.AUTO
        return opts
    if not isinstance(val, dict):
        raise ValueError("ttc must be an object or boolean")

    if "n" in val and val["n"] is not None:
        nv = val["n"]
        if isinstance(nv, bool) or not isinstance(nv, int) or not (1 <= nv <= 16):
            raise ValueError("ttc.n must be an integer in [1, 16]")
        opts.n = int(nv)
    if "mode" in val and val["mode"] is not None:
        mv = val["mode"]
        if not isinstance(mv, str):
            raise ValueError("ttc.mode must be off, auto, math or general")
        parsed = ttc_parse_mode(mv)
        if parsed is None:
            raise ValueError("ttc.mode must be off, auto, math or general")
        opts.mode = parsed
    if "elastic" in val and val["elastic"] is not None:
        ev = val["elastic"]
        if not isinstance(ev, bool):
            raise ValueError("ttc.elastic must be boolean")
        opts.elastic = ev
    if "early_cancel" in val and val["early_cancel"] is not None:
        ecv = val["early_cancel"]
        if not isinstance(ecv, bool):
            raise ValueError("ttc.early_cancel must be boolean")
        opts.early_cancel = ecv
    return opts


def ttc_apply_headers(
    headers: dict[str, str],
    out: TtcRequestOptions | None = None,
) -> TtcRequestOptions:
    """Apply `X-TTC-*` HTTP headers ONLY to fields not already set by JSON body (JSON wins)."""
    opts = out if out is not None else TtcRequestOptions()
    lower_hdrs = {k.lower(): v for k, v in headers.items()}

    if TTC_HEADER_INTERNAL in lower_hdrs:
        ib = ttc_parse_bool(lower_hdrs[TTC_HEADER_INTERNAL])
        if ib:
            opts.internal = True

    if opts.n is None and TTC_HEADER_N in lower_hdrs:
        raw = lower_hdrs[TTC_HEADER_N].strip()
        try:
            nv = int(raw)
        except ValueError as exc:
            raise ValueError("X-TTC-N must be an integer in [1, 16]") from exc
        if not (1 <= nv <= 16):
            raise ValueError("X-TTC-N must be an integer in [1, 16]")
        opts.n = nv

    if opts.mode is None and TTC_HEADER_MODE in lower_hdrs:
        m = ttc_parse_mode(lower_hdrs[TTC_HEADER_MODE])
        if m is None:
            raise ValueError("X-TTC-Mode must be off, auto, math or general")
        opts.mode = m

    if opts.elastic is None and TTC_HEADER_ELASTIC in lower_hdrs:
        b = ttc_parse_bool(lower_hdrs[TTC_HEADER_ELASTIC])
        if b is None:
            raise ValueError("X-TTC-Elastic must be true or false")
        opts.elastic = b

    if opts.early_cancel is None and TTC_HEADER_EARLY_CANCEL in lower_hdrs:
        b = ttc_parse_bool(lower_hdrs[TTC_HEADER_EARLY_CANCEL])
        if b is None:
            raise ValueError("X-TTC-Early-Cancel must be true or false")
        opts.early_cancel = b

    return opts


def ttc_compute_elastic_n(ein: TtcElasticInput) -> int:
    """Exact 1-to-1 port of Radiance `ttc_compute_elastic_n` (`core/server/ttc.cpp:202-233`)."""
    req_n = max(1, min(16, int(ein.requested_n)))
    if req_n <= 1:
        return 1

    active = max(0, int(ein.active_seqs))
    if ein.max_ttc_seqs > 0:
        room = max(1, int(ein.max_ttc_seqs) - active)
        req_n = min(req_n, room)
        if req_n <= 1:
            return 1
    if not ein.elastic:
        return req_n

    # 1. KV free-page safety floor: evictable prefix cache counts as available headroom.
    if ein.kv_tokens_total > 0:
        held_live = max(0, int(ein.kv_tokens_used) - int(ein.kv_tokens_cached))
        avail = max(0, int(ein.kv_tokens_total) - held_live)
        free_ratio = float(avail) / float(ein.kv_tokens_total)
        if free_ratio < ein.kv_safety_floor:
            return 1
        if free_ratio < ein.kv_caution_floor:
            req_n = min(req_n, 2)

    # 2. Concurrency elasticity over max_ttc_seqs:
    #    - occupancy <= 0.25: full requested N
    #    - 0.25 < occupancy <= 0.55: step smoothly to <= 2
    #    - occupancy > 0.55: drop gracefully to N=1
    if ein.max_ttc_seqs > 0:
        occ = float(active) / float(ein.max_ttc_seqs)
        if occ > 0.55:
            return 1
        if occ > 0.25:
            req_n = min(req_n, 2)
    return max(1, req_n)


_MATH_LATEX_TOKENS = (
    "\\boxed",
    "\\frac",
    "\\sum",
    "\\sqrt",
    "\\binom",
    "\\int",
    "\\equiv",
    "\\pmod",
)

_MATH_PHRASES = (
    "find the value",
    "find the number",
    "find the remainder",
    "find the sum",
    "find the product",
    "find the maximum",
    "find the minimum",
    "find all ",
    "how many",
    "what is the probability",
    "what is the remainder",
    "divided by 1000",
    "modulo",
    "polynomial",
    "quadratic",
    "triangle",
    "integer",
    "integers",
    "positive real",
    "prime",
    "divisor",
    "equation",
    "inequality",
    "sequence",
    "permutation",
    "combination",
    "geometry",
    "prove that",
    "evaluate",
    "compute ",
    "solve for ",
    "aime",
    "final answer",
)


def ttc_classify_prompt_is_math(user_prompt: str) -> bool:
    """Exact 1-to-1 port of Radiance `ttc_classify_prompt_is_math`."""
    if not user_prompt:
        return False
    for tok in _MATH_LATEX_TOKENS:
        if tok in user_prompt:
            return True
    score = 2 if "$" in user_prompt else 0
    low = user_prompt.lower()
    for kw in _MATH_PHRASES:
        if kw in low:
            score += 1
            if score >= 2:
                return True
    return False


def ttc_resolve(
    server_cfg: TtcConfig,
    req_opt: TtcRequestOptions,
    *,
    reasoning_effort: str = "",
    tools_present: bool = False,
    multi_prompt_or_n: bool = False,
    is_chat_oai: bool = True,
    user_prompt: str = "",
    active_seqs: int = 0,
    kv_tokens_used: int = 0,
    kv_tokens_cached: int = 0,
    kv_tokens_total: int = 0,
    max_ttc_seqs_override: int | None = None,
) -> TtcResolved:
    """Exact 1-to-1 port of Radiance `ttc_resolve` (`core/server/ttc.cpp:269-327`)."""
    out = TtcResolved()
    if req_opt.internal:
        out.bypass_reason = "internal"
        return out
    if not is_chat_oai:
        out.bypass_reason = "non_chat"
        return out
    if tools_present:
        out.bypass_reason = "tools"
        return out
    if multi_prompt_or_n:
        out.bypass_reason = "multi_n"
        return out

    mode = req_opt.mode if req_opt.mode is not None else server_cfg.mode
    if req_opt.mode is None and mode == TtcMode.OFF and req_opt.n is not None and req_opt.n > 1:
        mode = TtcMode.AUTO
    if mode == TtcMode.OFF:
        out.bypass_reason = "off"
        return out

    want_n = server_cfg.max_n
    if reasoning_effort and server_cfg.effort_n:
        ek = reasoning_effort.strip().lower()
        if ek in server_cfg.effort_n:
            want_n = server_cfg.effort_n[ek]
    if req_opt.n is not None:
        want_n = req_opt.n
    if want_n <= 1:
        out.bypass_reason = "n<=1"
        return out

    out.elastic = req_opt.elastic if req_opt.elastic is not None else server_cfg.elastic
    out.early_cancel = (
        req_opt.early_cancel if req_opt.early_cancel is not None else server_cfg.early_cancel
    )

    max_seqs = (
        max_ttc_seqs_override if max_ttc_seqs_override is not None else server_cfg.max_ttc_seqs
    )
    ein = TtcElasticInput(
        requested_n=want_n,
        elastic=out.elastic,
        max_ttc_seqs=max_seqs,
        active_seqs=active_seqs,
        kv_tokens_used=kv_tokens_used,
        kv_tokens_cached=kv_tokens_cached,
        kv_tokens_total=kv_tokens_total,
        kv_safety_floor=server_cfg.kv_safety_floor,
        kv_caution_floor=server_cfg.kv_caution_floor,
    )
    eff_n = ttc_compute_elastic_n(ein)
    if eff_n <= 1:
        out.effective_n = 1
        out.mode = TtcMode.OFF
        out.bypass_reason = "elastic_clamped"
        return out

    out.effective_n = eff_n
    if mode == TtcMode.AUTO:
        out.mode = TtcMode.MATH if ttc_classify_prompt_is_math(user_prompt) else TtcMode.GENERAL
    else:
        out.mode = mode
    return out


def _extract_balanced_braces(s: str, open_brace: int) -> str | None:
    if open_brace >= len(s) or s[open_brace] != "{":
        return None
    depth = 0
    i = open_brace
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n and s[i + 1] in ("{", "}"):
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[open_brace + 1 : i]
        i += 1
    return None


def ttc_strip_think(text: str) -> str:
    """Strip `<think>...</think>` blocks (and implicit-open `...</think>`)."""
    out_parts: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        open_idx = text.find("<think>", pos)
        if open_idx == -1:
            if pos == 0:
                close_idx = text.find("</think>")
                if close_idx != -1:
                    return text[close_idx + 8 :]
            out_parts.append(text[pos:])
            break
        out_parts.append(text[pos:open_idx])
        close_idx = text.find("</think>", open_idx + 7)
        if close_idx == -1:
            break
        pos = close_idx + 8
    return "".join(out_parts)


def ttc_extract_math_answer(text: str) -> str:
    """Nested-brace-safe last `\\boxed{...}` / `\\fbox{...}` / `FINAL ANSWER:` extractor."""
    clean = ttc_strip_think(text)

    # 1. Last nested-brace-balanced \boxed{...} or \fbox{...}
    for cmd in ("\\boxed", "\\fbox"):
        last_boxed = ""
        clen = len(cmd)
        pos = 0
        while True:
            idx = clean.find(cmd, pos)
            if idx == -1:
                break
            b = idx + clen
            while b < len(clean) and clean[b] in (" ", "\t"):
                b += 1
            inner = _extract_balanced_braces(clean, b)
            if inner is not None:
                last_boxed = inner
            pos = idx + clen
        if last_boxed:
            return last_boxed

    # 2. Fallback: last `FINAL ANSWER:` / `Answer:` marker (case-insensitive)
    low = clean.lower()
    for mk in ("final answer:", "answer:"):
        last_marker = ""
        mlen = len(mk)
        pos = 0
        while True:
            idx = low.find(mk, pos)
            if idx == -1:
                break
            start = idx + mlen
            end = clean.find("\n", start)
            if end == -1:
                end = len(clean)
            line = clean[start:end].strip()
            if line:
                last_marker = line
            pos = end
        if last_marker:
            return last_marker
    return ""


def ttc_normalize_math_answer(raw: str) -> str:
    """Exact 1-to-1 port of Radiance `ttc_normalize_math_answer`."""
    s = raw.strip()
    if not s:
        return s

    # Unwrap outer $...$, $$...$$, \(...\), \[...\]
    while True:
        changed = False
        for l_tok, r_tok in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if len(s) >= len(l_tok) + len(r_tok) and s.startswith(l_tok) and s.endswith(r_tok):
                s = s[len(l_tok) : len(s) - len(r_tok)].strip()
                changed = True
                break
        if not changed:
            break

    # Unwrap outer \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}, \operatorname{...}
    for _ in range(3):
        changed = False
        for cmd in ("\\text", "\\mathrm", "\\mathbf", "\\textbf", "\\operatorname"):
            clen = len(cmd)
            if len(s) > clen + 2 and s.startswith(cmd) and s[clen] == "{":
                inner = _extract_balanced_braces(s, clen)
                if inner is not None and clen + 2 + len(inner) == len(s):
                    s = inner.strip()
                    changed = True
        if not changed:
            break

    for sub in ("\\left", "\\right", "\\,", "\\!", "\\;", "\\:", "\\ "):
        s = s.replace(sub, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")

    while s and s[-1] in (".", ",", ";"):
        s = s[:-1].strip()

    s = " ".join(s.split())

    # Canonicalize pure integers with optional sign, thousands commas, leading zeros
    if s:
        i = 0
        neg = False
        if s[0] in ("+", "-"):
            neg = s[0] == "-"
            i = 1
        digits_chars: list[str] = []
        valid_int = True
        for ch in s[i:]:
            if ch.isdigit():
                digits_chars.append(ch)
            elif ch == ",":
                continue
            else:
                valid_int = False
                break
        if valid_int and digits_chars:
            digits = "".join(digits_chars).lstrip("0") or "0"
            if digits == "0":
                return "0"
            return ("-" + digits) if neg else digits

    # Lowercase plain ASCII letters outside LaTeX commands
    out_chars: list[str] = []
    in_cmd = False
    for ch in s:
        if ch == "\\":
            in_cmd = True
            out_chars.append(ch)
            continue
        if in_cmd:
            if not ch.isalpha():
                in_cmd = False
            out_chars.append(ch)
            continue
        out_chars.append(ch.lower())
    return "".join(out_chars)


def ttc_check_math_majority(
    branches: list[TtcBranchSnapshot],
    total_n: int,
) -> TtcConsensusResult:
    """Evaluate strict majority (`>= total_n // 2 + 1`) across completed branches."""
    res = TtcConsensusResult()
    if total_n <= 0:
        return res
    needed = (total_n // 2) + 1

    buckets: dict[str, list[int]] = {}
    for i, b in enumerate(branches):
        if not b.closed or b.cancelled or b.error:
            continue
        ans = b.extracted if b.extracted else ttc_normalize_math_answer(ttc_extract_math_answer(b.content))
        if not ans:
            continue
        buckets.setdefault(ans, []).append(i)

    res.distinct_count = len(buckets)
    best_ans = ""
    best_cnt = 0
    for ans in sorted(buckets.keys()):
        cnt = len(buckets[ans])
        if cnt > best_cnt:
            best_cnt = cnt
            best_ans = ans

    res.majority_count = best_cnt
    if best_cnt >= needed and best_ans:
        res.has_majority = True
        res.winning_answer = best_ans
        idxs = buckets[best_ans]
        win = idxs[0]
        for idx in idxs[1:]:
            a = branches[win]
            b = branches[idx]
            if b.finished_stop and not a.finished_stop:
                win = idx
            elif b.finished_stop == a.finished_stop and len(b.content) < len(a.content):
                win = idx
        res.winner_index = win
    return res


def ttc_build_judge_prompt(
    mode: TtcMode,
    user_prompt: str,
    candidates: list[TtcJudgeCandidate],
) -> str:
    """Exact 1-to-1 port of Radiance `ttc_build_judge_prompt`."""

    def _clip(s: str, max_chars: int) -> str:
        if len(s) <= max_chars:
            return s
        head = max_chars // 2
        tail = max_chars - head
        return s[:head] + "\n...[truncated]...\n" + s[-tail:]

    parts: list[str] = []
    if mode == TtcMode.MATH:
        parts.append(
            "You are a strict mathematical verification judge. Multiple candidate solutions "
            "disagreed on the problem below. Verify the reasoning and arithmetic of each "
            "candidate carefully and select the single most mathematically sound candidate.\n\n"
            f"### Problem\n{_clip(user_prompt, 2400)}\n\n"
            "### Candidates\n"
        )
        for i, cand in enumerate(candidates, start=1):
            hdr = f"#### Candidate {i}"
            if cand.answer_label:
                hdr += f" (extracted answer: {cand.answer_label})"
            parts.append(f"{hdr}\n{_clip(ttc_strip_think(cand.text), 2400)}\n\n")
        parts.append(
            "Respond concisely and end your response with a single line strictly in the format:\n"
            f"WINNER: <number from 1 to {len(candidates)}>\n"
        )
    else:
        parts.append(
            "You are a rigorous solution critic. Compare the candidate responses to the user "
            "request below for correctness, completeness, code/format quality, and adherence to "
            "instructions. Pick the single best candidate.\n\n"
            f"### User Request\n{_clip(user_prompt, 2400)}\n\n"
            "### Candidates\n"
        )
        for i, cand in enumerate(candidates, start=1):
            parts.append(f"#### Candidate {i}\n{_clip(ttc_strip_think(cand.text), 2400)}\n\n")
        parts.append(
            "End your response with a single line strictly in the format:\n"
            f"WINNER: <number from 1 to {len(candidates)}>\n"
        )
    return "".join(parts)


def ttc_parse_judge_winner(judge_text: str, n_candidates: int) -> int:
    """Parse 0-based winner index `[0, n_candidates)` from judge output, or `-1` if malformed."""
    if n_candidates <= 0:
        return -1
    clean = ttc_strip_think(judge_text)
    low = clean.lower()

    found = -1
    pos = 0
    while True:
        idx = low.find("winner", pos)
        if idx == -1:
            break
        p = idx + 6
        while p < len(clean) and clean[p] in (" ", "\t", ":", "#", "*", "["):
            p += 1
        if low[p : p + 9] == "candidate":
            p += 9
            while p < len(clean) and clean[p] in (" ", "\t", "#"):
                p += 1
        if p < len(clean) and clean[p].isdigit():
            val = 0
            while p < len(clean) and clean[p].isdigit() and val < 1000:
                val = val * 10 + (ord(clean[p]) - ord("0"))
                p += 1
            if 1 <= val <= n_candidates:
                found = val - 1
        pos = idx + 6
    if found >= 0:
        return found

    # Fallback: last non-empty line is strictly `[Candidate] <k>`
    tail = clean.strip()
    if "\n" in tail:
        tail = tail.rsplit("\n", 1)[-1].strip()
    tail = tail.lstrip("*#[").rstrip("*.]").strip()
    if tail.lower().startswith("candidate"):
        tail = tail[9:].strip()
        if tail and tail[0] in (":", "#"):
            tail = tail[1:].strip()
    if tail and tail.isdigit():
        val = int(tail)
        if 1 <= val <= n_candidates:
            return val - 1
    return -1


# ---------------------------------------------------------------------------
# Live In-Flight Active-Branch Tracker (Thread & Asyncio Safe)
# ---------------------------------------------------------------------------


class TtcTracker:
    """Tracks live in-flight active sequences/branches for Elastic `N` admission."""

    def __init__(
        self,
        *,
        kv_metrics_fn: Callable[[], tuple[int, int, int]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._active_seqs: int = 0
        self._kv_metrics_fn = kv_metrics_fn

    @property
    def active_seqs(self) -> int:
        with self._lock:
            return self._active_seqs

    def acquire(self, count: int = 1) -> int:
        with self._lock:
            self._active_seqs += max(0, int(count))
            return self._active_seqs

    def release(self, count: int = 1) -> int:
        with self._lock:
            self._active_seqs = max(0, self._active_seqs - max(0, int(count)))
            return self._active_seqs

    def kv_snapshot(self) -> tuple[int, int, int]:
        """Return `(kv_tokens_used, kv_tokens_cached, kv_tokens_total)`."""
        if self._kv_metrics_fn is None:
            return 0, 0, 0
        try:
            u, c, t = self._kv_metrics_fn()
            return int(u), int(c), int(t)
        except Exception:
            return 0, 0, 0


# ---------------------------------------------------------------------------
# Native In-Process ASGI Parallel TTC Orchestrator (Zero External Proxy!)
# ---------------------------------------------------------------------------


def extract_user_prompt_from_chat_payload(payload: dict[str, Any]) -> str:
    """Extract the last user message text for math classification & judge context."""
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return ""
    for msg in reversed(msgs):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                texts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                return "\n".join(t for t in texts if t)
    return ""


def _extract_choice_content(resp_json: dict[str, Any]) -> tuple[str, str, bool]:
    """Return `(content, reasoning_content, finished_stop)` from an OpenAI chat completion."""
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", "", False
    ch = choices[0] if isinstance(choices[0], dict) else {}
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str(ch.get("finish_reason") or "")
    finished_stop = finish_reason in ("stop", "stop_sequence")
    return content, reasoning, finished_stop


async def _invoke_inner_asgi(
    app: Any,
    base_scope: dict[str, Any],
    payload: dict[str, Any],
    cancel_event: asyncio.Event,
) -> tuple[int, dict[str, Any] | None, str | None]:
    """Execute one sub-request directly through the inner ASGI app (in-process, zero HTTP proxy!).

    When `cancel_event` is triggered (e.g. sibling majority early cancel or client disconnect),
    subsequent `receive()` calls return `{"type": "http.disconnect"}` immediately so vLLM's
    `request.is_disconnected()` aborts the running sequence on `EngineCore` right away!
    """
    raw_body = json.dumps(payload).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = []
    for k, v in base_scope.get("headers", []):
        kl = k.lower()
        if kl in (
            b"content-length",
            b"x-ttc-n",
            b"x-ttc-mode",
            b"x-ttc-elastic",
            b"x-ttc-early-cancel",
            b"x-ttc-internal",
        ):
            continue
        headers.append((k, v))
    headers.append((b"content-length", str(len(raw_body)).encode("ascii")))
    headers.append((b"x-ttc-internal", b"1"))

    sub_scope = dict(base_scope)
    sub_scope["headers"] = headers

    body_sent = False

    async def _sub_receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await cancel_event.wait()
        return {"type": "http.disconnect"}

    status_code = 500
    body_chunks: list[bytes] = []

    async def _sub_send(message: dict[str, Any]) -> None:
        nonlocal status_code
        mtype = message.get("type")
        if mtype == "http.response.start":
            status_code = int(message.get("status", 500))
        elif mtype == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                body_chunks.append(chunk)

    try:
        await app(sub_scope, _sub_receive, _sub_send)
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    except Exception as exc:
        return 500, None, str(exc)

    raw_out = b"".join(body_chunks)
    if status_code != 200:
        return status_code, None, raw_out.decode("utf-8", errors="replace")[:300]
    try:
        return 200, json.loads(raw_out.decode("utf-8")), None
    except Exception as exc:
        return 500, None, f"invalid JSON from inner ASGI app: {exc}"


def _collect_judge_candidates(
    mode: TtcMode,
    snaps: list[TtcBranchSnapshot],
) -> list[TtcJudgeCandidate]:
    """Deduplicate math candidates by normalized answer; keep all completed general candidates."""
    cands: list[TtcJudgeCandidate] = []
    if mode == TtcMode.MATH:
        by_ans: dict[str, int] = {}
        for i, s in enumerate(snaps):
            if not s.closed or s.cancelled or s.error or not s.content:
                continue
            key = s.extracted or f"__unparsed_{i}"
            if key not in by_ans:
                by_ans[key] = i
            else:
                prev = snaps[by_ans[key]]
                if s.finished_stop and not prev.finished_stop:
                    by_ans[key] = i
                elif s.finished_stop == prev.finished_stop and len(s.content) < len(prev.content):
                    by_ans[key] = i
        for key, idx in by_ans.items():
            label = "" if key.startswith("__unparsed_") else key
            cands.append(TtcJudgeCandidate(branch_index=idx, answer_label=label, text=snaps[idx].content))
    else:
        for i, s in enumerate(snaps):
            if not s.closed or s.cancelled or s.error or not s.content:
                continue
            cands.append(TtcJudgeCandidate(branch_index=i, answer_label="", text=s.content))
    return cands


def _pick_fallback_branch(snaps: list[TtcBranchSnapshot]) -> int:
    for i, s in enumerate(snaps):
        if s.closed and not s.cancelled and not s.error and s.finished_stop and s.content:
            return i
    for i, s in enumerate(snaps):
        if s.closed and not s.cancelled and not s.error and s.content:
            return i
    return 0


def _sum_usage(
    snaps: list[TtcBranchSnapshot],
    judge_resp: dict[str, Any] | None,
) -> dict[str, int]:
    """Sum token usage across all branches + optional judge call (1-to-1 Radiance PR #772)."""
    prompt_tokens = 0
    completion_tokens = 0
    prompt_seen = False
    for s in snaps:
        if not s.raw_response:
            continue
        u = s.raw_response.get("usage")
        if not isinstance(u, dict):
            continue
        if not prompt_seen:
            prompt_tokens += int(u.get("prompt_tokens", 0) or 0)
            prompt_seen = True
        completion_tokens += int(u.get("completion_tokens", 0) or 0)

    if judge_resp is not None and isinstance(judge_resp.get("usage"), dict):
        ju = judge_resp["usage"]
        prompt_tokens += int(ju.get("prompt_tokens", 0) or 0)
        completion_tokens += int(ju.get("completion_tokens", 0) or 0)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class TtcOrchestrator:
    """Executes native KV-shared parallel TTC branches + early cancel + 1-shot internal judge."""

    def __init__(
        self,
        app: Any,
        config: TtcConfig,
        tracker: TtcTracker,
    ) -> None:
        self.app = app
        self.config = config
        self.tracker = tracker

    def _make_branch_payload(
        self,
        base_payload: dict[str, Any],
        branch_idx: int,
    ) -> dict[str, Any]:
        p = copy.deepcopy(base_payload)
        p.pop("ttc", None)
        p["stream"] = False
        p.pop("stream_options", None)
        p["n"] = 1
        raw_seed = base_payload.get("seed")
        base_seed = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else 42
        p["seed"] = base_seed + branch_idx
        return p

    def _make_judge_payload(
        self,
        base_payload: dict[str, Any],
        mode: TtcMode,
        user_prompt: str,
        candidates: list[TtcJudgeCandidate],
    ) -> dict[str, Any]:
        judge_prompt = ttc_build_judge_prompt(mode, user_prompt, candidates)
        jp: dict[str, Any] = {
            "model": base_payload.get("model", ""),
            "messages": [{"role": "user", "content": judge_prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": False,
            "n": 1,
            # Base stock model, non-recursive, zero caller grammar constraint!
            "vllm_xargs": {"control_vector": "off"},
        }
        return jp

    async def run_branches_and_select(
        self,
        base_scope: dict[str, Any],
        base_payload: dict[str, Any],
        resolved: TtcResolved,
        user_prompt: str,
        *,
        progress_cb: Callable[[str], Any] | None = None,
        client_disconnect_event: asyncio.Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Run `resolved.effective_n` shared-prefix branches with instant majority cancellation
        and optional 1-shot judge. Returns `(final_response_json, telemetry_headers)`."""
        n = resolved.effective_n
        snaps = [TtcBranchSnapshot(index=i) for i in range(n)]
        cancel_events = [asyncio.Event() for _ in range(n)]
        released_flags = [False] * n
        self.tracker.acquire(n)

        def _release_one(idx: int) -> None:
            if not released_flags[idx]:
                released_flags[idx] = True
                self.tracker.release(1)

        async def _run_branch(idx: int) -> tuple[int, int, dict[str, Any] | None, str | None]:
            try:
                bp = self._make_branch_payload(base_payload, idx)
                status, data, err = await _invoke_inner_asgi(
                    self.app, base_scope, bp, cancel_events[idx]
                )
                return idx, status, data, err
            finally:
                _release_one(idx)

        tasks: dict[asyncio.Task[Any], int] = {
            asyncio.create_task(_run_branch(i)): i for i in range(n)
        }
        pending: set[asyncio.Task[Any]] = set(tasks.keys())

        early_stopped = False
        early_cons = TtcConsensusResult()
        cancelled_branches = 0

        try:
            while pending:
                if client_disconnect_event is not None and client_disconnect_event.is_set():
                    for t in pending:
                        idx = tasks[t]
                        cancel_events[idx].set()
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    raise asyncio.CancelledError("client disconnected during TTC branches")

                done, pending = await asyncio.wait(
                    pending,
                    timeout=self.config.keepalive_interval_s if progress_cb is not None else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    if progress_cb is not None:
                        res_cb = progress_cb(": ttc\n\n")
                        if asyncio.iscoroutine(res_cb):
                            await res_cb
                    continue

                newly_closed = False
                for t in done:
                    idx = tasks[t]
                    s = snaps[idx]
                    s.closed = True
                    newly_closed = True
                    try:
                        _, status, data, err = t.result()
                    except asyncio.CancelledError:
                        s.cancelled = True
                        continue
                    except Exception as exc:
                        s.error = str(exc)
                        continue
                    if status != 200 or data is None:
                        s.error = err or f"HTTP {status}"
                        continue
                    s.raw_response = data
                    content, _reasoning, finished_stop = _extract_choice_content(data)
                    s.content = content
                    s.finished_stop = finished_stop
                    if resolved.mode == TtcMode.MATH:
                        s.extracted = ttc_normalize_math_answer(ttc_extract_math_answer(content))

                # Instant async sibling cancellation upon strict majority (>= N//2 + 1)!
                if (
                    newly_closed
                    and resolved.mode == TtcMode.MATH
                    and resolved.early_cancel
                    and not early_stopped
                    and pending
                ):
                    cons = ttc_check_math_majority(snaps, n)
                    if cons.has_majority:
                        early_stopped = True
                        early_cons = cons
                        to_cancel = list(pending)
                        pending = set()
                        for t in to_cancel:
                            cidx = tasks[t]
                            cancel_events[cidx].set()
                            t.cancel()
                            snaps[cidx].closed = True
                            snaps[cidx].cancelled = True
                            cancelled_branches += 1
                        await asyncio.gather(*to_cancel, return_exceptions=True)
                        break
        finally:
            # Guarantee every tracker slot is always released even on errors/cancellation
            for i in range(n):
                cancel_events[i].set()
                _release_one(i)

        # ---- Winner selection: majority consensus OR 1-shot non-recursive internal judge ----
        winner_idx = 0
        judge_calls = 0
        judge_resp: dict[str, Any] | None = None
        strategy = ""

        if early_stopped:
            winner_idx = early_cons.winner_index
            strategy = "math_majority"
        elif resolved.mode == TtcMode.MATH:
            cons = ttc_check_math_majority(snaps, n)
            if cons.has_majority:
                winner_idx = cons.winner_index
                strategy = "math_majority"

        if not strategy:
            candidates = _collect_judge_candidates(resolved.mode, snaps)
            if len(candidates) <= 1:
                winner_idx = (
                    candidates[0].branch_index if candidates else _pick_fallback_branch(snaps)
                )
                strategy = "math_single" if resolved.mode == TtcMode.MATH else "general_single"
            else:
                if progress_cb is not None:
                    res_cb = progress_cb(": ttc-judge\n\n")
                    if asyncio.iscoroutine(res_cb):
                        await res_cb
                judge_calls = 1
                self.tracker.acquire(1)
                j_cancel = asyncio.Event()
                try:
                    jp = self._make_judge_payload(base_payload, resolved.mode, user_prompt, candidates)
                    j_status, j_data, _j_err = await _invoke_inner_asgi(
                        self.app, base_scope, jp, j_cancel
                    )
                finally:
                    self.tracker.release(1)

                if j_status == 200 and j_data is not None:
                    judge_resp = j_data
                    j_content, _, _ = _extract_choice_content(j_data)
                    picked = ttc_parse_judge_winner(j_content, len(candidates))
                    if 0 <= picked < len(candidates):
                        winner_idx = candidates[picked].branch_index
                        strategy = "math_judge" if resolved.mode == TtcMode.MATH else "general_judge"
                    else:
                        winner_idx = candidates[0].branch_index
                        strategy = (
                            "math_judge_fallback"
                            if resolved.mode == TtcMode.MATH
                            else "general_judge_fallback"
                        )
                else:
                    winner_idx = candidates[0].branch_index
                    strategy = (
                        "math_fallback" if resolved.mode == TtcMode.MATH else "general_fallback"
                    )

        if not (0 <= winner_idx < n) or snaps[winner_idx].raw_response is None:
            winner_idx = _pick_fallback_branch(snaps)

        winner_raw = snaps[winner_idx].raw_response
        if winner_raw is None:
            # All branches failed: propagate first error cleanly
            first_err = next((s.error for s in snaps if s.error), "all TTC branches failed")
            raise RuntimeError(first_err)

        final_body = copy.deepcopy(winner_raw)
        final_body["usage"] = _sum_usage(snaps, judge_resp)

        telemetry = {
            "X-TTC-Effective-N": str(n),
            "X-TTC-Strategy": strategy,
            "X-TTC-Cancelled": str(cancelled_branches),
            "X-TTC-Winner": str(winner_idx),
            "X-TTC-Judge-Calls": str(judge_calls),
        }
        return final_body, telemetry

    async def handle_streaming_asgi(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
        base_payload: dict[str, Any],
        resolved: TtcResolved,
        user_prompt: str,
    ) -> None:
        """Stream SSE immediately with keepalives, `: ttc-meta`, OpenAI chunks, usage, and `[DONE]`."""
        stream_strategy = "math_streaming" if resolved.mode == TtcMode.MATH else "general_streaming"
        resp_headers = [
            (b"content-type", b"text/event-stream; charset=utf-8"),
            (b"cache-control", b"no-cache"),
            (b"connection", b"keep-alive"),
            (b"x-accel-buffering", b"no"),
            (b"x-ttc-effective-n", str(resolved.effective_n).encode("ascii")),
            (b"x-ttc-strategy", stream_strategy.encode("ascii")),
            (b"access-control-expose-headers", ", ".join(TTC_CORS_EXPOSE_HEADERS).encode("ascii")),
        ]
        await send({"type": "http.response.start", "status": 200, "headers": resp_headers})

        disconnect_ev = asyncio.Event()

        async def _watch_disconnect() -> None:
            try:
                while not disconnect_ev.is_set():
                    msg = await receive()
                    if msg.get("type") == "http.disconnect":
                        disconnect_ev.set()
                        return
            except Exception:
                return

        watcher = asyncio.create_task(_watch_disconnect())

        async def _emit(chunk: str) -> None:
            await send({"type": "http.response.body", "body": chunk.encode("utf-8"), "more_body": True})

        try:
            final_body, telemetry = await self.run_branches_and_select(
                scope,
                base_payload,
                resolved,
                user_prompt,
                progress_cb=_emit,
                client_disconnect_event=disconnect_ev,
            )

            meta_line = (
                f": ttc-meta effective_n={telemetry['X-TTC-Effective-N']} "
                f"strategy={telemetry['X-TTC-Strategy']} "
                f"winner={telemetry['X-TTC-Winner']} "
                f"cancelled={telemetry['X-TTC-Cancelled']} "
                f"judge_calls={telemetry['X-TTC-Judge-Calls']}\n\n"
            )
            await _emit(meta_line)

            cid = str(final_body.get("id") or f"chatcmpl-ttc-{uuid.uuid4().hex[:12]}")
            created = int(final_body.get("created") or int(time.time()))
            model = str(final_body.get("model") or base_payload.get("model", ""))
            choices = final_body.get("choices") or []
            ch0 = choices[0] if choices and isinstance(choices[0], dict) else {}
            msg0 = ch0.get("message") if isinstance(ch0.get("message"), dict) else {}
            content = str(msg0.get("content") or "")
            reasoning = msg0.get("reasoning_content")
            finish_reason = ch0.get("finish_reason") or "stop"

            # 1. Role/start chunk
            first_delta: dict[str, Any] = {"role": "assistant", "content": ""}
            if reasoning is not None:
                first_delta["reasoning_content"] = ""
            chunk_start = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": first_delta, "finish_reason": None}],
            }
            await _emit(f"data: {json.dumps(chunk_start)}\n\n")

            # 2. Optional reasoning_content chunk
            if reasoning:
                chunk_r = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"reasoning_content": str(reasoning)}, "finish_reason": None}
                    ],
                }
                await _emit(f"data: {json.dumps(chunk_r)}\n\n")

            # 3. Content chunk
            if content:
                chunk_c = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                }
                await _emit(f"data: {json.dumps(chunk_c)}\n\n")

            # 4. Final finish_reason chunk
            chunk_end = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            await _emit(f"data: {json.dumps(chunk_end)}\n\n")

            # 5. Summed usage chunk when requested via stream_options.include_usage
            stream_opts = base_payload.get("stream_options")
            include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage"))
            if include_usage and isinstance(final_body.get("usage"), dict):
                chunk_u = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": final_body["usage"],
                }
                await _emit(f"data: {json.dumps(chunk_u)}\n\n")

            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
        except asyncio.CancelledError:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except Exception as exc:
            err_payload = {"error": {"message": str(exc), "type": "server_error", "code": 500}}
            await _emit(f"data: {json.dumps(err_payload)}\n\n")
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
        finally:
            disconnect_ev.set()
            watcher.cancel()
            try:
                await watcher
            except BaseException:
                pass
