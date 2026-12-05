# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request, per-slot, and multi-slot state management for vllm_cast_v3.

Implements:
- Radiance-compatible slot registry (`ControlVectorRegistry`) supporting named
  `project`, conditional-`project` (`65d3d0c1`), `add`, and `cast` (`auto`)
  slots, multi-slot stacking (`["auto", "refusal"]`, `["auto", "auto-refusal"]`),
  default slot toggling, and live upload/retune/delete.
- Per-request phase state machine (`prefill`, `<think>` early/late ramp, `out`,
  `reroute_on_think_close`, `post_tool_token`).
- Isolated per-slot latched routing state (`cast_seq_route`, `cast_ood_dist`),
  isolated conditional projection latched state (`cond_active[req_slot, cvec_slot]`,
  `cond_score[req_slot, cvec_slot]`), and commit-only speculative-rollback-exact
  Leaky-PID state (`pid_state[req_slot, K, 2]`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

from .fence_guard import CastFenceState, CastFenceVocab, cast_build_fence_vocab
from .hats_reader import is_hats_bytes
from .loader import (
    K_CAST_MAX_SEQ_SLOTS,
    K_CAST_MAX_TOKEN_GATES,
    K_CAST_THINK_MAX_SEQ,
    K_CVEC_MAX_SLOTS,
    K_CVEC_MAX_STACK,
    CastBundle,
    CastThinkExitConfig,
    ControlVector,
    CvecMode,
    CvecTune,
    combine_salts,
    control_vector_name_ok,
    load_control_vector,
    retune_control_vector,
)

DEFAULT_SLOT_NAME = "default"
AUTO_SLOT_NAME = "auto"

# Phase codes matching Radiance `core/sched/derive.cpp` d_cast_on_rows:
PHASE_NONE = 0
PHASE_ROUTE_PREFILL_LAST = 1
PHASE_THINK_EARLY = 2
PHASE_THINK_LATE = 3
PHASE_OUTPUT = 4
PHASE_ROUTE_PREFILL_LAST_OUT = 5
PHASE_REROUTE_THINK_CLOSE = 6

# Conditional projection phase codes matching `d_projection_on_rows_cond`:
COND_PHASE_UNCOND = 0
COND_PHASE_EARLY_PREFILL = 1
COND_PHASE_PREFILL_LAST = 2
COND_PHASE_DECODE = 3


@dataclass
class ReasoningConfig:
    """Single-token or multi-token BPE `<think>` / `</think>` phase tracking config.

    Mirrors Radiance `ReasoningSpan` (`core/rad_core.h`, `dd18eef6`): supports both
    special single-token IDs (`open_token_id` / `close_token_id`) and multi-token BPE
    sequences (`open_seq` / `close_seq`, up to 8 tokens) with boundary-glued first/last
    variant IDs (e.g., `>\\n`, `>\\n\\n`, `\\n</`).
    """

    open_token_id: int | None = None
    close_token_id: int | None = None
    starts_open: bool = False
    enabled: bool = True
    open_seq: tuple[int, ...] = ()
    close_seq: tuple[int, ...] = ()
    open_first_alt: tuple[int, ...] = ()
    open_last_alt: tuple[int, ...] = ()
    close_first_alt: tuple[int, ...] = ()
    close_last_alt: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.open_seq:
            self.open_seq = tuple(int(x) for x in self.open_seq[:K_CAST_THINK_MAX_SEQ])
            if len(self.open_seq) == 1 and self.open_token_id is None:
                self.open_token_id = self.open_seq[0]
        elif self.open_token_id is not None and int(self.open_token_id) >= 0:
            self.open_token_id = int(self.open_token_id)
            self.open_seq = (self.open_token_id,)

        if self.close_seq:
            self.close_seq = tuple(int(x) for x in self.close_seq[:K_CAST_THINK_MAX_SEQ])
            if len(self.close_seq) == 1 and self.close_token_id is None:
                self.close_token_id = self.close_seq[0]
        elif self.close_token_id is not None and int(self.close_token_id) >= 0:
            self.close_token_id = int(self.close_token_id)
            self.close_seq = (self.close_token_id,)

        self.open_first_alt = tuple(int(x) for x in self.open_first_alt)
        self.open_last_alt = tuple(int(x) for x in self.open_last_alt)
        self.close_first_alt = tuple(int(x) for x in self.close_first_alt)
        self.close_last_alt = tuple(int(x) for x in self.close_last_alt)

    def effective_open_seq(self) -> tuple[int, ...]:
        if self.open_seq:
            return self.open_seq
        if self.open_token_id is not None and self.open_token_id >= 0:
            return (int(self.open_token_id),)
        return ()

    def effective_close_seq(self) -> tuple[int, ...]:
        if self.close_seq:
            return self.close_seq
        if self.close_token_id is not None and self.close_token_id >= 0:
            return (int(self.close_token_id),)
        return ()

    def has_open_seq(self) -> bool:
        return len(self.effective_open_seq()) > 0

    def has_close_seq(self) -> bool:
        return len(self.effective_close_seq()) > 0

    def matches_open_pos(self, idx: int, tok: int) -> bool:
        seq = self.effective_open_seq()
        if idx < 0 or idx >= len(seq):
            return False
        if tok == seq[idx]:
            return True
        if idx == 0 and tok in self.open_first_alt:
            return True
        if idx == len(seq) - 1 and tok in self.open_last_alt:
            return True
        return False

    def matches_close_pos(self, idx: int, tok: int) -> bool:
        seq = self.effective_close_seq()
        if idx < 0 or idx >= len(seq):
            return False
        if tok == seq[idx]:
            return True
        if idx == 0 and tok in self.close_first_alt:
            return True
        if idx == len(seq) - 1 and tok in self.close_last_alt:
            return True
        return False

    @property
    def known(self) -> bool:
        return self.enabled and self.has_close_seq()


def cast_resolve_think_sequences(
    tokenizer: Any,
    *,
    open_text: str = "<think>",
    close_text: str = "</think>",
    explicit_open: tuple[int, ...] | list[int] = (),
    explicit_close: tuple[int, ...] | list[int] = (),
    starts_open: bool = False,
) -> ReasoningConfig:
    """Resolve single- or multi-token BPE `<think>` / `</think>` sequences + boundary variants.

    1-to-1 port of Radiance `dd18eef6` `probe_variant`: detects canonical token sequences
    for `<think>` and `</think>` plus BPE boundary-glued variants (`>\\n`, `>\\n\\n`, `\\n</`,
    `> `, etc.) so models whose tokenizer glues `>` with trailing newlines still cleanly
    track reasoning spans and Stage-2 force-close state.
    """

    def _encode_raw(text: str) -> list[int]:
        if tokenizer is None:
            return []
        enc = getattr(tokenizer, "encode", None)
        if not callable(enc):
            return []
        try:
            res = enc(text, add_special_tokens=False)
        except TypeError:
            res = enc(text)
        return [int(x) for x in res] if res is not None else []

    def _resolve_canonical(tag: str, explicit: tuple[int, ...] | list[int]) -> tuple[int, ...]:
        if explicit:
            return tuple(int(x) for x in explicit[:K_CAST_THINK_MAX_SEQ] if int(x) >= 0)
        if tokenizer is None or not tag:
            return ()
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if callable(conv):
            try:
                tid = conv(tag)
                if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
                    return (int(tid),)
            except Exception:
                pass
        toks = _encode_raw(tag)
        if 1 <= len(toks) <= K_CAST_THINK_MAX_SEQ:
            return tuple(toks)
        return ()

    # Standalone whitespace/newline token IDs that BPE emits when NOT glued to tag boundaries
    ws_standalone: set[int] = set()
    for ws in ("\n", "\n\n", " "):
        w_ids = _encode_raw(ws)
        if len(w_ids) == 1:
            ws_standalone.add(w_ids[0])

    def _probe_variants(tag: str, canonical: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not canonical or tokenizer is None or not tag:
            return (), ()
        clen = len(canonical)
        first_alts: list[int] = []
        last_alts: list[int] = []
        variants = (
            tag + "\n",
            tag + "\n\n",
            tag + " ",
            "\n" + tag,
            "\n\n" + tag,
            " " + tag,
            "\n" + tag + "\n",
            "\n" + tag + "\n\n",
        )
        for v in variants:
            toks = _encode_raw(v)
            if not toks:
                continue
            # Strip unglued standalone leading/trailing whitespace tokens
            while len(toks) > clen and toks[0] in ws_standalone:
                toks.pop(0)
            while len(toks) > clen and toks[-1] in ws_standalone:
                toks.pop()
            if len(toks) != clen:
                continue
            if clen == 1:
                if toks[0] != canonical[0] and toks[0] not in last_alts and len(last_alts) < 8:
                    last_alts.append(toks[0])
                continue
            # Interior tokens must match canonical[1:-1] exactly
            if tuple(toks[1:-1]) != canonical[1:-1]:
                continue
            if toks[0] != canonical[0] and toks[0] not in first_alts and len(first_alts) < 8:
                first_alts.append(toks[0])
            if toks[-1] != canonical[-1] and toks[-1] not in last_alts and len(last_alts) < 8:
                last_alts.append(toks[-1])
        return tuple(first_alts), tuple(last_alts)

    open_seq = _resolve_canonical(open_text, explicit_open)
    close_seq = _resolve_canonical(close_text, explicit_close)
    o_fa, o_la = _probe_variants(open_text, open_seq)
    c_fa, c_la = _probe_variants(close_text, close_seq)

    return ReasoningConfig(
        open_token_id=open_seq[0] if len(open_seq) == 1 else None,
        close_token_id=close_seq[0] if len(close_seq) == 1 else None,
        starts_open=starts_open,
        enabled=True,
        open_seq=open_seq,
        close_seq=close_seq,
        open_first_alt=o_fa,
        open_last_alt=o_la,
        close_first_alt=c_fa,
        close_last_alt=c_la,
    )


def _advance_kmp_prefix(
    seq_len: int,
    match_fn: Any,
    hist: list[int],
    tok: int,
) -> tuple[int, bool]:
    """KMP-style rolling prefix matcher supporting multi-token BPE tags & boundary alts."""
    if seq_len <= 0:
        hist.clear()
        return 0, False
    if seq_len == 1:
        hist.clear()
        return 0, bool(match_fn(0, tok))

    window = (hist + [int(tok)])[-seq_len:]
    if len(window) == seq_len and all(match_fn(i, window[i]) for i in range(seq_len)):
        hist.clear()
        return 0, True

    max_k = min(len(window), seq_len - 1)
    for k in range(max_k, 0, -1):
        start = len(window) - k
        if all(match_fn(i, window[start + i]) for i in range(k)):
            hist[:] = window[start:]
            return k, False

    hist.clear()
    return 0, False


@dataclass
class RequestControlSpec:
    """Resolved per-request control-vector specification (up to 3 stacked slots + optional CAST)."""

    use_cast: bool = False
    cast_slot_name: str | None = None
    # Ordered list of up to K_CVEC_MAX_STACK (3) non-CAST slot names (add/project/cond-project)
    stack_slots: list[str] = field(default_factory=list)
    salt: int = 0


@dataclass
class RequestState:
    """Mutable per-request state keyed by request ID and dense sequence slot index."""

    req_id: str
    card: int  # dense slot index in 0..max_seq_slots-1
    spec: RequestControlSpec
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    req_max_tokens: int = 0
    reasoning_effort: str = ""
    cast_suppress_steer: bool = False
    cast_continued_text: str = ""

    # Cached reasoning phase state updated strictly on committed tokens:
    in_think: bool = False
    think_body_tokens: int = 0
    just_closed_think: bool = False
    think_done: bool = False
    prompt_closed_think: bool = False
    output_start: int = 0

    # Multi-token BPE rolling prefix match state + Stage-2 deterministic force-close tracking:
    open_matched: int = 0
    close_matched: int = 0
    open_hist: list[int] = field(default_factory=list)
    close_hist: list[int] = field(default_factory=list)
    think_exit_force_pos: int = 0
    last_think_exit_full_force: bool = False
    last_think_exit_target_pos: int = -1

    # Last step's preview PID scores `[num_step_tokens, K]` for commit-only update:
    last_pid_scores: torch.Tensor | None = None
    last_pid_u: torch.Tensor | None = None
    last_step_start: int = 0
    last_step_len: int = 0

    def __post_init__(self) -> None:
        self._init_think_state()

    def _init_think_state(self) -> None:
        r = self.reasoning
        self.open_matched = 0
        self.close_matched = 0
        self.open_hist.clear()
        self.close_hist.clear()
        self.think_exit_force_pos = 0
        self.last_think_exit_full_force = False
        self.last_think_exit_target_pos = -1
        self.output_start = 0

        if not r.known:
            self.in_think = False
            self.think_body_tokens = 0
            self.just_closed_think = False
            self.think_done = False
            self.prompt_closed_think = False
            return

        if r.starts_open:
            self.prompt_closed_think = False
            self.in_think = True
            self.think_body_tokens = 0
            self.think_done = False
            return

        # Mirror Radiance `prompt_closed_think` / prompt-tail open detection for both
        # single-token and multi-token BPE `<think>` / `</think>` sequences.
        open_len = len(r.effective_open_seq())
        close_len = len(r.effective_close_seq())
        tail_w = max(6, max(open_len, close_len) + 4)
        tail = self.prompt_token_ids[-tail_w:] if len(self.prompt_token_ids) > tail_w else self.prompt_token_ids

        o_hist: list[int] = []
        c_hist: list[int] = []
        last_event = ""
        for tok in tail:
            if open_len > 0:
                _, o_done = _advance_kmp_prefix(open_len, r.matches_open_pos, o_hist, int(tok))
                if o_done:
                    last_event = "open"
                    c_hist.clear()
            if close_len > 0:
                _, c_done = _advance_kmp_prefix(close_len, r.matches_close_pos, c_hist, int(tok))
                if c_done:
                    last_event = "close"
                    o_hist.clear()

        if last_event == "close":
            self.prompt_closed_think = True
            self.in_think = False
            self.think_done = True
            self.think_body_tokens = 0
            return
        self.prompt_closed_think = False
        if last_event == "open":
            self.in_think = True
            self.think_body_tokens = 0
            self.think_done = False
        else:
            self.in_think = False
            self.think_body_tokens = 0
            self.think_done = False

    def commit_tokens(self, new_token_ids: list[int]) -> None:
        """Advance committed token history and single-/multi-token `<think>`/`</think>` state."""
        self.just_closed_think = False
        if not new_token_ids:
            return
        r = self.reasoning
        open_len = len(r.effective_open_seq())
        close_len = len(r.effective_close_seq())
        for idx, tok in enumerate(new_token_ids):
            itok = int(tok)
            self.output_token_ids.append(itok)
            if not r.known or self.prompt_closed_think or self.think_done:
                continue
            if not self.in_think:
                opened = False
                if open_len > 0:
                    self.open_matched, opened = _advance_kmp_prefix(
                        open_len, r.matches_open_pos, self.open_hist, itok
                    )
                if opened:
                    self.in_think = True
                    self.think_body_tokens = 0
                    self.close_matched = 0
                    self.close_hist.clear()
                elif close_len > 0:
                    self.close_matched, closed = _advance_kmp_prefix(
                        close_len, r.matches_close_pos, self.close_hist, itok
                    )
                    if closed:
                        self.think_done = True
                        self.output_start = len(self.output_token_ids)
                        self.open_matched = 0
                        self.open_hist.clear()
                        self.think_exit_force_pos = 0
                        if idx + 1 == len(new_token_ids):
                            self.just_closed_think = True
            else:
                self.close_matched, closed = _advance_kmp_prefix(
                    close_len, r.matches_close_pos, self.close_hist, itok
                )
                if closed:
                    self.in_think = False
                    self.think_done = True
                    self.output_start = len(self.output_token_ids)
                    self.think_exit_force_pos = 0
                    if idx + 1 == len(new_token_ids):
                        self.just_closed_think = True
                else:
                    self.think_body_tokens += 1


@dataclass
class BatchControlPlan:
    """Per-forward-step row metadata derived once per step and read by all layer hooks."""

    num_tokens: int
    req_ids: list[str]
    cards: list[int]  # per-request card index
    query_start_loc: list[int]  # length num_reqs + 1
    positions: torch.Tensor  # [num_tokens] int64

    # CAST per-row bit-packed code matching Radiance `cast_on_rows` [num_tokens] int32
    cast_on_rows: torch.Tensor | None = None
    # Whether any row in this batch uses CAST
    has_cast: bool = False
    # Active CAST slot name (for single/default CAST bundle; or per-row map if multiple)
    cast_slot_name: str | None = None
    # Per-token CAST route scratch [num_tokens] int32 (filled at router_layer)
    cast_tok_route: torch.Tensor | None = None
    # Per-token PID preview outputs [num_tokens, K] fp32 (filled at router_layer, read-only on state!)
    pid_preview_scores: torch.Tensor | None = None
    pid_preview_u: torch.Tensor | None = None

    # Non-CAST stacked passes (up to 3 passes). Each pass maps slot_name -> list of (row_idx, card, cond_phase)
    # Represented compactly as list[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]
    # For each pass p in 0..max_pass-1:
    #   pass_slots[p]: dict[slot_name, (row_indices [M_s], cards [M_s], cond_phases [M_s])]
    pass_slots: list[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = field(
        default_factory=list
    )

    # Optional built-in conditional auto_refusal embedded inside the active CAST .hats slot
    embedded_refusal_slot: str | None = None
    embedded_refusal_rows: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    # Row slice per request for commit-only PID updates: req_id -> (start_row, end_row)
    req_row_spans: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class SlotEntry:
    """Registered control-vector slot entry with numeric ID for isolated state indexing."""

    slot_id: int
    name: str
    cv: ControlVector
    source: str = ""
    in_use: int = 0
    manifest_path: str | None = None
    manifest_tune: dict[str, Any] | None = None


def _tune_to_dict(tune: CvecTune | None) -> dict[str, Any] | None:
    if tune is None or tune.empty():
        return None
    d: dict[str, Any] = {}
    if tune.first is not None:
        d["first"] = int(tune.first)
    if tune.last is not None:
        d["last"] = int(tune.last)
    if tune.strength is not None:
        d["strength"] = float(tune.strength)
    if tune.mode is not None:
        d["mode"] = tune.mode.value
    if tune.condition_layer is not None:
        d["condition_layer"] = int(tune.condition_layer)
    if tune.condition_threshold is not None:
        d["condition_threshold"] = float(tune.condition_threshold)
    if tune.condition_invert is not None:
        d["condition_invert"] = bool(tune.condition_invert)
    return d or None


def _tune_from_dict(d: dict[str, Any] | None) -> CvecTune | None:
    if not d:
        return None
    return CvecTune(
        first=int(d["first"]) if d.get("first") is not None else None,
        last=int(d["last"]) if d.get("last") is not None else None,
        strength=float(d["strength"]) if d.get("strength") is not None else None,
        mode=CvecMode(d["mode"]) if d.get("mode") is not None else None,
        condition_layer=(
            int(d["condition_layer"]) if d.get("condition_layer") is not None else None
        ),
        condition_threshold=(
            float(d["condition_threshold"]) if d.get("condition_threshold") is not None else None
        ),
        condition_invert=(
            bool(d["condition_invert"]) if d.get("condition_invert") is not None else None
        ),
    )


def _merge_tune_dicts(
    base: dict[str, Any] | None, overlay: CvecTune
) -> dict[str, Any] | None:
    merged = dict(base) if base else {}
    ov = _tune_to_dict(overlay)
    if ov:
        merged.update(ov)
    return merged or None


class ControlVectorRegistry:
    """Thread-safe registry of named control-vector slots + per-sequence isolated state.

    Matches Radiance's `CvecSlots` semantics while adding multi-slot isolation
    and optional cross-process atomic manifest sync (for vLLM V1 multiprocessing
    where `APIServer` and `EngineCore` run in separate PIDs).
    """

    def __init__(
        self,
        *,
        n_embd: int | None = None,
        n_layers: int | None = None,
        n_hc: int = 1,
        arch: str = "",
        max_slots: int = K_CVEC_MAX_SLOTS,
        max_seq_slots: int = K_CAST_MAX_SEQ_SLOTS,
        device: torch.device | str = "cpu",
        default_reasoning: ReasoningConfig | None = None,
        sync_file: str | Path | None = None,
        fence_vocab: CastFenceVocab | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.n_embd = n_embd
        self.n_layers = n_layers
        self.n_hc = max(1, int(n_hc))
        self.arch = arch
        self.max_slots = min(max(1, max_slots), K_CVEC_MAX_SLOTS)
        self.max_seq_slots = max(1, max_seq_slots)
        self.device = torch.device(device)
        self.default_reasoning = default_reasoning or ReasoningConfig()
        self.fence_vocab: CastFenceVocab | None = fence_vocab

        env_sync = os.environ.get("VLLM_CAST_V3_SYNC_FILE", "").strip()
        resolved_sync = sync_file if sync_file is not None else (env_sync or None)
        self.sync_file: Path | None = Path(resolved_sync) if resolved_sync else None
        self._last_sync_stat: tuple[int, int] | None = None
        self._sync_generation: int = 0

        self._slots: dict[str, SlotEntry] = {}
        self._next_slot_id: int = 0
        self._default_enabled: bool = False
        self._default_cast_name: str | None = None

        # Active request bookkeeping
        self._reqs: dict[str, RequestState] = {}
        self._free_cards: list[int] = list(range(self.max_seq_slots - 1, -1, -1))

        # Isolated device/host state buffers:
        # 1. CAST per-sequence latched route & OOD distance (keyed by cast slot name)
        self._cast_seq_route: dict[str, torch.Tensor] = {}  # [max_seq_slots] int32
        self._cast_ood_dist: dict[str, torch.Tensor] = {}  # [max_seq_slots] fp32
        # 2. Commit-only Leaky-PID state (STRICTLY committed tokens only!)
        self._cast_pid_state: dict[str, torch.Tensor] = {}  # [max_seq_slots, K_max, 2] fp32
        self._cast_pid_last_u: dict[str, torch.Tensor] = {}  # [max_seq_slots, K_max] fp32
        # 3. Generic Conditional Projection latched state (completely isolated from CAST!)
        # Keyed by cvec slot_id: active [max_seq_slots] int32, score [max_seq_slots] fp32
        self._cond_active: dict[int, torch.Tensor] = {}
        self._cond_score: dict[int, torch.Tensor] = {}

        # Trace ring buffer for diagnostics / RADIANCE_CAST_TRACE=1
        self.trace_events: list[dict[str, Any]] = []

    def set_fence_vocab(self, fence_vocab: CastFenceVocab | None) -> None:
        """Attach or replace the pre-scanned Guard 2 `CastFenceVocab`."""
        with self._lock:
            self.fence_vocab = fence_vocab

    def set_fence_vocab_from_tokenizer(self, tokenizer: Any) -> CastFenceVocab | None:
        """Pre-scan `tokenizer` once for Guard 2 (`cast.suspend_in_code_fences`)."""
        vocab = cast_build_fence_vocab(tokenizer)
        with self._lock:
            self.fence_vocab = vocab
        return vocab

    # ------------------------------------------------------------------ slot management

    def _ensure_slot_state(self, entry: SlotEntry) -> None:
        if entry.cv.mode == CvecMode.CAST:
            self._cast_seq_route[entry.name] = torch.full(
                (self.max_seq_slots,), -1, dtype=torch.int32, device=self.device
            )
            self._cast_ood_dist[entry.name] = torch.zeros(
                (self.max_seq_slots,), dtype=torch.float32, device=self.device
            )
            self._cast_pid_state[entry.name] = torch.zeros(
                (self.max_seq_slots, K_CAST_MAX_TOKEN_GATES, 2),
                dtype=torch.float32,
                device=self.device,
            )
            self._cast_pid_last_u[entry.name] = torch.zeros(
                (self.max_seq_slots, K_CAST_MAX_TOKEN_GATES),
                dtype=torch.float32,
                device=self.device,
            )
            if self._default_cast_name is None or entry.name == AUTO_SLOT_NAME:
                self._default_cast_name = entry.name
            if entry.cv.embedded_auto_refusal is not None:
                self._cond_active[entry.slot_id] = torch.zeros(
                    (self.max_seq_slots,), dtype=torch.int32, device=self.device
                )
                self._cond_score[entry.slot_id] = torch.zeros(
                    (self.max_seq_slots,), dtype=torch.float32, device=self.device
                )
        else:
            self._cond_active[entry.slot_id] = torch.zeros(
                (self.max_seq_slots,), dtype=torch.int32, device=self.device
            )
            self._cond_score[entry.slot_id] = torch.zeros(
                (self.max_seq_slots,), dtype=torch.float32, device=self.device
            )

    def register(
        self,
        name: str,
        cv: ControlVector,
        *,
        source: str = "",
        allow_auto_name: bool = True,
    ) -> SlotEntry:
        """Install or replace a control-vector slot (rejects replacement while in use)."""
        with self._lock:
            if not (allow_auto_name and name == AUTO_SLOT_NAME) and not control_vector_name_ok(name):
                raise ValueError(
                    f"invalid control vector slot name {name!r}: must be 1..64 of [A-Za-z0-9._-] "
                    "and not true/false/on/off"
                )
            if self.n_embd is None:
                self.n_embd = cv.n_embd
            elif cv.n_embd != self.n_embd:
                raise ValueError(
                    f"slot {name!r}: n_embd={cv.n_embd} mismatches registry n_embd={self.n_embd}"
                )
            if self.n_layers is None:
                self.n_layers = cv.n_layers
            elif cv.n_layers > self.n_layers:
                self.n_layers = cv.n_layers

            existing = self._slots.get(name)
            if existing is not None:
                if existing.in_use > 0:
                    raise RuntimeError(f"control vector slot {name!r} is currently in use")
                slot_id = existing.slot_id
            else:
                if len(self._slots) >= self.max_slots:
                    raise RuntimeError(f"control vector slot table full ({self.max_slots})")
                slot_id = self._next_slot_id
                self._next_slot_id += 1

            cv_dev = cv.to(self.device)
            entry = SlotEntry(
                slot_id=slot_id,
                name=name,
                cv=cv_dev,
                source=source or cv.path,
            )
            self._slots[name] = entry
            self._ensure_slot_state(entry)
            return entry

    def write_sync_manifest(self) -> None:
        """Atomically persist current slot table to `self.sync_file` for cross-process V1 sync."""
        with self._lock:
            if self.sync_file is None:
                return
            self._sync_generation += 1
            slots_payload: dict[str, Any] = {}
            for name, e in self._slots.items():
                if e.manifest_path:
                    slots_payload[name] = {
                        "path": e.manifest_path,
                        "tune": e.manifest_tune,
                        "salt": f"0x{e.cv.salt:016x}",
                        "source": e.source,
                    }
            payload = {
                "version": 1,
                "generation": self._sync_generation,
                "default_enabled": self._default_enabled,
                "slots": slots_payload,
            }
            try:
                self.sync_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.sync_file.with_name(
                    f".{self.sync_file.name}.tmp.{os.getpid()}.{threading.get_ident()}"
                )
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(tmp, self.sync_file)
                st = os.stat(self.sync_file)
                self._last_sync_stat = (st.st_mtime_ns, st.st_size)
            except Exception as exc:
                logger.warning("vllm_cast_v3: failed writing sync manifest %s: %s", self.sync_file, exc)

    def sync_from_manifest(self, *, force: bool = False) -> bool:
        """Cheaply check `self.sync_file` via `os.stat` and apply any cross-process updates.

        Designed for vLLM V1 multiprocessing (`APIServer` writes manifest on admin
        mutations; `EngineCore` calls this cheaply before resolving requests).
        Never raises — logs warnings on I/O or per-slot load errors so `EngineCore`
        never crashes.
        """
        if self.sync_file is None:
            return False
        try:
            st = os.stat(self.sync_file)
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.debug("vllm_cast_v3: stat sync manifest failed: %s", exc)
            return False

        sig = (st.st_mtime_ns, st.st_size)
        if not force and self._last_sync_stat == sig:
            return False

        with self._lock:
            if not force and self._last_sync_stat == sig:
                return False
            try:
                data = json.loads(self.sync_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("vllm_cast_v3: failed reading sync manifest %s: %s", self.sync_file, exc)
                return False

            if not isinstance(data, dict) or not isinstance(data.get("slots"), dict):
                return False

            manifest_slots: dict[str, Any] = data["slots"]
            changed = False

            # 1. Add or update slots present in manifest
            for name, rec in manifest_slots.items():
                if not isinstance(rec, dict) or not rec.get("path"):
                    continue
                target_salt = str(rec.get("salt", ""))
                existing = self._slots.get(name)
                if existing is not None and f"0x{existing.cv.salt:016x}" == target_salt:
                    continue
                if existing is not None and existing.in_use > 0:
                    # Slot currently held by active request; skip until freed
                    continue
                try:
                    tune = _tune_from_dict(rec.get("tune"))
                    self.load_file(
                        name,
                        rec["path"],
                        tune=tune,
                        _write_manifest=False,
                    )
                    if rec.get("source"):
                        self._slots[name].source = str(rec["source"])
                    changed = True
                except Exception as exc:
                    logger.warning(
                        "vllm_cast_v3: failed syncing slot %r from %s: %s",
                        name,
                        rec.get("path"),
                        exc,
                    )

            # 2. Remove local manifest-tracked slots deleted in APIServer
            for name in list(self._slots.keys()):
                if name in manifest_slots:
                    continue
                entry = self._slots[name]
                if entry.in_use > 0:
                    continue
                # Respect default_enabled=False from manifest before removing default slot
                if name == DEFAULT_SLOT_NAME and not bool(data.get("default_enabled", False)):
                    self._default_enabled = False
                try:
                    self.remove(name, _write_manifest=False)
                    changed = True
                except Exception as exc:
                    logger.debug("vllm_cast_v3: deferred removing slot %r during sync: %s", name, exc)

            # 3. Sync default_enabled flag
            want_def = bool(data.get("default_enabled", False))
            if want_def != self._default_enabled:
                if not want_def or DEFAULT_SLOT_NAME in self._slots or self._default_cast_name is not None:
                    self._default_enabled = want_def
                    changed = True

            self._last_sync_stat = sig
            return changed

    def load_file(
        self,
        name: str,
        gguf_path: str | Path,
        *,
        sidecar_json: dict[str, Any] | str | Path | None = None,
        tune: CvecTune | None = None,
        _write_manifest: bool = True,
    ) -> SlotEntry:
        """Load a `.control-vector.gguf` (+ `.json` sidecar) directly into slot `name`."""
        abs_path = str(Path(gguf_path).expanduser().resolve())
        cv = load_control_vector(
            gguf_path=abs_path,
            sidecar_json=sidecar_json,
            n_embd=self.n_embd,
            n_model_layers=self.n_layers,
            n_hc=self.n_hc,
            arch=self.arch or None,
            tune=tune,
            device=self.device,
        )
        entry = self.register(name, cv, source=abs_path)
        entry.manifest_path = abs_path
        entry.manifest_tune = _tune_to_dict(tune)
        if _write_manifest:
            self.write_sync_manifest()
        return entry

    def load_bytes(
        self,
        name: str,
        gguf_bytes: bytes,
        *,
        sidecar_json: dict[str, Any] | None = None,
        tune: CvecTune | None = None,
        label: str = "<upload>",
        _write_manifest: bool = True,
    ) -> SlotEntry:
        cv = load_control_vector(
            gguf_bytes=gguf_bytes,
            sidecar_json=sidecar_json,
            n_embd=self.n_embd,
            n_model_layers=self.n_layers,
            n_hc=self.n_hc,
            arch=self.arch or None,
            tune=tune,
            device=self.device,
            label=label,
        )
        entry = self.register(name, cv, source=label)
        entry.manifest_tune = _tune_to_dict(tune)
        if self.sync_file is not None:
            try:
                blob_dir = self.sync_file.with_name(f"{self.sync_file.stem}_blobs")
                blob_dir.mkdir(parents=True, exist_ok=True)
                ext = ".hats" if is_hats_bytes(gguf_bytes) else ".gguf"
                blob_path = blob_dir / f"{name}_{cv.salt:016x}{ext}"
                tmp_blob = blob_path.with_suffix(f".tmp.{os.getpid()}")
                tmp_blob.write_bytes(gguf_bytes)
                os.replace(tmp_blob, blob_path)
                if sidecar_json is not None and ext == ".gguf":
                    blob_path.with_suffix(".json").write_text(
                        json.dumps(sidecar_json, indent=2), encoding="utf-8"
                    )
                entry.manifest_path = str(blob_path.resolve())
            except Exception as exc:
                logger.warning("vllm_cast_v3: failed persisting uploaded blob for %r: %s", name, exc)
        if _write_manifest:
            self.write_sync_manifest()
        return entry

    def load_directory(self, directory: str | Path, *, _write_manifest: bool = True) -> list[str]:
        """Auto-discover and load all single-file `.hats` and legacy `.gguf` control vectors.

        `.hats` files are loaded first; a legacy `.gguf` sharing the same base stem is
        skipped if its `.hats` equivalent was already loaded. A CAST bundle is registered
        under `"auto"` (plus its stem if another CAST bundle is already present); other
        vectors are registered under their stem (stripping `.control-vector` and `-v<N>`).
        """
        loaded: list[str] = []
        root = Path(directory)
        if not root.is_dir():
            return loaded

        def _base_stem(p: Path) -> str:
            s = p.stem
            if s.endswith(".control-vector"):
                s = s[: -len(".control-vector")]
            return s

        seen_stems: set[str] = set()
        candidates = list(sorted(root.glob("*.hats"))) + list(sorted(root.glob("*.gguf")))
        for cpath in candidates:
            stem = _base_stem(cpath)
            # Strip trailing -v<N> version tag when deduplicating against legacy .gguf
            dedup_stem = re.sub(r"-v[1-9][0-9]*$", "", stem) if cpath.suffix == ".hats" else stem
            if cpath.suffix == ".gguf" and dedup_stem in seen_stems:
                continue
            abs_path = str(cpath.resolve())
            cv = load_control_vector(
                gguf_path=abs_path,
                n_embd=self.n_embd,
                n_model_layers=self.n_layers,
                n_hc=self.n_hc,
                arch=self.arch or None,
                device=self.device,
            )
            if cv.mode == CvecMode.CAST and AUTO_SLOT_NAME not in self._slots:
                slot_name = AUTO_SLOT_NAME
            else:
                slot_name = stem[:64]
            entry = self.register(slot_name, cv, source=abs_path)
            entry.manifest_path = abs_path
            loaded.append(slot_name)
            seen_stems.add(dedup_stem)
        if _write_manifest and loaded:
            self.write_sync_manifest()
        return loaded

    def retune(self, name: str, tune: CvecTune, *, _write_manifest: bool = True) -> SlotEntry:
        with self._lock:
            entry = self._slots.get(name)
            if entry is None:
                raise KeyError(f"unknown control vector slot {name!r}")
            if entry.in_use > 0:
                raise RuntimeError(f"control vector slot {name!r} is currently in use")
            new_cv = retune_control_vector(entry.cv, tune, device=self.device)
            entry.cv = new_cv
            entry.manifest_tune = _merge_tune_dicts(entry.manifest_tune, tune)
            self._ensure_slot_state(entry)
            if _write_manifest:
                self.write_sync_manifest()
            return entry

    def remove(self, name: str, *, _write_manifest: bool = True) -> None:
        with self._lock:
            entry = self._slots.get(name)
            if entry is None:
                raise KeyError(f"unknown control vector slot {name!r}")
            if entry.in_use > 0:
                raise RuntimeError(f"control vector slot {name!r} is currently in use")
            if name == DEFAULT_SLOT_NAME and self._default_enabled:
                raise RuntimeError("cannot remove 'default' slot while default is enabled")
            del self._slots[name]
            self._cast_seq_route.pop(name, None)
            self._cast_ood_dist.pop(name, None)
            self._cast_pid_state.pop(name, None)
            self._cast_pid_last_u.pop(name, None)
            self._cond_active.pop(entry.slot_id, None)
            self._cond_score.pop(entry.slot_id, None)
            if self._default_cast_name == name:
                self._default_cast_name = next(
                    (k for k, v in self._slots.items() if v.cv.mode == CvecMode.CAST), None
                )
            if _write_manifest:
                self.write_sync_manifest()

    def get(self, name: str) -> SlotEntry | None:
        with self._lock:
            return self._slots.get(name)

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._slots

    def has_any(self) -> bool:
        with self._lock:
            return len(self._slots) > 0

    def set_default_enabled(self, enabled: bool, *, _write_manifest: bool = True) -> bool:
        with self._lock:
            if enabled and DEFAULT_SLOT_NAME not in self._slots and self._default_cast_name is None:
                raise RuntimeError("no 'default' or 'auto' control vector slot loaded")
            self._default_enabled = bool(enabled)
            if _write_manifest:
                self.write_sync_manifest()
            return self._default_enabled

    @property
    def default_enabled(self) -> bool:
        with self._lock:
            return self._default_enabled

    def to(self, device: torch.device | str) -> "ControlVectorRegistry":
        """Move all loaded slot tensors and state buffers to `device`."""
        with self._lock:
            dev = torch.device(device)
            self.device = dev
            for entry in self._slots.values():
                entry.cv.to(dev)
            for k in list(self._cast_seq_route.keys()):
                self._cast_seq_route[k] = self._cast_seq_route[k].to(dev)
                self._cast_ood_dist[k] = self._cast_ood_dist[k].to(dev)
                self._cast_pid_state[k] = self._cast_pid_state[k].to(dev)
                if k in self._cast_pid_last_u:
                    self._cast_pid_last_u[k] = self._cast_pid_last_u[k].to(dev)
            for sid in list(self._cond_active.keys()):
                self._cond_active[sid] = self._cond_active[sid].to(dev)
                self._cond_score[sid] = self._cond_score[sid].to(dev)
            return self

    def summary_dict(self) -> dict[str, Any]:
        """JSON payload matching Radiance GET /admin/control-vectors & /v1/control-vectors."""
        with self._lock:
            items = []
            for name, e in self._slots.items():
                cv = e.cv
                rec: dict[str, Any] = {
                    "name": name,
                    "slot_id": e.slot_id,
                    "mode": cv.mode.value,
                    "first": cv.first,
                    "last": cv.last,
                    "strength": cv.user_scale,
                    "n_embd": cv.n_embd,
                    "n_layers": cv.n_layers,
                    "dir_streams": cv.cast.dir_streams if cv.cast else cv.dir_streams,
                    "source": e.source,
                    "in_use": e.in_use,
                    "salt": f"0x{cv.salt:016x}",
                }
                if cv.has_condition:
                    rec["condition"] = {
                        "layer": cv.condition_layer,
                        "threshold": cv.condition_threshold,
                        "invert": cv.condition_invert,
                        "has_mu": cv.condition_has_mu,
                        "custom_w": cv.condition_custom_w,
                    }
                if cv.cast is not None:
                    c = cv.cast
                    rec["cast"] = {
                        "router_layer": c.router_layer,
                        "n_routes": c.n_routes,
                        "n_experts": c.n_experts,
                        "router_streams": c.router_streams,
                        "router_full_stream": c.router_full_stream,
                        "per_token_route": c.per_token_route,
                        "suppress_steer_on_tools": c.suppress_steer_on_tools,
                        "suspend_in_code_fences": c.suspend_in_code_fences,
                        "has_ood": c.has_ood,
                        "ood_rank": c.ood_raw_rank,
                        "ood_max_dist": c.ood_max_dist,
                        "has_steer_geom": c.has_steer_geom,
                        "n_gates": len(c.gates),
                        "post_tool_token": c.post_tool_token,
                        "route_names": c.route_names,
                        "expert_names": c.expert_names,
                        "has_embedded_auto_refusal": cv.embedded_auto_refusal is not None,
                        **({"ttc_route_n": list(c.ttc_route_n)} if c.ttc_route_n else {}),
                        **({"ttc_route_mode": list(c.ttc_route_mode)} if c.ttc_route_mode else {}),
                        "think_exit": (
                            {
                                "enabled": c.think_exit.enabled,
                                "think_open_token": c.think_exit.think_open_token,
                                "think_close_token": c.think_exit.think_close_token,
                                **(
                                    {"think_open_tokens": list(c.think_exit.think_open_seq)}
                                    if len(c.think_exit.think_open_seq) > 1
                                    else {}
                                ),
                                **(
                                    {"think_close_tokens": list(c.think_exit.think_close_seq)}
                                    if len(c.think_exit.think_close_seq) > 1
                                    else {}
                                ),
                                "min_think_tokens": c.think_exit.min_think_tokens,
                                "pid_gate_index": c.think_exit.pid_gate_index,
                                "pid_threshold": c.think_exit.pid_threshold,
                                "pid_full": c.think_exit.pid_full,
                                "max_think_tokens": c.think_exit.max_think_tokens,
                                "reserve_output_tokens": c.think_exit.reserve_output_tokens,
                                "ramp_tokens": c.think_exit.ramp_tokens,
                                "bias_start": c.think_exit.bias_start,
                                "bias_max": c.think_exit.bias_max,
                            }
                            if c.has_think_exit
                            else {"enabled": False}
                        ),
                        **(
                            {
                                "think_exit_by_effort": {
                                    ek: {
                                        "enabled": ec.enabled,
                                        "think_close_token": ec.think_close_token,
                                        "min_think_tokens": ec.min_think_tokens,
                                        "pid_gate_index": ec.pid_gate_index,
                                        "pid_threshold": ec.pid_threshold,
                                        "pid_full": ec.pid_full,
                                        "max_think_tokens": ec.max_think_tokens,
                                        "reserve_output_tokens": ec.reserve_output_tokens,
                                        "ramp_tokens": ec.ramp_tokens,
                                        "bias_start": ec.bias_start,
                                        "bias_max": ec.bias_max,
                                    }
                                    for ek, ec in c.think_exit_by_effort.items()
                                }
                            }
                            if c.think_exit_by_effort
                            else {}
                        ),
                    }
                items.append(rec)
            return {
                "default_enabled": self._default_enabled,
                "default_cast": self._default_cast_name,
                "max_slots": self.max_slots,
                "active_requests": len(self._reqs),
                "control_vectors": items,
            }

    # ------------------------------------------------------------------ request resolution

    def resolve_request_spec(self, selector: Any) -> RequestControlSpec:
        """Resolve OpenAI `control_vector` selector into a `RequestControlSpec`.

        Accepts:
        - `None`: uses default slot if `default_enabled`, else off.
        - `False` / `"off"` / `""` / `[]`: off (stock model, 0.0f diff).
        - `True` / `"on"`: `"default"` slot if present, else `"auto"` CAST slot.
        - `"auto"` or any named slot string: single slot.
        - `list[str]`: stacked slots (e.g. `["auto", "refusal"]`, `["auto", "auto-refusal"]`).
        """
        with self._lock:
            if selector is None:
                if not self._default_enabled:
                    return RequestControlSpec()
                if DEFAULT_SLOT_NAME in self._slots:
                    selector = DEFAULT_SLOT_NAME
                elif self._default_cast_name is not None:
                    selector = self._default_cast_name
                else:
                    return RequestControlSpec()

            if isinstance(selector, bool):
                if not selector:
                    return RequestControlSpec()
                if DEFAULT_SLOT_NAME in self._slots:
                    names = [DEFAULT_SLOT_NAME]
                elif self._default_cast_name is not None:
                    names = [self._default_cast_name]
                else:
                    raise KeyError("control_vector=True requested, but no default/auto slot is loaded")
            elif isinstance(selector, str):
                low = selector.strip().lower()
                if low in ("", "off", "false", "none"):
                    return RequestControlSpec()
                if low in ("on", "true"):
                    return self.resolve_request_spec(True)
                names = [selector.strip()]
            elif isinstance(selector, (list, tuple)):
                names = [str(x).strip() for x in selector if str(x).strip()]
                if not names or all(n.lower() in ("off", "false", "none") for n in names):
                    return RequestControlSpec()
            else:
                raise ValueError(
                    f"control_vector must be bool, str, list[str], or None; got {type(selector).__name__}"
                )

            use_cast = False
            cast_name: str | None = None
            stack_slots: list[str] = []
            salts: list[int] = []

            for raw_name in names:
                if raw_name.lower() in ("off", "false", "none"):
                    continue
                if raw_name == AUTO_SLOT_NAME and AUTO_SLOT_NAME not in self._slots:
                    if self._default_cast_name is not None:
                        raw_name = self._default_cast_name
                entry = self._slots.get(raw_name)
                if entry is None and self.sync_file is not None:
                    self.sync_from_manifest(force=True)
                    if raw_name == AUTO_SLOT_NAME and AUTO_SLOT_NAME not in self._slots:
                        if self._default_cast_name is not None:
                            raw_name = self._default_cast_name
                    entry = self._slots.get(raw_name)
                if entry is None:
                    raise KeyError(f"unknown control vector slot {raw_name!r}")
                if entry.cv.mode == CvecMode.CAST:
                    if use_cast:
                        raise ValueError("at most one CAST ('auto') slot may be active per request")
                    use_cast = True
                    cast_name = entry.name
                    salts.append(entry.cv.salt)
                else:
                    if len(stack_slots) >= K_CVEC_MAX_STACK:
                        raise ValueError(
                            f"at most {K_CVEC_MAX_STACK} non-CAST slots may be stacked per request"
                        )
                    stack_slots.append(entry.name)
                    salts.append(entry.cv.salt)

            return RequestControlSpec(
                use_cast=use_cast,
                cast_slot_name=cast_name,
                stack_slots=stack_slots,
                salt=combine_salts(salts),
            )

    def add_request(
        self,
        req_id: str,
        selector: Any,
        prompt_token_ids: list[int],
        *,
        reasoning: ReasoningConfig | None = None,
        max_tokens: int = 0,
        reasoning_effort: str = "",
        cast_suppress_steer: bool = False,
        cast_continued_text: str = "",
    ) -> RequestState:
        """Allocate an isolated sequence slot (`card`) and reset all per-slot state."""
        with self._lock:
            if req_id in self._reqs:
                return self._reqs[req_id]
            spec = self.resolve_request_spec(selector)
            if not self._free_cards:
                raise RuntimeError(f"no free sequence control slots (max={self.max_seq_slots})")
            card = self._free_cards.pop()

            # Increment in_use refcounts & zero/reset this card's isolated state buffers
            if spec.use_cast and spec.cast_slot_name is not None:
                entry = self._slots[spec.cast_slot_name]
                entry.in_use += 1
                self._cast_seq_route[entry.name][card] = -1
                self._cast_ood_dist[entry.name][card] = 0.0
                self._cast_pid_state[entry.name][card].zero_()
                if entry.name in self._cast_pid_last_u:
                    self._cast_pid_last_u[entry.name][card].zero_()
                if entry.slot_id in self._cond_active:
                    self._cond_active[entry.slot_id][card] = 0
                    self._cond_score[entry.slot_id][card] = 0.0
            for sname in spec.stack_slots:
                entry = self._slots[sname]
                entry.in_use += 1
                self._cond_active[entry.slot_id][card] = 0
                self._cond_score[entry.slot_id][card] = 0.0

            st = RequestState(
                req_id=req_id,
                card=card,
                spec=spec,
                prompt_token_ids=list(prompt_token_ids),
                reasoning=reasoning or self.default_reasoning,
                req_max_tokens=max(0, int(max_tokens or 0)),
                reasoning_effort=str(reasoning_effort or "").strip().lower(),
                cast_suppress_steer=bool(cast_suppress_steer),
                cast_continued_text=str(cast_continued_text or ""),
            )
            self._reqs[req_id] = st
            return st

    def remove_request(self, req_id: str) -> None:
        with self._lock:
            st = self._reqs.pop(req_id, None)
            if st is None:
                return
            if st.spec.use_cast and st.spec.cast_slot_name in self._slots:
                self._slots[st.spec.cast_slot_name].in_use = max(
                    0, self._slots[st.spec.cast_slot_name].in_use - 1
                )
            for sname in st.spec.stack_slots:
                if sname in self._slots:
                    self._slots[sname].in_use = max(0, self._slots[sname].in_use - 1)
            self._free_cards.append(st.card)

    def get_request(self, req_id: str) -> RequestState | None:
        with self._lock:
            return self._reqs.get(req_id)

    # ------------------------------------------------------------------ state accessors

    def cast_seq_route(self, slot_name: str) -> torch.Tensor:
        return self._cast_seq_route[slot_name]

    def cast_ood_dist(self, slot_name: str) -> torch.Tensor:
        return self._cast_ood_dist[slot_name]

    def cast_pid_state(self, slot_name: str) -> torch.Tensor:
        return self._cast_pid_state[slot_name]

    def cast_pid_last_u(self, slot_name: str) -> torch.Tensor:
        return self._cast_pid_last_u[slot_name]

    def get_active_think_exit(self) -> tuple[str, CastThinkExitConfig, CastBundle] | None:
        """Return `(slot_name, think_exit_cfg, bundle)` if any loaded CAST slot enables think_exit."""
        with self._lock:
            # Prefer default CAST slot if it enables think_exit
            if self._default_cast_name and self._default_cast_name in self._slots:
                c = self._slots[self._default_cast_name].cv.cast
                if c is not None and c.has_think_exit:
                    return self._default_cast_name, c.think_exit, c
            for name, e in self._slots.items():
                c = e.cv.cast
                if c is not None and c.has_think_exit:
                    return name, c.think_exit, c
            return None

    def cond_active(self, slot_id: int) -> torch.Tensor:
        return self._cond_active[slot_id]

    def cond_score(self, slot_id: int) -> torch.Tensor:
        return self._cond_score[slot_id]

    # ------------------------------------------------------------------ batch derivation

    def build_batch_plan(
        self,
        req_ids: list[str],
        query_start_loc: list[int],
        positions: torch.Tensor | list[int],
        *,
        draft_token_ids: dict[str, list[int]] | None = None,
    ) -> BatchControlPlan:
        """Build per-token `cast_on_rows` and per-pass projection/conditional masks.

        Exact port of Radiance `core/sched/derive.cpp`:
        - `d_cast_on_rows`
        - `d_projection_on_rows_cond`
        """
        with self._lock:
            if isinstance(positions, torch.Tensor):
                pos_t = positions.to(dtype=torch.int64)
                pos_list = pos_t.detach().cpu().tolist()
            else:
                pos_list = [int(p) for p in positions]
                pos_t = torch.tensor(pos_list, dtype=torch.int64, device=self.device)

            n_tok = int(query_start_loc[-1]) if query_start_loc else 0
            cards: list[int] = []
            req_row_spans: dict[str, tuple[int, int]] = {}

            # Determine active CAST slot (if any) and max non-CAST stack depth
            active_cast_name: str | None = None
            max_pass = 0
            for rid in req_ids:
                st = self._reqs.get(rid)
                if st is None:
                    cards.append(-1)
                    continue
                cards.append(st.card)
                if st.spec.use_cast and st.spec.cast_slot_name is not None:
                    active_cast_name = st.spec.cast_slot_name
                if len(st.spec.stack_slots) > max_pass:
                    max_pass = len(st.spec.stack_slots)

            cast_on_list = [0] * n_tok if active_cast_name is not None else None
            cast_cfg: CastBundle | None = (
                self._slots[active_cast_name].cv.cast
                if active_cast_name is not None and active_cast_name in self._slots
                else None
            )
            has_embedded_refusal = bool(
                active_cast_name is not None
                and active_cast_name in self._slots
                and self._slots[active_cast_name].cv.embedded_auto_refusal is not None
            )
            emb_ref_acc: tuple[list[int], list[int], list[int]] = ([], [], [])

            # Accumulate per-pass slot rows
            # pass_acc[p][slot_name] = (rows_list, cards_list, cond_phases_list)
            pass_acc: list[dict[str, tuple[list[int], list[int], list[int]]]] = [
                {} for _ in range(max_pass)
            ]

            for i, rid in enumerate(req_ids):
                b = int(query_start_loc[i])
                end = int(query_start_loc[i + 1])
                req_row_spans[rid] = (b, end)
                st = self._reqs.get(rid)
                if st is None or end <= b:
                    continue
                st.last_step_start = b
                st.last_step_len = end - b

                prompt_len = len(st.prompt_token_ids)
                committed_last = prompt_len + len(st.output_token_ids) - 1

                # --- Non-CAST stacked slots (passes 0..max_pass-1) ---
                for p, sname in enumerate(st.spec.stack_slots):
                    entry = self._slots.get(sname)
                    if entry is None:
                        continue
                    is_cond = entry.cv.has_condition
                    bucket = pass_acc[p].setdefault(sname, ([], [], []))
                    for k in range(b, min(end, n_tok)):
                        pos = pos_list[k]
                        if is_cond:
                            if prompt_len <= 0:
                                cph = COND_PHASE_DECODE
                            elif pos < prompt_len - 1:
                                cph = COND_PHASE_EARLY_PREFILL
                            elif pos == prompt_len - 1:
                                cph = COND_PHASE_PREFILL_LAST
                            else:
                                cph = COND_PHASE_DECODE
                        else:
                            cph = COND_PHASE_UNCOND
                        bucket[0].append(k)
                        bucket[1].append(st.card)
                        bucket[2].append(cph)

                # --- Built-in embedded auto_refusal inside single-file .hats CAST slot ---
                if (
                    has_embedded_refusal
                    and st.spec.use_cast
                    and st.spec.cast_slot_name == active_cast_name
                    and 0 <= st.card < self.max_seq_slots
                ):
                    for k in range(b, min(end, n_tok)):
                        pos = pos_list[k]
                        if prompt_len <= 0:
                            cph = COND_PHASE_DECODE
                        elif pos < prompt_len - 1:
                            cph = COND_PHASE_EARLY_PREFILL
                        elif pos == prompt_len - 1:
                            cph = COND_PHASE_PREFILL_LAST
                        else:
                            cph = COND_PHASE_DECODE
                        emb_ref_acc[0].append(k)
                        emb_ref_acc[1].append(st.card)
                        emb_ref_acc[2].append(cph)

                # --- CAST slot (`d_cast_on_rows`) ---
                if (
                    cast_on_list is not None
                    and cast_cfg is not None
                    and st.spec.use_cast
                    and not (st.cast_suppress_steer and cast_cfg.suppress_steer_on_tools)
                    and st.spec.cast_slot_name == active_cast_name
                    and prompt_len > 0
                    and 0 <= st.card < self.max_seq_slots
                ):
                    is_post_tool = False
                    if cast_cfg.post_tool_token >= 0:
                        scan_start = max(0, prompt_len - 256)
                        if cast_cfg.post_tool_token in st.prompt_token_ids[scan_start:]:
                            is_post_tool = True
                    post_tool_bit = 0x20 if is_post_tool else 0

                    # Guard 2: opt-in CommonMark §4.5 code-fence & <tool_call> OUTPUT suspension
                    use_fence_guard = bool(
                        cast_cfg.suspend_in_code_fences
                        and self.fence_vocab is not None
                        and not st.in_think
                    )
                    initial_fence: CastFenceState | None = None
                    committed_fence: CastFenceState | None = None
                    replay_fence: CastFenceState | None = None
                    replay_fed = st.output_start
                    chain_fence: CastFenceState | None = None
                    chain_fed = 0
                    first_draft_k = -1
                    req_drafts = draft_token_ids.get(rid) if draft_token_ids else None
                    if use_fence_guard:
                        assert self.fence_vocab is not None
                        initial_fence = CastFenceState()
                        if st.cast_continued_text:
                            initial_fence.feed_text(
                                st.cast_continued_text,
                                self.fence_vocab.match_tool_open_text,
                                self.fence_vocab.match_tool_close_text,
                            )
                        committed_fence = initial_fence.clone()
                        for tok_out in st.output_token_ids[st.output_start :]:
                            committed_fence.feed_token(int(tok_out), self.fence_vocab)
                        replay_fence = initial_fence.clone()
                        chain_fence = committed_fence.clone()

                    for k in range(b, min(end, n_tok)):
                        pos = pos_list[k]
                        if pos < prompt_len - 1:
                            continue
                        phase = PHASE_NONE
                        scale_q8 = 0
                        if pos == prompt_len - 1:
                            phase = PHASE_ROUTE_PREFILL_LAST if st.in_think else PHASE_ROUTE_PREFILL_LAST_OUT
                            if (
                                not st.in_think
                                and abs(cast_cfg.prefill_out_boost - 1.0) > 1e-4
                            ):
                                scale_q8 = max(
                                    1,
                                    min(1023, int(math.floor(cast_cfg.prefill_out_boost * 128.0 + 0.5))),
                                )
                        elif not st.in_think:
                            fence_suspended = False
                            if use_fence_guard:
                                assert self.fence_vocab is not None
                                assert committed_fence is not None
                                assert initial_fence is not None
                                assert replay_fence is not None
                                assert chain_fence is not None
                                if pos == committed_last:
                                    fence_suspended = committed_fence.suspended
                                elif pos < committed_last:
                                    upto = max(0, pos - prompt_len)
                                    lim_oi = min(upto + 1, len(st.output_token_ids))
                                    if lim_oi < replay_fed:
                                        replay_fence = initial_fence.clone()
                                        replay_fed = st.output_start
                                    while replay_fed < lim_oi:
                                        replay_fence.feed_token(
                                            int(st.output_token_ids[replay_fed]), self.fence_vocab
                                        )
                                        replay_fed += 1
                                    fence_suspended = replay_fence.suspended
                                elif req_drafts:
                                    if first_draft_k < 0:
                                        first_draft_k = k
                                    d_idx = k - first_draft_k
                                    if 0 <= d_idx < len(req_drafts):
                                        while chain_fed <= d_idx:
                                            chain_fence.feed_token(
                                                int(req_drafts[chain_fed]), self.fence_vocab
                                            )
                                            chain_fed += 1
                                        fence_suspended = chain_fence.suspended
                                    else:
                                        fence_suspended = committed_fence.suspended
                                else:
                                    fence_suspended = committed_fence.suspended

                            if (
                                cast_cfg.reroute_on_think_close
                                and st.just_closed_think
                                and pos == committed_last
                            ):
                                phase = PHASE_REROUTE_THINK_CLOSE
                            else:
                                phase = PHASE_NONE if fence_suspended else PHASE_OUTPUT
                        else:
                            extra = max(0, pos - committed_last)
                            tb = st.think_body_tokens + extra
                            if cast_cfg.think_ramp_end > cast_cfg.think_ramp_start:
                                if tb <= cast_cfg.think_ramp_start:
                                    phase = PHASE_THINK_EARLY
                                elif tb >= cast_cfg.think_ramp_end:
                                    phase = PHASE_THINK_LATE
                                else:
                                    phase = PHASE_THINK_LATE
                                    frac = (tb - cast_cfg.think_ramp_start) / float(
                                        cast_cfg.think_ramp_end - cast_cfg.think_ramp_start
                                    )
                                    scale_q8 = max(1, min(128, int(math.floor(frac * 128.0 + 0.5))))
                            else:
                                phase = (
                                    PHASE_THINK_EARLY
                                    if tb < cast_cfg.think_after
                                    else PHASE_THINK_LATE
                                )

                        if phase == PHASE_NONE:
                            continue
                        pt_bit = 0x10 if cast_cfg.per_token_route else 0
                        tl_bit = post_tool_bit
                        cast_on_list[k] = (
                            ((scale_q8 & 0x3FF) << 20)
                            | ((st.card & 0xFFF) << 8)
                            | tl_bit
                            | pt_bit
                            | (phase & 0xF)
                        )

            pass_slots: list[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
            for p_dict in pass_acc:
                t_dict: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                for sname, (r_l, c_l, ph_l) in p_dict.items():
                    t_dict[sname] = (
                        torch.tensor(r_l, dtype=torch.long, device=self.device),
                        torch.tensor(c_l, dtype=torch.long, device=self.device),
                        torch.tensor(ph_l, dtype=torch.int32, device=self.device),
                    )
                pass_slots.append(t_dict)

            cast_on_t = (
                torch.tensor(cast_on_list, dtype=torch.int32, device=self.device)
                if cast_on_list is not None
                else None
            )
            has_cast = cast_on_t is not None and bool(torch.any(cast_on_t != 0).item())
            emb_ref_rows_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if has_embedded_refusal and emb_ref_acc[0]:
                emb_ref_rows_t = (
                    torch.tensor(emb_ref_acc[0], dtype=torch.long, device=self.device),
                    torch.tensor(emb_ref_acc[1], dtype=torch.long, device=self.device),
                    torch.tensor(emb_ref_acc[2], dtype=torch.int32, device=self.device),
                )

            return BatchControlPlan(
                num_tokens=n_tok,
                req_ids=list(req_ids),
                cards=cards,
                query_start_loc=list(query_start_loc),
                positions=pos_t.to(device=self.device),
                cast_on_rows=cast_on_t,
                has_cast=has_cast,
                cast_slot_name=active_cast_name if has_cast else None,
                pass_slots=pass_slots,
                embedded_refusal_slot=active_cast_name if emb_ref_rows_t is not None else None,
                embedded_refusal_rows=emb_ref_rows_t,
                req_row_spans=req_row_spans,
            )

    def commit_step(
        self,
        plan: BatchControlPlan,
        accepted_tokens_by_req: dict[str, list[int]],
        num_committed_rows_by_req: dict[str, int] | None = None,
    ) -> int:
        """Commit strictly accepted rows into Leaky-PID state and `<think>` phase state.

        Speculative decoding rollback exactness:
        During `execute_model` / verification over `M` draft rows (`0..M-1`),
        `hc_token_gate_eval` kept `pid_state` strictly read-only and recorded
        per-row raw scores in `plan.pid_preview_scores`. Here, ONLY the accepted
        prefix `0..n_committed-1` mutates `pid_state`, so rejected draft suffixes
        leave ZERO trace in PID state!
        """
        from .logits_processor import cast_think_exit_advance_force_pos
        from .runtime import cast_pid_commit_rows

        total_pid_updates = 0
        with self._lock:
            cast_entry = (
                self._slots.get(plan.cast_slot_name)
                if plan.cast_slot_name is not None
                else None
            )
            has_pid = (
                cast_entry is not None
                and cast_entry.cv.cast is not None
                and cast_entry.cv.cast.has_gates
                and plan.pid_preview_scores is not None
            )

            for rid in plan.req_ids:
                st = self._reqs.get(rid)
                if st is None:
                    continue
                new_toks = accepted_tokens_by_req.get(rid, [])
                if has_pid:
                    assert cast_entry is not None and cast_entry.cv.cast is not None
                    assert plan.pid_preview_scores is not None
                    b, end = plan.req_row_spans[rid]
                    if num_committed_rows_by_req is not None and rid in num_committed_rows_by_req:
                        n_rows = min(end - b, max(0, int(num_committed_rows_by_req[rid])))
                    else:
                        # Under standard decode/verify, the number of committed verify
                        # rows equals len(new_toks) capped by the request's step span.
                        n_rows = min(end - b, len(new_toks))
                    if n_rows > 0:
                        row_sc = plan.pid_preview_scores[b : b + n_rows]
                        total_pid_updates += cast_pid_commit_rows(
                            gates=cast_entry.cv.cast.gates,
                            card=st.card,
                            row_scores=row_sc,
                            pid_state=self._cast_pid_state[cast_entry.name],
                            pid_last_u=self._cast_pid_last_u.get(cast_entry.name),
                        )
                        st.last_pid_scores = row_sc.detach().clone()
                        if plan.pid_preview_u is not None:
                            st.last_pid_u = plan.pid_preview_u[b : b + n_rows].detach().clone()
                if new_toks:
                    # Resolve active multi-token close_seq (if any) BEFORE committing tokens so
                    # think_exit_force_pos advances/resets in exact lockstep with accepted tokens.
                    eff_close_seq: tuple[int, ...] = st.reasoning.effective_close_seq()
                    if cast_entry is not None and cast_entry.cv.cast is not None:
                        te_cfg = cast_entry.cv.cast.think_exit_for_effort(st.reasoning_effort)
                        if te_cfg.resolved_close_seq():
                            eff_close_seq = te_cfg.resolved_close_seq()
                    was_ff = st.last_think_exit_full_force
                    target_pos = st.last_think_exit_target_pos
                    st.last_think_exit_full_force = False
                    st.last_think_exit_target_pos = -1

                    st.commit_tokens(new_toks)
                    st.think_exit_force_pos = cast_think_exit_advance_force_pos(
                        st.think_exit_force_pos,
                        eff_close_seq,
                        st.reasoning,
                        new_toks,
                        row_full_force=was_ff,
                        target_pos=target_pos,
                        think_done=st.think_done,
                    )
        return total_pid_updates
