# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage-2 Zero-KV `</think>` Sampler Logit-Bias Exit for vLLM (1-to-1 Radiance `1ea54785` parity).

Allows an active CAST v3+ bundle with `"cast": {"think_exit": {"enabled": true, ...}}`
(or an explicit `ThinkExitConfig`) to apply a clean, zero-KV-contamination `</think>`
logit boost during sampling while `in_think && t_think >= min_think_tokens`, combining
the max progress of:
  1. Committed Leaky-PID gate output (`pid_gate_index >= 0 && pid_u >= pid_threshold`),
  2. Absolute ceiling (`max_think_tokens > 0 && t_think >= max_think_tokens`),
  3. Adaptive per-request reserve (`reserve_output_tokens > 0 && req_max_tokens > reserve_output_tokens`,
     starting smoothly at `req_max_tokens - reserve_output_tokens - ramp_tokens`).

Never mutates residual hidden states or KV cache, never overrides `-inf` / `NaN`
grammar masks, and has 0% overhead when `enabled == false` (the default).

Supports BOTH vLLM logits processor conventions:
1. vLLM V1/V2 `LogitsProcessor` interface (`add_request`, `apply(logits, ctx)`),
2. Callable `LogitsProcessor`: `(output_ids, logits) -> logits` or
   `(prompt_ids, output_ids, logits) -> logits`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .loader import CastThinkExitConfig
from .state import ControlVectorRegistry


# ---------------------------------------------------------------------------
# Exact fp32 Radiance `1ea54785` `cast_think_exit_boost` & `apply_logit`
# ---------------------------------------------------------------------------


def cast_think_exit_boost(
    cfg: CastThinkExitConfig,
    in_think: bool,
    t_think: int,
    pid_u: float,
    pid_u_max: float = 1.0,
    t_generated: int = -1,
    req_max_tokens: int = 0,
) -> float:
    """Bit-identical fp32 port of Radiance `cast_think_exit_boost` (`core/cvec.h`, `1ea54785`).

    Returns `0.0` whenever disabled, outside `<think>`, below `min_think_tokens`,
    or untriggered.
    """
    bias_max = np.float32(cfg.bias_max)
    if (
        (not cfg.enabled)
        or (not in_think)
        or (int(t_think) < int(cfg.min_think_tokens))
        or (bias_max <= np.float32(0.0))
    ):
        return 0.0

    triggered = False
    progress = np.float32(0.0)
    ramp_i = max(1, int(cfg.ramp_tokens))
    ramp_denom = np.float32(ramp_i)

    # 1. Leaky-PID gate trigger
    pid_u_f = np.float32(pid_u)
    pid_thr = np.float32(cfg.pid_threshold)
    if cfg.pid_gate_index >= 0 and math.isfinite(float(pid_u_f)) and pid_u_f >= pid_thr:
        triggered = True
        pid_full = np.float32(cfg.pid_full)
        if pid_full > pid_thr:
            hi = pid_full
        else:
            hi = np.float32(max(float(np.float32(pid_u_max)), float(np.float32(pid_thr + np.float32(1.0)))))
        denom = np.float32(max(float(np.float32(1e-6)), float(np.float32(hi - pid_thr))))
        p_pid = np.float32(np.float32(pid_u_f - pid_thr) / denom)
        if p_pid < np.float32(0.0):
            p_pid = np.float32(0.0)
        elif p_pid > np.float32(1.0):
            p_pid = np.float32(1.0)
        if p_pid > progress:
            progress = p_pid

    # 2. Absolute max_think_tokens ceiling
    if cfg.max_think_tokens > 0 and int(t_think) >= int(cfg.max_think_tokens):
        triggered = True
        p_tok = np.float32(np.float32(int(t_think) - int(cfg.max_think_tokens)) / ramp_denom)
        if p_tok < np.float32(0.0):
            p_tok = np.float32(0.0)
        elif p_tok > np.float32(1.0):
            p_tok = np.float32(1.0)
        if p_tok > progress:
            progress = p_tok

    # 3. Adaptive per-request reserve_output_tokens ceiling
    if cfg.reserve_output_tokens > 0 and int(req_max_tokens) > int(cfg.reserve_output_tokens):
        gen = int(t_generated) if int(t_generated) >= 0 else int(t_think)
        rstart = max(0, int(req_max_tokens) - int(cfg.reserve_output_tokens) - ramp_i)
        if gen >= rstart:
            triggered = True
            p_res = np.float32(np.float32(gen - rstart) / ramp_denom)
            if p_res < np.float32(0.0):
                p_res = np.float32(0.0)
            elif p_res > np.float32(1.0):
                p_res = np.float32(1.0)
            if p_res > progress:
                progress = p_res

    if not triggered:
        return 0.0

    bias_start = np.float32(cfg.bias_start)
    out = np.float32(bias_start + np.float32(progress * np.float32(bias_max - bias_start)))
    return float(out)


def cast_think_exit_apply_logit(
    row_logits: torch.Tensor,
    think_close_tok: int,
    boost: float,
    *,
    vocab_off: int = 0,
) -> bool:
    """Grammar-safe logit nudge matching Radiance `cast_think_exit_apply_logit` (`core/cvec.h`).

    Adds `boost` to `row_logits[think_close_tok - vocab_off]` ONLY when finite
    (`-inf` / `NaN` grammar masks are NEVER overridden) and within `[vocab_off, vocab_off + n)`.
    """
    n_vocab_local = int(row_logits.shape[-1])
    if boost <= 0.0 or not math.isfinite(boost) or n_vocab_local <= 0:
        return False
    if think_close_tok < vocab_off or think_close_tok >= vocab_off + n_vocab_local:
        return False
    loc = int(think_close_tok - vocab_off)
    cur = row_logits[loc]
    if not bool(torch.isfinite(cur).item()):
        return False
    row_logits[loc] = cur + float(np.float32(boost))
    return True


# ---------------------------------------------------------------------------
# Legacy programmatic ThinkExitConfig (retained for 100% backward compatibility)
# ---------------------------------------------------------------------------


@dataclass
class ThinkExitConfig:
    """Programmatic configuration for Stage-2 `</think>` exit logit nudging."""

    think_close_token_id: int
    think_open_token_id: int | None = None
    # Trigger 1: Leaky-PID gate control output threshold (`u >= pid_u_threshold`)
    pid_gate_index: int = 0
    pid_u_threshold: float = 0.5
    # Logit boost applied per unit of PID output above threshold:
    # `boost = base_boost + slope * (u - pid_u_threshold)` clamped to `max_boost`.
    base_boost: float = 4.0
    slope: float = 6.0
    max_boost: float = 20.0
    # Optional hard force when `u >= hard_force_u` (sets all other tokens to -inf)
    hard_force_u: float | None = None

    # Trigger 2 (optional token-stat safety net): soft boost after `soft_think_budget`
    # or n-gram repetition inside `<think>`.
    soft_think_budget: int | None = None
    hard_think_budget: int | None = None
    repeat_ngram_size: int = 0
    repeat_ngram_min_count: int = 3
    repeat_boost: float = 8.0


def _count_tail_ngram_repeats(tokens: list[int], n: int, window: int = 256) -> int:
    """Count occurrences of the trailing n-gram within the recent token window."""
    if n <= 0 or len(tokens) < n:
        return 0
    tail = tokens[-n:]
    start = max(0, len(tokens) - window)
    sub = tokens[start:]
    count = 0
    limit = len(sub) - n + 1
    for i in range(limit):
        if sub[i : i + n] == tail:
            count += 1
    return count


class ThinkExitLogitsProcessor:
    """Zero-KV-contamination `</think>` exit logits processor driven by CAST v3+ PID gates.

    Accepts EITHER:
    - `CastThinkExitConfig` (parsed directly from `.control-vector.json` `"cast": {"think_exit": {...}}`,
      using exact Radiance `1ea54785` `cast_think_exit_boost` + `cast_think_exit_apply_logit`), OR
    - Legacy `ThinkExitConfig` (programmatic slope/hard-force/n-gram config).

    Compatible with both vLLM V1/V2 `LogitsProcessor` (`apply(logits, ctx)`),
    direct batch application (`apply_batch_logits(logits, req_ids)`), and
    per-request callable `LogitsProcessor`.
    """

    def __init__(
        self,
        config: CastThinkExitConfig | ThinkExitConfig,
        registry: ControlVectorRegistry | None = None,
        *,
        req_id: str | None = None,
        think_close_token_id: int | None = None,
        think_exit_by_effort: dict[str, CastThinkExitConfig] | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.req_id = req_id
        self._override_close_token_id = think_close_token_id
        self.think_exit_by_effort: dict[str, CastThinkExitConfig] = (
            {str(k).strip().lower(): v for k, v in think_exit_by_effort.items()}
            if think_exit_by_effort
            else {}
        )
        # V1/V2 slot mapping: req_slot_idx -> req_id (populated by add_request)
        self._slot_to_req_id: dict[int, str] = {}
        self._slot_enabled: dict[int, bool] = {}

    @property
    def enabled(self) -> bool:
        if isinstance(self.config, CastThinkExitConfig):
            if self.config.enabled:
                return True
            return any(ec.enabled for ec in self.think_exit_by_effort.values())
        return True

    def resolve_cast_config(
        self,
        req_id: str | None = None,
        effort_override: str | None = None,
    ) -> CastThinkExitConfig:
        """Resolve per-request `CastThinkExitConfig` honoring `think_exit_by_effort`."""
        assert isinstance(self.config, CastThinkExitConfig)
        st = self.registry.get_request(req_id) if (self.registry is not None and req_id) else None
        effort = (
            effort_override
            if effort_override is not None
            else (st.reasoning_effort if st is not None else "")
        )
        # Prefer the request's active CAST bundle mapping if present
        if st is not None and st.spec.use_cast and st.spec.cast_slot_name and self.registry is not None:
            entry = self.registry.get(st.spec.cast_slot_name)
            if entry is not None and entry.cv.cast is not None:
                return entry.cv.cast.think_exit_for_effort(effort)
        if effort and self.think_exit_by_effort:
            found = self.think_exit_by_effort.get(effort.strip().lower())
            if found is not None:
                return found
        return self.config

    def resolve_close_token_id(self, req_id: str | None = None) -> int:
        if self._override_close_token_id is not None and self._override_close_token_id >= 0:
            return int(self._override_close_token_id)
        if isinstance(self.config, CastThinkExitConfig):
            eff_cfg = self.resolve_cast_config(req_id)
            if eff_cfg.think_close_token >= 0:
                return int(eff_cfg.think_close_token)
            if self.config.think_close_token >= 0:
                return int(self.config.think_close_token)
        else:
            if self.config.think_close_token_id >= 0:
                return int(self.config.think_close_token_id)
        if self.registry is not None:
            if req_id:
                st = self.registry.get_request(req_id)
                if st is not None and st.reasoning.close_token_id is not None:
                    return int(st.reasoning.close_token_id)
            if self.registry.default_reasoning.close_token_id is not None:
                return int(self.registry.default_reasoning.close_token_id)
        return -1

    def _compute_boost_cast(
        self,
        cfg: CastThinkExitConfig,
        req_id: str | None,
        output_tokens: list[int] | None = None,
        req_max_tokens_override: int | None = None,
    ) -> tuple[float, bool]:
        eff_cfg = self.resolve_cast_config(req_id)
        if not eff_cfg.enabled:
            return 0.0, False
        st = self.registry.get_request(req_id) if (self.registry is not None and req_id) else None
        close_tok = self.resolve_close_token_id(req_id)

        if st is not None:
            if not st.in_think or st.think_done:
                return 0.0, False
            # Only apply for requests using CAST (or when no registry spec filters it out)
            if not st.spec.use_cast or st.spec.cast_slot_name is None:
                return 0.0, False
            t_think = st.think_body_tokens
            t_gen = len(output_tokens) if output_tokens is not None else len(st.output_token_ids)
            req_max = (
                int(req_max_tokens_override)
                if req_max_tokens_override is not None
                else int(st.req_max_tokens)
            )
            pid_u = 0.0
            pid_u_max = 1.0
            if eff_cfg.pid_gate_index >= 0 and self.registry is not None:
                cast_name = st.spec.cast_slot_name
                entry = self.registry.get(cast_name)
                if entry is not None and entry.cv.cast is not None:
                    gates = entry.cv.cast.gates
                    if 0 <= eff_cfg.pid_gate_index < len(gates):
                        pid_u_max = float(gates[eff_cfg.pid_gate_index].u_max)
                # Prefer committed pid_last_u[card, k], fall back to st.last_pid_u
                if cast_name in self.registry._cast_pid_last_u:
                    lu = self.registry._cast_pid_last_u[cast_name]
                    if 0 <= st.card < lu.shape[0] and 0 <= eff_cfg.pid_gate_index < lu.shape[1]:
                        pid_u = float(lu[st.card, eff_cfg.pid_gate_index].item())
                if pid_u == 0.0 and st.last_pid_u is not None and st.last_pid_u.numel() > 0:
                    if 0 <= eff_cfg.pid_gate_index < st.last_pid_u.shape[-1]:
                        pid_u = float(st.last_pid_u[-1, eff_cfg.pid_gate_index].item())
        else:
            if output_tokens is None:
                return 0.0, False
            if close_tok >= 0 and close_tok in output_tokens:
                return 0.0, False
            t_think = len(output_tokens)
            t_gen = len(output_tokens)
            req_max = int(req_max_tokens_override or 0)
            pid_u = 0.0
            pid_u_max = 1.0

        boost = cast_think_exit_boost(
            eff_cfg,
            in_think=True,
            t_think=t_think,
            pid_u=pid_u,
            pid_u_max=pid_u_max,
            t_generated=t_gen,
            req_max_tokens=req_max,
        )
        return boost, False

    def _compute_boost_for_req(
        self,
        req_id: str | None,
        output_tokens: list[int] | None = None,
        req_max_tokens_override: int | None = None,
    ) -> tuple[float, bool]:
        """Return `(logit_boost, hard_force)` for a single request."""
        if isinstance(self.config, CastThinkExitConfig):
            return self._compute_boost_cast(
                self.config, req_id, output_tokens, req_max_tokens_override
            )

        cfg = self.config
        st = self.registry.get_request(req_id) if (self.registry is not None and req_id) else None

        # Only fire while inside `<think>`!
        if st is not None:
            if not st.in_think or st.think_done:
                return 0.0, False
            think_len = st.think_body_tokens
            toks = output_tokens if output_tokens is not None else st.output_token_ids
        else:
            if output_tokens is None:
                return 0.0, False
            # Infer whether we are still inside `<think>` from output tokens
            if cfg.think_close_token_id in output_tokens:
                return 0.0, False
            think_len = len(output_tokens)
            toks = output_tokens

        boost = 0.0
        hard_force = False

        # 1. Hard thinking token budget
        if cfg.hard_think_budget is not None and think_len >= cfg.hard_think_budget:
            return cfg.max_boost, True

        # 2. Leaky-PID gate trigger
        if st is not None and st.last_pid_u is not None and st.last_pid_u.numel() > 0:
            g_idx = cfg.pid_gate_index
            if 0 <= g_idx < st.last_pid_u.shape[-1]:
                u_val = float(st.last_pid_u[-1, g_idx].item())
                if cfg.hard_force_u is not None and u_val >= cfg.hard_force_u:
                    return cfg.max_boost, True
                if u_val >= cfg.pid_u_threshold:
                    boost = max(
                        boost,
                        min(
                            cfg.max_boost,
                            cfg.base_boost + cfg.slope * (u_val - cfg.pid_u_threshold),
                        ),
                    )

        # 3. Soft thinking budget ramp
        if cfg.soft_think_budget is not None and think_len >= cfg.soft_think_budget:
            over = think_len - cfg.soft_think_budget
            boost = max(boost, min(cfg.max_boost, cfg.base_boost + 0.02 * over))

        # 4. N-gram repetition trigger inside `<think>`
        if cfg.repeat_ngram_size > 0 and toks:
            rep = _count_tail_ngram_repeats(toks, cfg.repeat_ngram_size)
            if rep >= cfg.repeat_ngram_min_count:
                boost = max(boost, min(cfg.max_boost, cfg.repeat_boost))

        return boost, hard_force

    def _apply_to_row(
        self,
        row_logits: torch.Tensor,
        boost: float,
        hard_force: bool,
        *,
        req_id: str | None = None,
        vocab_off: int = 0,
    ) -> torch.Tensor:
        tok_id = self.resolve_close_token_id(req_id)
        if tok_id < 0:
            return row_logits
        if hard_force:
            loc = tok_id - vocab_off
            if loc < 0 or loc >= row_logits.shape[-1]:
                return row_logits
            if not bool(torch.isfinite(row_logits[loc]).item()):
                return row_logits
            keep = row_logits[loc].clone()
            row_logits.fill_(float("-inf"))
            row_logits[loc] = keep
            return row_logits
        cast_think_exit_apply_logit(row_logits, tok_id, boost, vocab_off=vocab_off)
        return row_logits

    def apply_batch_logits(
        self,
        logits: torch.Tensor,
        req_ids: Sequence[str],
        *,
        vocab_off: int = 0,
    ) -> torch.Tensor:
        """Apply Stage-2 `</think>` logit nudging across a `[num_reqs, vocab]` logits tensor."""
        if not self.enabled or logits.ndim < 2:
            return logits
        n = min(int(logits.shape[0]), len(req_ids))
        for i in range(n):
            rid = str(req_ids[i])
            boost, hard_force = self._compute_boost_for_req(rid)
            if boost > 0.0 or hard_force:
                self._apply_to_row(logits[i], boost, hard_force, req_id=rid, vocab_off=vocab_off)
        return logits

    # ---- Callable LogitsProcessor interface (2-arg or 3-arg) ----

    def __call__(self, *args: Any) -> torch.Tensor:
        if len(args) == 2:
            output_ids, logits = args
        elif len(args) == 3:
            _prompt_ids, output_ids, logits = args
        else:
            raise TypeError(f"Expected 2 or 3 arguments, got {len(args)}")

        if not self.enabled:
            return logits
        boost, hard_force = self._compute_boost_for_req(self.req_id, list(output_ids))
        if boost <= 0.0 and not hard_force:
            return logits
        out = logits.clone()
        self._apply_to_row(out, boost, hard_force, req_id=self.req_id)
        return out

    # ---- vLLM V1/V2 LogitsProcessor interface ----

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        return None

    def add_request(self, req_idx: int, sampling_params: Any, req_id: str | None = None) -> bool:
        rid = req_id
        if rid is None and getattr(sampling_params, "extra_args", None):
            rid = sampling_params.extra_args.get("_cast_req_id")
        if rid is not None:
            self._slot_to_req_id[int(req_idx)] = str(rid)
        self._slot_enabled[int(req_idx)] = True
        return True

    def apply_staged_writes(self) -> None:
        return None

    def apply(self, logits: torch.Tensor, ctx: Any) -> torch.Tensor:
        """Apply Stage-2 `</think>` logit nudging across a vLLM V1/V2 batch."""
        if not self.enabled:
            return logits
        slot_ids = ctx.expanded_idx_mapping.detach().cpu().tolist()
        for row_i, slot_idx in enumerate(slot_ids):
            if not self._slot_enabled.get(int(slot_idx), False):
                continue
            rid = self._slot_to_req_id.get(int(slot_idx))
            boost, hard_force = self._compute_boost_for_req(rid)
            if boost > 0.0 or hard_force:
                self._apply_to_row(logits[row_i], boost, hard_force, req_id=rid)
        return logits
