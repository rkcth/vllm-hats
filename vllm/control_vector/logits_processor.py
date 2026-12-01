# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Phase-1 Ready Stage-2 `</think>` Exit LogitsProcessor for vLLM.

Allows an active CAST v3+ Leaky-PID gate (`u_t >= trigger_u`) OR a token-stat
repetition/budget trigger inside `<think>` to apply a clean, zero-KV-contamination
`</think>` logit boost (or forced close) during sampling.

Supports BOTH vLLM logits processor conventions:
1. vLLM V1/V2 `LogitsProcessor` interface (`add_request`, `apply(logits, ctx)`),
2. Callable `LogitsProcessor`: `(output_ids, logits) -> logits` or
   `(prompt_ids, output_ids, logits) -> logits`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .state import ControlVectorRegistry


@dataclass
class ThinkExitConfig:
    """Configuration for Stage-2 `</think>` exit logit nudging."""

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

    Compatible with both vLLM V1/V2 `LogitsProcessor` (`apply(logits, ctx)`) and
    per-request callable `LogitsProcessor`.
    """

    def __init__(
        self,
        config: ThinkExitConfig,
        registry: ControlVectorRegistry | None = None,
        *,
        req_id: str | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.req_id = req_id
        # V1/V2 slot mapping: req_slot_idx -> req_id (populated by add_request)
        self._slot_to_req_id: dict[int, str] = {}
        self._slot_enabled: dict[int, bool] = {}

    def _compute_boost_for_req(
        self,
        req_id: str | None,
        output_tokens: list[int] | None = None,
    ) -> tuple[float, bool]:
        """Return `(logit_boost, hard_force)` for a single request."""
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

    def _apply_to_row(self, row_logits: torch.Tensor, boost: float, hard_force: bool) -> torch.Tensor:
        tok_id = self.config.think_close_token_id
        if tok_id < 0 or tok_id >= row_logits.shape[-1]:
            return row_logits
        # Never re-inflate grammar-masked (`-inf`) tokens!
        if torch.isneginf(row_logits[tok_id]):
            return row_logits
        if hard_force:
            keep = row_logits[tok_id].clone()
            row_logits.fill_(float("-inf"))
            row_logits[tok_id] = keep
            return row_logits
        if boost > 0.0:
            row_logits[tok_id] = row_logits[tok_id] + boost
        return row_logits

    # ---- Callable LogitsProcessor interface (2-arg or 3-arg) ----

    def __call__(self, *args: Any) -> torch.Tensor:
        if len(args) == 2:
            output_ids, logits = args
        elif len(args) == 3:
            _prompt_ids, output_ids, logits = args
        else:
            raise TypeError(f"Expected 2 or 3 arguments, got {len(args)}")

        boost, hard_force = self._compute_boost_for_req(self.req_id, list(output_ids))
        if boost <= 0.0 and not hard_force:
            return logits
        out = logits.clone()
        self._apply_to_row(out, boost, hard_force)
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
        slot_ids = ctx.expanded_idx_mapping.detach().cpu().tolist()
        for row_i, slot_idx in enumerate(slot_ids):
            if not self._slot_enabled.get(int(slot_idx), False):
                continue
            rid = self._slot_to_req_id.get(int(slot_idx))
            boost, hard_force = self._compute_boost_for_req(rid)
            if boost > 0.0 or hard_force:
                self._apply_to_row(logits[row_i], boost, hard_force)
        return logits
