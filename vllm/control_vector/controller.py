# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stock-vLLM V1 integration and general plugin for Radiance CAST v3+ control vectors.

Works immediately on unmodified stock `vllm` (no fork required) via:
1. Direct Python attachment (`VLLMCastV3Controller` / `attach_to_model`), OR
2. Automatic vLLM `vllm.general_plugins` entry point (`register_vllm_plugin`),
   controlled via environment variables:
   - `VLLM_CAST_V3_DIR`: directory containing `.control-vector.gguf` + `.json` bundles
   - `VLLM_CAST_V3_FILES`: optional comma-separated `slot_name=/path/to/file.gguf` list
   - `VLLM_CAST_V3_DEFAULT`: `"1"` / `"true"` to enable default/auto slot when unspecified
   - `VLLM_CAST_V3_THINK_OPEN` / `VLLM_CAST_V3_THINK_CLOSE`: optional token IDs
   - `VLLM_CAST_V3_HC`: hyper-connection stream count (default 1)
   - `VLLM_CAST_V3_CUDA_GRAPH`: `"1"` (default) for CUDA-Graph + `torch.compile(fullgraph=True)`
     static GPU buffer execution; set `"0"` for eager dynamic-hook fallback.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .cuda_graph_runtime import StaticBatchBuffers, register_static_buffers
from .loader import CastThinkExitConfig, ControlVector, CvecTune
from .logits_processor import ThinkExitConfig, ThinkExitLogitsProcessor
from .runtime import CastV3RuntimeEngine
from .state import BatchControlPlan, ControlVectorRegistry, ReasoningConfig

logger = logging.getLogger(__name__)

# Active per-step BatchControlPlan (used in eager fallback mode; static CUDA-Graph mode
# reads strictly from fixed-address device buffers with zero contextvar / Python branching!)
_ACTIVE_PLAN: contextvars.ContextVar[BatchControlPlan | None] = contextvars.ContextVar(
    "vllm_cast_v3_active_plan", default=None
)

# Global singleton controller for stock-vLLM plugin mode (shared between worker & endpoint plugin)
_GLOBAL_CONTROLLER: "VLLMCastV3Controller | None" = None


def _env_cuda_graph_enabled() -> bool:
    return os.environ.get("VLLM_CAST_V3_CUDA_GRAPH", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def get_global_controller() -> "VLLMCastV3Controller | None":
    return _GLOBAL_CONTROLLER


def set_global_controller(ctrl: "VLLMCastV3Controller | None") -> None:
    global _GLOBAL_CONTROLLER
    _GLOBAL_CONTROLLER = ctrl


def find_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, int]:
    """Locate decoder layer list across Qwen2/3/3.5/3.8, Llama, Mistral, and MoE models.

    Returns `(layers_module_list, start_layer_index)`.
    """
    candidates = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, Sequence)) and len(obj) > 0:
            parent = model
            for attr in path[:-1]:
                parent = getattr(parent, attr)
            start_layer = int(getattr(parent, "start_layer", 0))
            return obj, start_layer  # type: ignore[return-value]
    raise ValueError(
        f"Could not locate decoder layers on model {type(model).__name__}. "
        "Pass `layers=` explicitly to `ModelControlVectorHooks`."
    )


def infer_model_dims(model: nn.Module, layers: nn.ModuleList) -> tuple[int | None, int]:
    """Best-effort inference of `(n_embd, n_layers)` from model config or weights."""
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    n_embd = getattr(cfg, "hidden_size", None) if cfg is not None else None
    n_layers = getattr(cfg, "num_hidden_layers", None) if cfg is not None else None
    if n_layers is None:
        n_layers = len(layers)
    return (int(n_embd) if n_embd is not None else None), int(n_layers)


class ModelControlVectorHooks:
    """Forward post-hooks attached to transformer decoder layers `model.layers[l]`.

    Supports TWO modes:
    1. **CUDA-Graph / `torch.compile(fullgraph=True)` static-buffer mode** (`static_handle_id != None`):
       Invokes `torch.ops.vllm_cast_v3.apply_layer_residual` / `apply_layer_inplace`
       with ZERO Python control flow, ZERO `.item()`, ZERO graph breaks, and exact `0.0f`
       preservation on unsteered / inactive / CUDA-graph padding rows!
    2. **Eager fallback mode** (`static_handle_id is None`, `VLLM_CAST_V3_CUDA_GRAPH=0`):
       Calls `CastV3RuntimeEngine.apply_layer` dynamically via `_ACTIVE_PLAN`.
    """

    def __init__(
        self,
        model: nn.Module,
        engine: CastV3RuntimeEngine,
        *,
        layers: nn.ModuleList | None = None,
        start_layer: int | None = None,
        static_handle_id: int | None = None,
    ) -> None:
        self.model = model
        self.engine = engine
        self.static_handle_id = static_handle_id
        if layers is None:
            layers, inferred_start = find_decoder_layers(model)
            self.layers = layers
            self.start_layer = inferred_start if start_layer is None else start_layer
        else:
            self.layers = layers
            self.start_layer = 0 if start_layer is None else start_layer
        self._handles: list[Any] = []

    def attach(self) -> "ModelControlVectorHooks":
        if self._handles:
            return self
        for local_idx, layer_mod in enumerate(self.layers):
            global_layer_idx = self.start_layer + local_idx
            # Radiance never steers layer 0 (direction.0 does not exist),
            # but we start hooking from layer 1 onward.
            if global_layer_idx < 1:
                continue
            if self.static_handle_id is not None:
                hook_fn = self._make_static_hook(global_layer_idx, self.static_handle_id)
            else:
                hook_fn = self._make_eager_hook(global_layer_idx)
            handle = layer_mod.register_forward_hook(hook_fn)
            self._handles.append(handle)
        logger.info(
            "vllm_cast_v3: attached %s forward hooks to %d decoder layers (start_layer=%d)",
            "static-cudagraph" if self.static_handle_id is not None else "eager",
            len(self._handles),
            self.start_layer,
        )
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_static_hook(self, layer_idx: int, handle_id: int):
        """100% `torch.compile(fullgraph=True)` & CUDA-Graph capturable forward post-hook."""

        def _static_post_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if (
                isinstance(output, tuple)
                and len(output) == 2
                and isinstance(output[0], torch.Tensor)
                and isinstance(output[1], torch.Tensor)
                and output[0].shape == output[1].shape
            ):
                torch.ops.vllm_cast_v3.apply_layer_residual(
                    output[0], output[1], layer_idx, handle_id
                )
                return output
            if isinstance(output, torch.Tensor):
                torch.ops.vllm_cast_v3.apply_layer_inplace(output, layer_idx, handle_id)
                return output
            if isinstance(output, tuple) and len(output) >= 1 and isinstance(output[0], torch.Tensor):
                torch.ops.vllm_cast_v3.apply_layer_inplace(output[0], layer_idx, handle_id)
                return output
            return output

        return _static_post_hook

    def _make_eager_hook(self, layer_idx: int):
        def _post_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            plan = _ACTIVE_PLAN.get()
            if plan is None:
                return output

            # Case A: vLLM DecoderLayer returning `(hidden_states, residual)` where both
            # are tensors of matching shape (fused-add-RMSNorm residual convention).
            if (
                isinstance(output, tuple)
                and len(output) == 2
                and isinstance(output[0], torch.Tensor)
                and isinstance(output[1], torch.Tensor)
                and output[0].shape == output[1].shape
            ):
                hidden_states, residual = output
                h_full = hidden_states + residual
                h_steered, mod_mask = self.engine.apply_layer(layer_idx, h_full, plan)
                if not bool(torch.any(mod_mask).item()):
                    return output
                orig_shape = hidden_states.shape
                m_view = mod_mask.reshape(*orig_shape[:-1], 1)
                new_hidden = torch.where(m_view, torch.zeros_like(hidden_states), hidden_states)
                new_residual = torch.where(m_view, h_steered, residual)
                return (new_hidden, new_residual)

            # Case B: Plain tensor output (`[T, hc*D]` or `[B, S, hc*D]`)
            if isinstance(output, torch.Tensor):
                h_steered, mod_mask = self.engine.apply_layer(layer_idx, output, plan)
                if not bool(torch.any(mod_mask).item()):
                    return output
                return h_steered

            # Case C: HuggingFace DecoderLayer returning `(hidden_states, ...)`
            if isinstance(output, tuple) and len(output) >= 1 and isinstance(output[0], torch.Tensor):
                h_steered, mod_mask = self.engine.apply_layer(layer_idx, output[0], plan)
                if not bool(torch.any(mod_mask).item()):
                    return output
                return (h_steered,) + output[1:]

            return output

        return _post_hook


class VLLMCastV3Controller:
    """High-level controller binding `ControlVectorRegistry`, `StaticBatchBuffers` (CUDA-Graph),
    `CastV3RuntimeEngine` (eager fallback), `ThinkExitLogitsProcessor`, and vLLM V1 runner lifecycle."""

    def __init__(
        self,
        registry: ControlVectorRegistry,
        *,
        use_fp64_accum: bool = False,
        use_cuda_graph: bool | None = None,
        max_num_batched_tokens: int = 8192,
        think_exit_config: CastThinkExitConfig | ThinkExitConfig | None = None,
    ) -> None:
        self.registry = registry
        self.engine = CastV3RuntimeEngine(registry, use_fp64_accum=use_fp64_accum)
        self.use_cuda_graph = (
            _env_cuda_graph_enabled() if use_cuda_graph is None else bool(use_cuda_graph)
        )
        self.max_num_batched_tokens = max(1, int(max_num_batched_tokens))
        self.static_buffers: StaticBatchBuffers | None = None
        self._static_handle_id: int | None = None
        self.hooks: ModelControlVectorHooks | None = None
        self.last_plan: BatchControlPlan | None = None
        self._explicit_think_exit = think_exit_config is not None
        self.think_exit_processor: ThinkExitLogitsProcessor | None = (
            ThinkExitLogitsProcessor(think_exit_config, registry)
            if think_exit_config is not None
            else None
        )
        if not self._explicit_think_exit:
            self.refresh_think_exit()

    def refresh_think_exit(self) -> ThinkExitLogitsProcessor | None:
        """Auto-wire `ThinkExitLogitsProcessor` when a loaded CAST bundle has `think_exit.enabled == True`.

        Leaves `self.think_exit_processor = None` (0% overhead!) when no loaded bundle enables it.
        """
        if self._explicit_think_exit:
            return self.think_exit_processor
        active = self.registry.get_active_think_exit()
        if active is None:
            self.think_exit_processor = None
            return None
        _slot_name, te_cfg, bundle = active
        self.think_exit_processor = ThinkExitLogitsProcessor(
            te_cfg,
            self.registry,
            think_exit_by_effort=bundle.think_exit_by_effort,
        )
        return self.think_exit_processor

    def sync_static_banks(self) -> None:
        """Refresh static GPU weight banks and auto-wired think_exit after registry mutations."""
        if self.static_buffers is not None:
            self.static_buffers.sync_weight_banks()
        self.refresh_think_exit()

    def set_fence_vocab_from_tokenizer(self, tokenizer: Any) -> Any:
        """Pre-scan `tokenizer` once for Guard 2 (`cast.suspend_in_code_fences`)."""
        return self.registry.set_fence_vocab_from_tokenizer(tokenizer)

    def attach_model(
        self,
        model: nn.Module,
        *,
        max_num_batched_tokens: int | None = None,
    ) -> ModelControlVectorHooks:
        layers, start_layer = find_decoder_layers(model)
        n_embd, n_layers = infer_model_dims(model, layers)
        if self.registry.n_embd is None and n_embd is not None:
            self.registry.n_embd = n_embd
        if self.registry.n_layers is None:
            self.registry.n_layers = n_layers
        # Move registry tensors onto the model's device if possible
        model_dev = self.registry.device
        try:
            first_param = next(model.parameters())
            model_dev = first_param.device
            self.registry.to(model_dev)
        except StopIteration:
            pass

        if max_num_batched_tokens is not None and max_num_batched_tokens > self.max_num_batched_tokens:
            self.max_num_batched_tokens = int(max_num_batched_tokens)

        if self.use_cuda_graph:
            self.static_buffers = StaticBatchBuffers(
                self.registry,
                max_num_batched_tokens=self.max_num_batched_tokens,
                device=model_dev,
            )
            self._static_handle_id = register_static_buffers(self.static_buffers)
        else:
            self.static_buffers = None
            self._static_handle_id = None

        self.refresh_think_exit()
        self.hooks = ModelControlVectorHooks(
            model,
            self.engine,
            layers=layers,
            start_layer=start_layer,
            static_handle_id=self._static_handle_id,
        ).attach()
        return self.hooks

    def detach_model(self) -> None:
        if self.hooks is not None:
            self.hooks.detach()
            self.hooks = None

    def prepare_step(
        self,
        plan: BatchControlPlan | None,
        *,
        padded_num_tokens: int | None = None,
    ) -> None:
        """Prepare static GPU buffers (outside CUDA Graph replay) for a forward step."""
        self.last_plan = plan
        if self.static_buffers is not None:
            self.static_buffers.prepare_step_static(plan, padded_num_tokens=padded_num_tokens)

    def finish_step(self, plan: BatchControlPlan | None) -> None:
        """Sync latched route / OOD / cond_active / PID preview from static GPU buffers back."""
        if self.static_buffers is not None and plan is not None:
            self.static_buffers.sync_state_to_registry(plan)

    @contextlib.contextmanager
    def step_context(
        self,
        plan: BatchControlPlan | None,
        *,
        padded_num_tokens: int | None = None,
    ) -> Iterator[BatchControlPlan | None]:
        """Activate `plan` for the duration of a single model forward pass."""
        self.prepare_step(plan, padded_num_tokens=padded_num_tokens)
        token = _ACTIVE_PLAN.set(plan)
        try:
            yield plan
        finally:
            _ACTIVE_PLAN.reset(token)
            self.finish_step(plan)

    def prepare_v1_batch(self, input_batch: Any) -> BatchControlPlan | None:
        """Build a `BatchControlPlan` from a vLLM V1 `InputBatch`."""
        if not self.registry.has_any():
            return None
        req_ids = list(getattr(input_batch, "req_ids", []))
        if not req_ids:
            return None
        qsl = getattr(input_batch, "query_start_loc_np", None)
        if qsl is not None:
            query_start_loc = [int(x) for x in qsl[: len(req_ids) + 1]]
        else:
            nst = getattr(input_batch, "num_scheduled_tokens", None)
            query_start_loc = [0]
            acc = 0
            for n in nst:
                acc += int(n)
                query_start_loc.append(acc)
        positions = getattr(input_batch, "positions")
        n_tok = query_start_loc[-1]
        return self.registry.build_batch_plan(req_ids, query_start_loc, positions[:n_tok])

    def on_v1_add_requests(self, scheduler_output: Any) -> None:
        """Hook for `GPUModelRunner.add_requests(scheduler_output)`.

        Performs a cheap `st_mtime_ns` sync check against the cross-process manifest
        so hot-uploaded / retuned slots from `APIServer` are immediately visible in
        separate `EngineCore` processes, and NEVER raises on unknown or invalid slot
        names (logs a warning and safely falls back to `"off"`).
        """
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
        if not new_reqs:
            return
        # Fast stat() check (~1 us when unchanged) to pick up APIServer admin mutations
        if self.registry.sync_from_manifest():
            self.sync_static_banks()
        for req_data in new_reqs:
            req_id = str(getattr(req_data, "req_id"))
            sp = getattr(req_data, "sampling_params", None)
            selector = extract_control_vector_selector(sp)
            max_tokens = int(getattr(sp, "max_tokens", 0) or 0) if sp is not None else 0
            reasoning_effort = extract_reasoning_effort(sp)
            cast_suppress_steer = extract_cast_suppress_steer(sp)
            cast_continued_text = extract_cast_continued_text(sp)
            prompt_ids = list(
                getattr(req_data, "prompt_token_ids", None)
                or getattr(req_data, "prefill_token_ids", None)
                or []
            )
            try:
                if selector is not None or self.registry.default_enabled:
                    self.registry.add_request(
                        req_id,
                        selector,
                        prompt_ids,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                        cast_suppress_steer=cast_suppress_steer,
                        cast_continued_text=cast_continued_text,
                    )
                else:
                    # Register with off spec so mixed batches know req_id is unsteered
                    self.registry.add_request(
                        req_id,
                        "off",
                        prompt_ids,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                        cast_suppress_steer=cast_suppress_steer,
                        cast_continued_text=cast_continued_text,
                    )
            except (KeyError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "vllm_cast_v3: req %s requested unavailable/invalid control_vector=%r "
                    "(%s); falling back safely to 'off' without crashing EngineCore",
                    req_id,
                    selector,
                    exc,
                )
                self.registry.add_request(
                    req_id,
                    "off",
                    prompt_ids,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    cast_suppress_steer=cast_suppress_steer,
                    cast_continued_text=cast_continued_text,
                )

    def on_v1_remove_request(self, req_id: str) -> None:
        self.registry.remove_request(str(req_id))

    def apply_v1_think_exit_logits(
        self,
        logits: torch.Tensor,
        input_batch: Any,
        *,
        vocab_off: int = 0,
    ) -> torch.Tensor:
        """Apply Stage-2 Zero-KV `</think>` logit boost in-place if enabled (0% overhead when off)."""
        proc = self.think_exit_processor
        if proc is None or not proc.enabled:
            return logits
        req_ids = getattr(input_batch, "req_ids", None)
        if not req_ids:
            return logits
        return proc.apply_batch_logits(logits, req_ids, vocab_off=vocab_off)

    def on_v1_sample_commit(
        self,
        input_batch: Any,
        sampled_token_ids: Any,
        num_sampled: Any | None = None,
    ) -> int:
        """Commit strictly accepted tokens after V1 `sample_tokens()` / speculative verify.

        Handles both standard decode (1 token per request) and speculative decoding
        (where `sampled_token_ids` is `[num_reqs, 1 + num_spec]` and `num_sampled`
        gives the exact accepted count per request, discarding rejected draft tokens!).
        """
        plan = self.last_plan
        if plan is None:
            return 0
        req_ids = list(getattr(input_batch, "req_ids", []))
        if not req_ids:
            return 0

        accepted_by_req: dict[str, list[int]] = {}
        committed_rows_by_req: dict[str, int] = {}

        if isinstance(sampled_token_ids, torch.Tensor):
            toks_cpu = sampled_token_ids.detach().cpu()
            ns_list = (
                num_sampled.detach().cpu().tolist()
                if isinstance(num_sampled, torch.Tensor)
                else (list(num_sampled) if num_sampled is not None else None)
            )
            for i, rid in enumerate(req_ids):
                if i >= toks_cpu.shape[0]:
                    break
                row = toks_cpu[i]
                if row.ndim == 0:
                    tok_list = [int(row.item())]
                else:
                    raw_list = [int(x) for x in row.tolist()]
                    if ns_list is not None:
                        k = max(0, int(ns_list[i]))
                        tok_list = raw_list[:k]
                    else:
                        tok_list = [t for t in raw_list if t >= 0]
                accepted_by_req[rid] = tok_list
                committed_rows_by_req[rid] = len(tok_list)
        elif isinstance(sampled_token_ids, list):
            for i, rid in enumerate(req_ids):
                if i >= len(sampled_token_ids):
                    break
                item = sampled_token_ids[i]
                tok_list = (
                    [int(t) for t in item if int(t) >= 0]
                    if isinstance(item, (list, tuple))
                    else [int(item)]
                )
                accepted_by_req[rid] = tok_list
                committed_rows_by_req[rid] = len(tok_list)

        return self.registry.commit_step(plan, accepted_by_req, committed_rows_by_req)


def extract_control_vector_selector(sampling_params: Any) -> Any:
    """Extract `control_vector` selector from `SamplingParams` or `extra_args`."""
    if sampling_params is None:
        return None
    direct = getattr(sampling_params, "control_vector", None)
    if direct is not None:
        return direct
    extra = getattr(sampling_params, "extra_args", None)
    if isinstance(extra, dict) and "control_vector" in extra:
        return extra["control_vector"]
    return None


def extract_reasoning_effort(sampling_params: Any) -> str:
    """Extract normalized `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) from SamplingParams."""
    if sampling_params is None:
        return ""
    direct = getattr(sampling_params, "reasoning_effort", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip().lower()
    extra = getattr(sampling_params, "extra_args", None)
    if isinstance(extra, dict):
        re_val = extra.get("reasoning_effort")
        if isinstance(re_val, str) and re_val.strip():
            return re_val.strip().lower()
    return ""


def extract_cast_suppress_steer(sampling_params: Any) -> bool:
    """Extract Guard 1 `cast_suppress_steer` flag from SamplingParams or structured/guided decoding."""
    if sampling_params is None:
        return False
    if bool(getattr(sampling_params, "cast_suppress_steer", False)):
        return True
    if getattr(sampling_params, "structured_outputs", None) is not None:
        return True
    if getattr(sampling_params, "guided_decoding", None) is not None:
        return True
    extra = getattr(sampling_params, "extra_args", None)
    if isinstance(extra, dict) and bool(extra.get("cast_suppress_steer", False)):
        return True
    return False


def extract_cast_continued_text(sampling_params: Any) -> str:
    """Extract optional Guard 2 assistant-prefill continuation text from SamplingParams."""
    if sampling_params is None:
        return ""
    direct = getattr(sampling_params, "cast_continued_text", None)
    if isinstance(direct, str) and direct:
        return direct
    extra = getattr(sampling_params, "extra_args", None)
    if isinstance(extra, dict):
        val = extra.get("cast_continued_text")
        if isinstance(val, str) and val:
            return val
    return ""


def attach_to_model(
    model: nn.Module,
    registry: ControlVectorRegistry,
    *,
    use_fp64_accum: bool = False,
    use_cuda_graph: bool | None = None,
    max_num_batched_tokens: int = 8192,
    think_exit_config: CastThinkExitConfig | ThinkExitConfig | None = None,
) -> VLLMCastV3Controller:
    """Convenience helper to attach CAST v3+ hooks directly to any PyTorch/HF/vLLM model."""
    ctrl = VLLMCastV3Controller(
        registry,
        use_fp64_accum=use_fp64_accum,
        use_cuda_graph=use_cuda_graph,
        max_num_batched_tokens=max_num_batched_tokens,
        think_exit_config=think_exit_config,
    )
    ctrl.attach_model(model)
    return ctrl


def _ensure_sync_file_env() -> str:
    """Ensure a shared cross-process sync manifest path is exported in `os.environ`
    before vLLM spawns child `EngineCore` / worker processes."""
    existing = os.environ.get("VLLM_CAST_V3_SYNC_FILE", "").strip()
    if existing:
        return existing
    sync_path = str(Path(tempfile.gettempdir()) / f"vllm_cast_v3_sync_{os.getpid()}.json")
    os.environ["VLLM_CAST_V3_SYNC_FILE"] = sync_path
    return sync_path


def _build_controller_from_env() -> VLLMCastV3Controller:
    sync_path = _ensure_sync_file_env()
    n_hc = int(os.environ.get("VLLM_CAST_V3_HC", "1"))
    open_tok = os.environ.get("VLLM_CAST_V3_THINK_OPEN")
    close_tok = os.environ.get("VLLM_CAST_V3_THINK_CLOSE")
    open_seq_env = os.environ.get("VLLM_CAST_V3_THINK_OPEN_TOKENS", "").strip()
    close_seq_env = os.environ.get("VLLM_CAST_V3_THINK_CLOSE_TOKENS", "").strip()
    open_seq = tuple(int(x.strip()) for x in open_seq_env.split(",") if x.strip()) if open_seq_env else ()
    close_seq = tuple(int(x.strip()) for x in close_seq_env.split(",") if x.strip()) if close_seq_env else ()
    reasoning = ReasoningConfig(
        open_token_id=int(open_tok) if open_tok else None,
        close_token_id=int(close_tok) if close_tok else None,
        open_seq=open_seq,
        close_seq=close_seq,
        starts_open=os.environ.get("VLLM_CAST_V3_STARTS_OPEN", "0") in ("1", "true", "True"),
    )
    registry = ControlVectorRegistry(
        n_hc=n_hc, default_reasoning=reasoning, sync_file=sync_path
    )

    cvec_dir = os.environ.get("VLLM_CAST_V3_DIR", "").strip()
    if cvec_dir and Path(cvec_dir).is_dir():
        loaded = registry.load_directory(cvec_dir, _write_manifest=False)
        logger.info(
            "vllm_cast_v3: loaded %d control vector(s) from %s: %s",
            len(loaded),
            cvec_dir,
            loaded,
        )

    cvec_files = os.environ.get("VLLM_CAST_V3_FILES", "").strip()
    if cvec_files:
        for spec in cvec_files.split(","):
            spec = spec.strip()
            if not spec:
                continue
            if "=" in spec:
                sname, fpath = spec.split("=", 1)
                registry.load_file(sname.strip(), fpath.strip(), _write_manifest=False)
            else:
                p = Path(spec)
                registry.load_file(
                    p.stem.replace(".control-vector", ""), p, _write_manifest=False
                )

    if os.environ.get("VLLM_CAST_V3_DEFAULT", "0") in ("1", "true", "True"):
        if registry.has_any():
            registry.set_default_enabled(True, _write_manifest=False)

    # Pick up any pre-existing manifest written by APIServer, else publish initial state
    if Path(sync_path).is_file():
        registry.sync_from_manifest(force=True)
    else:
        registry.write_sync_manifest()

    return VLLMCastV3Controller(registry)


def patch_vllm_v1_runner(controller: VLLMCastV3Controller) -> bool:
    """Monkey-patch stock vLLM V1 `GPUModelRunner` in-place (zero fork required!).

    Supports full CUDA Graph capture & replay AND `torch.compile(fullgraph=True)` via
    fixed-address `StaticBatchBuffers`, plus automatic Stage-2 Zero-KV `</think>` exit
    when a loaded CAST bundle has `think_exit.enabled == True`.

    Returns True if `GPUModelRunner` was found and patched, False if `vllm` is not installed.
    """
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except Exception:
        logger.debug("vllm_cast_v3: stock vLLM V1 GPUModelRunner not importable; skipping patch")
        return False

    if getattr(GPUModelRunner, "_vllm_cast_v3_patched", False):
        return True

    orig_load_model = GPUModelRunner.load_model
    orig_add_requests = GPUModelRunner.add_requests
    orig_remove_request = GPUModelRunner._remove_request
    orig_execute_model = GPUModelRunner.execute_model
    orig_sample_tokens = GPUModelRunner.sample_tokens
    orig_sample = getattr(GPUModelRunner, "sample", None)

    def _wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_load_model(self, *args, **kwargs)
        if getattr(self, "model", None) is not None:
            max_tok = max(8192, int(getattr(self, "max_num_tokens", 8192) or 8192))
            controller.attach_model(self.model, max_num_batched_tokens=max_tok)
        return res

    def _wrapped_add_requests(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_add_requests(self, scheduler_output, *args, **kwargs)
        controller.on_v1_add_requests(scheduler_output)
        return res

    def _wrapped_remove_request(self: Any, req_id: str, *args: Any, **kwargs: Any) -> Any:
        controller.on_v1_remove_request(req_id)
        return orig_remove_request(self, req_id, *args, **kwargs)

    def _wrapped_execute_model(
        self: Any, scheduler_output: Any, *args: Any, dummy_run: bool = False, **kwargs: Any
    ) -> Any:
        if dummy_run or not controller.registry.has_any():
            dummy_n = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            with controller.step_context(None, padded_num_tokens=max(dummy_n, 1)):
                return orig_execute_model(
                    self, scheduler_output, *args, dummy_run=dummy_run, **kwargs
                )
        # Wrap self.prepare_inputs temporarily to capture the exact InputBatch right before forward
        # (including CUDA-Graph padded token count `input_batch.num_tokens_after_padding`).
        orig_prepare_inputs = self.prepare_inputs
        captured_plan: list[BatchControlPlan | None] = [None]

        def _capturing_prepare_inputs(*p_args: Any, **p_kwargs: Any) -> Any:
            ib = orig_prepare_inputs(*p_args, **p_kwargs)
            plan = controller.prepare_v1_batch(ib)
            captured_plan[0] = plan
            padded_n = int(
                getattr(ib, "num_tokens_after_padding", 0)
                or getattr(ib, "num_tokens", 0)
                or (plan.num_tokens if plan is not None else 0)
            )
            controller.prepare_step(plan, padded_num_tokens=padded_n)
            _ACTIVE_PLAN.set(plan)
            return ib

        self.prepare_inputs = _capturing_prepare_inputs
        token = _ACTIVE_PLAN.set(None)
        try:
            return orig_execute_model(
                self, scheduler_output, *args, dummy_run=dummy_run, **kwargs
            )
        finally:
            self.prepare_inputs = orig_prepare_inputs
            _ACTIVE_PLAN.reset(token)
            controller.finish_step(captured_plan[0])

    def _wrapped_sample_tokens(self: Any, grammar_output: Any, *args: Any, **kwargs: Any) -> Any:
        ems = getattr(self, "execute_model_state", None)
        ib = getattr(ems, "input_batch", None) if ems is not None else None
        out = orig_sample_tokens(self, grammar_output, *args, **kwargs)
        if ib is not None and out is not None and controller.last_plan is not None:
            sampler_out = getattr(out, "sampler_output", None)
            num_sampled = getattr(out, "num_sampled_tokens", None)
            if sampler_out is not None and getattr(sampler_out, "sampled_token_ids", None) is not None:
                controller.on_v1_sample_commit(ib, sampler_out.sampled_token_ids, num_sampled)
            elif getattr(out, "sampled_token_ids", None) is not None:
                controller.on_v1_sample_commit(ib, out.sampled_token_ids, None)
        return out

    if orig_sample is not None:

        def _wrapped_sample(
            self: Any,
            hidden_states: Any,
            input_batch: Any,
            grammar_output: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            proc = controller.think_exit_processor
            if proc is None or not proc.enabled:
                return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)
            # Intercept sampler call right after grammar bitmask application so
            # think_exit never overrides `-inf` grammar masks!
            sampler = getattr(self, "sampler", None)
            if sampler is None or not callable(sampler):
                return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

            def _think_exit_sampler(logits: torch.Tensor, ib: Any, *s_args: Any, **s_kwargs: Any) -> Any:
                controller.apply_v1_think_exit_logits(logits, ib)
                return sampler(logits, ib, *s_args, **s_kwargs)

            self.sampler = _think_exit_sampler
            try:
                return orig_sample(
                    self, hidden_states, input_batch, grammar_output, *args, **kwargs
                )
            finally:
                self.sampler = sampler

        GPUModelRunner.sample = _wrapped_sample

    def _vllm_cast_v3_sync(self: Any) -> bool:
        changed = controller.registry.sync_from_manifest(force=True)
        if changed:
            controller.sync_static_banks()
        return changed

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner.add_requests = _wrapped_add_requests
    GPUModelRunner._remove_request = _wrapped_remove_request
    GPUModelRunner.execute_model = _wrapped_execute_model
    GPUModelRunner.sample_tokens = _wrapped_sample_tokens
    GPUModelRunner.vllm_cast_v3_sync = _vllm_cast_v3_sync
    GPUModelRunner._vllm_cast_v3_patched = True
    logger.info(
        "vllm_cast_v3: patched stock vLLM V1 GPUModelRunner successfully (cuda_graph=%s)",
        controller.use_cuda_graph,
    )
    return True


def register_vllm_plugin() -> None:
    """Entry point registered under `vllm.general_plugins`.

    Activates automatically when `VLLM_CAST_V3_DIR`, `VLLM_CAST_V3_FILES`, or
    `VLLM_CAST_V3_ENABLED=1` is set in the environment.
    """
    enabled = (
        bool(os.environ.get("VLLM_CAST_V3_DIR"))
        or bool(os.environ.get("VLLM_CAST_V3_FILES"))
        or os.environ.get("VLLM_CAST_V3_ENABLED", "0") in ("1", "true", "True")
    )
    if not enabled:
        return
    ctrl = get_global_controller()
    if ctrl is None:
        ctrl = _build_controller_from_env()
        set_global_controller(ctrl)
    patch_vllm_v1_runner(ctrl)
