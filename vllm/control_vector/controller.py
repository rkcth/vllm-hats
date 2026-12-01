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

from .loader import ControlVector, CvecTune
from .logits_processor import ThinkExitConfig, ThinkExitLogitsProcessor
from .runtime import CastV3RuntimeEngine
from .state import BatchControlPlan, ControlVectorRegistry, ReasoningConfig

logger = logging.getLogger(__name__)

# Active per-step BatchControlPlan (contextvar so async / threaded calls stay isolated)
_ACTIVE_PLAN: contextvars.ContextVar[BatchControlPlan | None] = contextvars.ContextVar(
    "vllm_cast_v3_active_plan", default=None
)

# Global singleton controller for stock-vLLM plugin mode (shared between worker & endpoint plugin)
_GLOBAL_CONTROLLER: "VLLMCastV3Controller | None" = None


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

    Handles BOTH vLLM fused-add-RMSNorm `(hidden_states, residual)` layer outputs
    (preserving bit-exact `0.0f` no-op on unmodified rows in mixed batches!) AND
    standard tensor / HuggingFace tuple layer outputs.
    """

    def __init__(
        self,
        model: nn.Module,
        engine: CastV3RuntimeEngine,
        *,
        layers: nn.ModuleList | None = None,
        start_layer: int | None = None,
    ) -> None:
        self.model = model
        self.engine = engine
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
            handle = layer_mod.register_forward_hook(self._make_hook(global_layer_idx))
            self._handles.append(handle)
        logger.info(
            "vllm_cast_v3: attached forward hooks to %d decoder layers (start_layer=%d)",
            len(self._handles),
            self.start_layer,
        )
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_hook(self, layer_idx: int):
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
                # Preserve bit-exact original (hidden_states, residual) on unmodified rows,
                # and place (0, h_steered) on modified rows so the next layer's
                # `input_layernorm(hidden_states, residual)` computes `0 + h_steered == h_steered`
                # with zero floating-point cancellation error!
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
    """High-level controller binding `ControlVectorRegistry`, `CastV3RuntimeEngine`,
    layer hooks, and vLLM V1 runner step/commit lifecycle."""

    def __init__(
        self,
        registry: ControlVectorRegistry,
        *,
        use_fp64_accum: bool = False,
        think_exit_config: ThinkExitConfig | None = None,
    ) -> None:
        self.registry = registry
        self.engine = CastV3RuntimeEngine(registry, use_fp64_accum=use_fp64_accum)
        self.hooks: ModelControlVectorHooks | None = None
        self.last_plan: BatchControlPlan | None = None
        self.think_exit_processor: ThinkExitLogitsProcessor | None = (
            ThinkExitLogitsProcessor(think_exit_config, registry)
            if think_exit_config is not None
            else None
        )

    def attach_model(self, model: nn.Module) -> ModelControlVectorHooks:
        layers, start_layer = find_decoder_layers(model)
        n_embd, n_layers = infer_model_dims(model, layers)
        if self.registry.n_embd is None and n_embd is not None:
            self.registry.n_embd = n_embd
        if self.registry.n_layers is None:
            self.registry.n_layers = n_layers
        # Move registry tensors onto the model's device if possible
        try:
            first_param = next(model.parameters())
            self.registry.to(first_param.device)
        except StopIteration:
            pass
        self.hooks = ModelControlVectorHooks(
            model, self.engine, layers=layers, start_layer=start_layer
        ).attach()
        return self.hooks

    def detach_model(self) -> None:
        if self.hooks is not None:
            self.hooks.detach()
            self.hooks = None

    @contextlib.contextmanager
    def step_context(self, plan: BatchControlPlan | None) -> Iterator[BatchControlPlan | None]:
        """Activate `plan` for the duration of a single model forward pass."""
        self.last_plan = plan
        token = _ACTIVE_PLAN.set(plan)
        try:
            yield plan
        finally:
            _ACTIVE_PLAN.reset(token)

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
        self.registry.sync_from_manifest()
        for req_data in new_reqs:
            req_id = str(getattr(req_data, "req_id"))
            sp = getattr(req_data, "sampling_params", None)
            selector = extract_control_vector_selector(sp)
            prompt_ids = list(getattr(req_data, "prompt_token_ids", None) or [])
            try:
                if selector is not None or self.registry.default_enabled:
                    self.registry.add_request(req_id, selector, prompt_ids)
                else:
                    # Register with off spec so mixed batches know req_id is unsteered
                    self.registry.add_request(req_id, "off", prompt_ids)
            except (KeyError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "vllm_cast_v3: req %s requested unavailable/invalid control_vector=%r "
                    "(%s); falling back safely to 'off' without crashing EngineCore",
                    req_id,
                    selector,
                    exc,
                )
                self.registry.add_request(req_id, "off", prompt_ids)

    def on_v1_remove_request(self, req_id: str) -> None:
        self.registry.remove_request(str(req_id))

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
                tok_list = [int(t) for t in item if int(t) >= 0] if isinstance(item, (list, tuple)) else [int(item)]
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


def attach_to_model(
    model: nn.Module,
    registry: ControlVectorRegistry,
    *,
    use_fp64_accum: bool = False,
    think_exit_config: ThinkExitConfig | None = None,
) -> VLLMCastV3Controller:
    """Convenience helper to attach CAST v3+ hooks directly to any PyTorch/HF/vLLM model."""
    ctrl = VLLMCastV3Controller(
        registry, use_fp64_accum=use_fp64_accum, think_exit_config=think_exit_config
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
    reasoning = ReasoningConfig(
        open_token_id=int(open_tok) if open_tok else None,
        close_token_id=int(close_tok) if close_tok else None,
        starts_open=os.environ.get("VLLM_CAST_V3_STARTS_OPEN", "0") in ("1", "true", "True"),
    )
    registry = ControlVectorRegistry(
        n_hc=n_hc, default_reasoning=reasoning, sync_file=sync_path
    )

    cvec_dir = os.environ.get("VLLM_CAST_V3_DIR", "").strip()
    if cvec_dir and Path(cvec_dir).is_dir():
        loaded = registry.load_directory(cvec_dir, _write_manifest=False)
        logger.info("vllm_cast_v3: loaded %d control vector(s) from %s: %s", len(loaded), cvec_dir, loaded)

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

    def _wrapped_load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_load_model(self, *args, **kwargs)
        if getattr(self, "model", None) is not None:
            controller.attach_model(self.model)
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
            with controller.step_context(None):
                return orig_execute_model(
                    self, scheduler_output, *args, dummy_run=dummy_run, **kwargs
                )
        # Wrap self.prepare_inputs temporarily to capture the exact InputBatch right before forward
        orig_prepare_inputs = self.prepare_inputs
        captured_plan: list[BatchControlPlan | None] = [None]

        def _capturing_prepare_inputs(*p_args: Any, **p_kwargs: Any) -> Any:
            ib = orig_prepare_inputs(*p_args, **p_kwargs)
            captured_plan[0] = controller.prepare_v1_batch(ib)
            _ACTIVE_PLAN.set(captured_plan[0])
            controller.last_plan = captured_plan[0]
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

    def _vllm_cast_v3_sync(self: Any) -> bool:
        return controller.registry.sync_from_manifest(force=True)

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner.add_requests = _wrapped_add_requests
    GPUModelRunner._remove_request = _wrapped_remove_request
    GPUModelRunner.execute_model = _wrapped_execute_model
    GPUModelRunner.sample_tokens = _wrapped_sample_tokens
    GPUModelRunner.vllm_cast_v3_sync = _vllm_cast_v3_sync
    GPUModelRunner._vllm_cast_v3_patched = True
    logger.info("vllm_cast_v3: patched stock vLLM V1 GPUModelRunner successfully")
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
