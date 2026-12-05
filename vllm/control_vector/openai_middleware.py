# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenAI API server middleware, management endpoints, native TTC, and vLLM endpoint plugin.

Provides full Radiance API compatibility on top of stock vLLM's OpenAI server:
- `extra_body={"control_vector": "auto" | ["auto", "auto-refusal"] | "off" | true | false}`
  and `X-Control-Vector` HTTP header automatically forwarded into `vllm_xargs["control_vector"]`.
- `reasoning_effort` (from JSON body / `reasoning.effort` / `chat_template_kwargs`) mirrored into
  `vllm_xargs["reasoning_effort"]` for per-effort Stage-2 Zero-KV (`think_exit_by_effort`).
- Opt-in native in-process KV-shared parallel TTC (`"ttc": {...}` + `X-TTC-*` headers,
  `VLLM_CAST_V3_TTC_*` env defaults, Elastic `N`, instant async sibling cancellation on strict
  math majority, 1-shot non-recursive judge, summed usage, telemetry headers, full SSE streaming).
- `GET  /v1/control-vectors`               — list loaded control vectors & metadata
- `GET  /admin/control-vectors`            — list loaded control vectors (Radiance admin path)
- `POST /admin/control-vectors`            — load from JSON `{"name", "path", ...}` OR raw
                                             `application/octet-stream` GGUF upload
- `POST /admin/control-vectors/{name}`     — live re-tune (`first`, `last`, `strength`,
                                             `mode`, `condition_layer`, `condition_threshold`,
                                             `condition_invert`)
- `DELETE /admin/control-vectors/{name}`   — unload slot
- `GET/POST /admin/control-vector`         — read/toggle runtime default (`{"enabled": bool}`)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .loader import (
    K_CVEC_MAX_STACK,
    K_CVEC_MAX_STRENGTH,
    K_CVEC_UPLOAD_MAX_BYTES,
    CvecMode,
    CvecTune,
)
from .state import ControlVectorRegistry
from .ttc import (
    TTC_CORS_ALLOW_HEADERS,
    TTC_CORS_EXPOSE_HEADERS,
    TtcConfig,
    TtcMode,
    TtcOrchestrator,
    TtcRequestOptions,
    TtcTracker,
    extract_user_prompt_from_chat_payload,
    ttc_apply_headers,
    ttc_parse_json,
    ttc_resolve,
)
from .controller import get_global_controller, register_vllm_plugin

logger = logging.getLogger(__name__)

CONTROL_VECTOR_HEADER = "x-control-vector"


def parse_control_vector_header(raw_value: str) -> bool | str | list[str]:
    """Parse Radiance-compatible `X-Control-Vector` HTTP header value.

    Exact semantics:
    - `"true"` / `"1"` (case-insensitive, trimmed) -> `True`
    - `"false"` / `"0"` (case-insensitive, trimmed) -> `False`
    - Single slot name (e.g. `"auto"`, `"off"`, `"auto-refusal"`) -> `"<name>"`
    - Comma-separated list of up to 3 trimmed names (e.g. `"auto,auto-refusal"`) -> `list[str]`
    - Empty value, empty comma-separated item, or >3 items -> raises `ValueError` (HTTP 400).
    """
    val = raw_value.strip()
    if not val:
        raise ValueError("X-Control-Vector header must not be empty")
    low = val.lower()
    if low in ("true", "1"):
        return True
    if low in ("false", "0"):
        return False
    if "," in val:
        parts = [p.strip() for p in val.split(",")]
        if any(not p for p in parts):
            raise ValueError(
                "X-Control-Vector header contains an empty item in comma-separated list"
            )
        if len(parts) > K_CVEC_MAX_STACK:
            raise ValueError(
                f"X-Control-Vector header accepts at most {K_CVEC_MAX_STACK} "
                f"comma-separated slot names, got {len(parts)}"
            )
        return parts
    return val


def extract_reasoning_effort_from_payload(payload: dict[str, Any]) -> str:
    """Extract normalized `reasoning_effort` from OpenAI chat/completion JSON payload."""
    re_top = payload.get("reasoning_effort")
    if isinstance(re_top, str) and re_top.strip():
        return re_top.strip().lower()
    reasoning_obj = payload.get("reasoning")
    if isinstance(reasoning_obj, dict):
        re_nested = reasoning_obj.get("effort")
        if isinstance(re_nested, str) and re_nested.strip():
            return re_nested.strip().lower()
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        re_ctk = ctk.get("reasoning_effort")
        if isinstance(re_ctk, str) and re_ctk.strip():
            return re_ctk.strip().lower()
    xargs = payload.get("vllm_xargs")
    if isinstance(xargs, dict):
        re_x = xargs.get("reasoning_effort")
        if isinstance(re_x, str) and re_x.strip():
            return re_x.strip().lower()
    return ""


def detect_cast_suppress_steer(payload: dict[str, Any], path: str = "") -> bool:
    """Detect whether Guard 1 should suppress CAST style routing/steering for this request.

    Parity with Radiance Omni `core/server/oai.cpp` (`57e93e0a`): returns True when the
    request carries tools/functions, tool/function conversation history, caller-supplied
    grammars / structured JSON schemas / `json_object`, or targets `/infill`.
    Embedded `auto_refusal` and Stage-2 `think_exit` remain active even when suppressed.
    """
    if path and path.rstrip("/").endswith("/infill"):
        return True
    if payload.get("tools") or payload.get("functions"):
        return True

    # Caller-supplied structured outputs / grammars / JSON schemas
    rf = payload.get("response_format")
    if isinstance(rf, dict):
        rf_type = str(rf.get("type", "")).strip().lower()
        if (
            rf_type in ("json_object", "json_schema")
            or bool(rf.get("json_schema"))
            or bool(rf.get("schema"))
        ):
            return True
    for key in (
        "grammar",
        "json_schema",
        "guided_json",
        "guided_regex",
        "guided_choice",
        "guided_grammar",
        "structured_outputs",
    ):
        if payload.get(key):
            return True

    # Tool/function conversation history across Chat / Anthropic / Responses messages
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            if role in ("tool", "function"):
                return True
            tc = m.get("tool_calls")
            if isinstance(tc, list) and len(tc) > 0:
                return True
            fc = m.get("function_call")
            if isinstance(fc, dict) and len(fc) > 0:
                return True
    return False


def _extract_cast_continued_text(payload: dict[str, Any]) -> str:
    """Extract assistant-prefill continuation text when `continue_final_message` is enabled."""
    if not payload.get("continue_final_message"):
        return ""
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ""
    last = msgs[-1]
    if not isinstance(last, dict):
        return ""
    if str(last.get("role", "")).strip().lower() != "assistant":
        return ""
    content = last.get("content")
    return content if isinstance(content, str) and content else ""


def _parse_tune_dict(data: dict[str, Any]) -> CvecTune:
    mode_val = data.get("mode")
    mode = CvecMode(mode_val) if mode_val is not None else None

    first = int(data["first"]) if data.get("first") is not None else None
    last = int(data["last"]) if data.get("last") is not None else None

    strength = float(data["strength"]) if data.get("strength") is not None else None
    if strength is not None:
        if mode == CvecMode.PROJECT and not (0.0 < strength <= K_CVEC_MAX_STRENGTH):
            raise HTTPException(
                status_code=400,
                detail=f"strength must be in (0, {K_CVEC_MAX_STRENGTH}] for mode 'project'",
            )
        if abs(strength) > K_CVEC_MAX_STRENGTH or strength == 0.0:
            raise HTTPException(
                status_code=400,
                detail=f"strength must be nonzero and within [-{K_CVEC_MAX_STRENGTH}, {K_CVEC_MAX_STRENGTH}]",
            )

    cond_layer = int(data["condition_layer"]) if data.get("condition_layer") is not None else None
    cond_thr = (
        float(data["condition_threshold"]) if data.get("condition_threshold") is not None else None
    )
    if cond_thr is not None and not (-1.0 <= cond_thr <= 1.0):
        raise HTTPException(status_code=400, detail="condition_threshold must be in [-1.0, 1.0]")
    cond_inv = (
        bool(data["condition_invert"]) if data.get("condition_invert") is not None else None
    )
    return CvecTune(
        first=first,
        last=last,
        strength=strength,
        mode=mode,
        condition_layer=cond_layer,
        condition_threshold=cond_thr,
        condition_invert=cond_inv,
    )


def _parse_tune_query(qp: Any) -> CvecTune:
    data: dict[str, Any] = {}
    for k in ("first", "last", "condition_layer"):
        if k in qp:
            data[k] = int(qp[k])
    for k in ("strength", "condition_threshold"):
        if k in qp:
            data[k] = float(qp[k])
    if "mode" in qp:
        data["mode"] = str(qp["mode"])
    if "condition_invert" in qp:
        v = str(qp["condition_invert"]).lower()
        if v in ("1", "true"):
            data["condition_invert"] = True
        elif v in ("0", "false"):
            data["condition_invert"] = False
        else:
            raise HTTPException(status_code=400, detail="condition_invert must be true or false")
    return _parse_tune_dict(data)


async def _notify_engine_sync(request: Request) -> None:
    """Best-effort collective_rpc sync notification when EngineClient is available."""
    engine_client = getattr(request.app.state, "control_vector_engine_client", None)
    if engine_client is None:
        return
    rpc = getattr(engine_client, "collective_rpc", None)
    if rpc is None:
        return
    try:
        res = rpc("vllm_cast_v3_sync")
        if hasattr(res, "__await__"):
            await res
    except Exception as exc:
        # Cross-process manifest sync already guarantees consistency on next request
        logger.debug("vllm_cast_v3: optional collective_rpc sync skipped: %s", exc)


def create_control_vector_router(registry: ControlVectorRegistry) -> APIRouter:
    """Build a FastAPI router exposing Radiance-compatible control-vector endpoints."""
    router = APIRouter(tags=["control-vectors"])

    @router.get("/v1/control-vectors")
    async def list_control_vectors_v1() -> JSONResponse:
        registry.sync_from_manifest()
        return JSONResponse(registry.summary_dict())

    @router.get("/admin/control-vectors")
    async def list_control_vectors_admin() -> JSONResponse:
        registry.sync_from_manifest()
        return JSONResponse(registry.summary_dict())

    @router.get("/admin/control-vector")
    async def get_default_control_vector() -> JSONResponse:
        registry.sync_from_manifest()
        if not registry.has_any():
            raise HTTPException(status_code=404, detail="no control vector loaded")
        return JSONResponse(registry.summary_dict())

    @router.post("/admin/control-vector")
    async def set_default_control_vector(request: Request) -> JSONResponse:
        if not registry.has_any():
            raise HTTPException(status_code=404, detail="no control vector loaded")
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            raise HTTPException(status_code=400, detail='expected {"enabled": true|false}')
        try:
            registry.set_default_enabled(body["enabled"])
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await _notify_engine_sync(request)
        return JSONResponse(registry.summary_dict())

    @router.post("/admin/control-vectors")
    async def upload_control_vector(request: Request) -> JSONResponse:
        raw_body = await request.body()
        if len(raw_body) > K_CVEC_UPLOAD_MAX_BYTES:
            raise HTTPException(status_code=413, detail="control vector exceeds 32 MiB limit")

        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype == "application/octet-stream":
            name = request.query_params.get("name", "").strip()
            if not name:
                raise HTTPException(status_code=400, detail="raw upload requires ?name=")
            tune = _parse_tune_query(request.query_params)
            if tune.first is None or tune.last is None:
                raise HTTPException(
                    status_code=400,
                    detail="raw upload requires ?first= and ?last= layer range",
                )
            try:
                registry.load_bytes(name, raw_body, tune=tune, label=f"upload:{name}")
            except (ValueError, KeyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            await _notify_engine_sync(request)
            return JSONResponse(registry.summary_dict())

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="expected JSON object")
        name = str(body.get("name", "")).strip()
        path = str(body.get("path", "")).strip()
        if not name or not path:
            raise HTTPException(status_code=400, detail="JSON upload requires 'name' and 'path'")
        tune = _parse_tune_dict(body)
        try:
            registry.load_file(name, path, tune=tune)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await _notify_engine_sync(request)
        return JSONResponse(registry.summary_dict())

    @router.post("/admin/control-vectors/{name}")
    async def retune_control_vector_slot(name: str, request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="expected JSON object")
        tune = _parse_tune_dict(body)
        try:
            registry.retune(name, tune)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await _notify_engine_sync(request)
        return JSONResponse(registry.summary_dict())

    @router.delete("/admin/control-vectors/{name}")
    async def delete_control_vector_slot(name: str, request: Request) -> JSONResponse:
        try:
            registry.remove(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        await _notify_engine_sync(request)
        return JSONResponse(registry.summary_dict())

    return router


class ControlVectorOpenAIMiddleware:
    """ASGI middleware providing:
    1. `control_vector` resolution from JSON body or `X-Control-Vector` HTTP header
       (JSON non-null > header) forwarded cleanly into `vllm_xargs["control_vector"]`.
    2. `reasoning_effort` propagation into `vllm_xargs["reasoning_effort"]` for
       per-effort Stage-2 Zero-KV (`think_exit_by_effort`).
    3. Opt-in native in-process KV-shared parallel TTC (`"ttc": {...}` + `X-TTC-*` headers,
       JSON > headers > server defaults, Elastic `N`, instant async sibling cancellation,
       1-shot internal judge, summed usage, telemetry headers, full SSE streaming).
    """

    _TARGET_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})

    def __init__(
        self,
        app: Any,
        registry: ControlVectorRegistry | None = None,
        validate_slots: bool = True,
        ttc_config: TtcConfig | None = None,
        ttc_tracker: TtcTracker | None = None,
    ) -> None:
        self.app = app
        self.registry = registry
        self.validate_slots = validate_slots
        self.ttc_config = ttc_config if ttc_config is not None else TtcConfig.from_env()
        self.ttc_tracker = ttc_tracker if ttc_tracker is not None else TtcTracker()
        self.ttc_orchestrator = TtcOrchestrator(app, self.ttc_config, self.ttc_tracker)

    @staticmethod
    def _get_header(scope: dict[str, Any], name_lower: bytes) -> str | None:
        for k, v in scope.get("headers", []):
            if k.lower() == name_lower:
                return v.decode("latin-1")
        return None

    @staticmethod
    def _headers_dict(scope: dict[str, Any]) -> dict[str, str]:
        return {k.decode("latin-1"): v.decode("latin-1") for k, v in scope.get("headers", [])}

    async def _send_error(
        self, scope: dict[str, Any], receive: Any, send: Any, msg: str, param: str
    ) -> None:
        resp = JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "param": param,
                    "code": 400,
                }
            },
        )
        await resp(scope, receive, send)

    async def _handle_cors_preflight(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        """Ensure CORS preflight responses allow `X-Control-Vector` and `X-TTC-*` headers."""
        allow_extra = ", ".join(TTC_CORS_ALLOW_HEADERS)

        async def _cors_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                hdrs = list(message.get("headers", []))
                found = False
                new_hdrs: list[tuple[bytes, bytes]] = []
                for k, v in hdrs:
                    if k.lower() == b"access-control-allow-headers":
                        found = True
                        cur = v.decode("latin-1")
                        merged = cur if cur.strip() == "*" else f"{cur}, {allow_extra}"
                        new_hdrs.append((k, merged.encode("latin-1")))
                    else:
                        new_hdrs.append((k, v))
                if not found:
                    new_hdrs.append((b"access-control-allow-headers", allow_extra.encode("ascii")))
                message = dict(message)
                message["headers"] = new_hdrs
            await send(message)

        await self.app(scope, receive, _cors_send)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") not in self._TARGET_PATHS:
            await self.app(scope, receive, send)
            return

        if scope.get("method") == "OPTIONS":
            await self._handle_cors_preflight(scope, receive, send)
            return

        if scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        # Buffer request body
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw = b"".join(chunks)

        rewritten = raw
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = None

        ttc_opts = TtcRequestOptions()
        reasoning_effort = ""
        payload_mutated = False

        if isinstance(payload, dict):
            # --- 1. Parse TTC options (JSON > X-TTC-* headers) ---
            try:
                ttc_parse_json(payload, ttc_opts)
                ttc_apply_headers(self._headers_dict(scope), ttc_opts)
            except ValueError as exc:
                await self._send_error(scope, receive, send, str(exc), "ttc")
                return

            if "ttc" in payload:
                payload.pop("ttc", None)
                payload_mutated = True

            # --- 2. Resolve control_vector (JSON body non-null > X-Control-Vector header) ---
            has_body_cv = "control_vector" in payload and payload["control_vector"] is not None
            cv_val: Any = None
            should_forward_cv = False

            if has_body_cv:
                cv_val = payload.pop("control_vector")
                should_forward_cv = True
                payload_mutated = True
            else:
                if "control_vector" in payload:
                    payload.pop("control_vector")
                    payload_mutated = True
                hdr_raw = self._get_header(scope, b"x-control-vector")
                if hdr_raw is not None:
                    try:
                        cv_val = parse_control_vector_header(hdr_raw)
                    except ValueError as exc:
                        await self._send_error(scope, receive, send, str(exc), "X-Control-Vector")
                        return
                    should_forward_cv = True

            if should_forward_cv:
                if self.registry is not None and self.validate_slots:
                    try:
                        self.registry.resolve_request_spec(cv_val)
                    except (KeyError, ValueError) as exc:
                        await self._send_error(scope, receive, send, str(exc), "control_vector")
                        return
                xargs = payload.get("vllm_xargs")
                if not isinstance(xargs, dict):
                    xargs = {}
                if isinstance(cv_val, bool):
                    xargs["control_vector"] = "on" if cv_val else "off"
                else:
                    xargs["control_vector"] = cv_val
                payload["vllm_xargs"] = xargs
                payload_mutated = True

            # --- 3. Propagate reasoning_effort & Runtime Guards 1/2 metadata into vllm_xargs ---
            reasoning_effort = extract_reasoning_effort_from_payload(payload)
            if reasoning_effort:
                xargs = payload.get("vllm_xargs")
                if not isinstance(xargs, dict):
                    xargs = {}
                if xargs.get("reasoning_effort") != reasoning_effort:
                    xargs["reasoning_effort"] = reasoning_effort
                    payload["vllm_xargs"] = xargs
                    payload_mutated = True

            if detect_cast_suppress_steer(payload, path=str(scope.get("path", ""))):
                xargs = payload.get("vllm_xargs")
                if not isinstance(xargs, dict):
                    xargs = {}
                if not xargs.get("cast_suppress_steer"):
                    xargs["cast_suppress_steer"] = True
                    payload["vllm_xargs"] = xargs
                    payload_mutated = True

            continued_text = _extract_cast_continued_text(payload)
            if continued_text:
                xargs = payload.get("vllm_xargs")
                if not isinstance(xargs, dict):
                    xargs = {}
                if xargs.get("cast_continued_text") != continued_text:
                    xargs["cast_continued_text"] = continued_text
                    payload["vllm_xargs"] = xargs
                    payload_mutated = True

            # --- 4. Resolve native KV-shared parallel TTC ---
            is_chat = scope.get("path") == "/v1/chat/completions"
            tools_present = bool(payload.get("tools")) or bool(payload.get("functions"))
            req_n = payload.get("n")
            multi_n = (
                (isinstance(req_n, int) and not isinstance(req_n, bool) and req_n > 1)
                or isinstance(payload.get("prompt"), list)
            )
            user_prompt = extract_user_prompt_from_chat_payload(payload) if is_chat else ""
            kv_used, kv_cached, kv_total = self.ttc_tracker.kv_snapshot()
            resolved = ttc_resolve(
                self.ttc_config,
                ttc_opts,
                reasoning_effort=reasoning_effort,
                tools_present=tools_present,
                multi_prompt_or_n=multi_n,
                is_chat_oai=is_chat,
                user_prompt=user_prompt,
                active_seqs=self.ttc_tracker.active_seqs,
                kv_tokens_used=kv_used,
                kv_tokens_cached=kv_cached,
                kv_tokens_total=kv_total,
            )

            if resolved.active:
                if bool(payload.get("stream", False)):
                    await self.ttc_orchestrator.handle_streaming_asgi(
                        scope, receive, send, payload, resolved, user_prompt
                    )
                    return
                try:
                    final_body, telemetry = await self.ttc_orchestrator.run_branches_and_select(
                        scope, payload, resolved, user_prompt
                    )
                except Exception as exc:
                    err_resp = JSONResponse(
                        status_code=500,
                        content={
                            "error": {
                                "message": str(exc),
                                "type": "server_error",
                                "code": 500,
                            }
                        },
                    )
                    await err_resp(scope, receive, send)
                    return

                resp_headers = dict(telemetry)
                resp_headers["Access-Control-Expose-Headers"] = ", ".join(TTC_CORS_EXPOSE_HEADERS)
                resp = JSONResponse(status_code=200, content=final_body, headers=resp_headers)
                await resp(scope, receive, send)
                return

            if payload_mutated:
                rewritten = json.dumps(payload).encode("utf-8")

            # Emit bypass telemetry headers ONLY when TTC was requested or server-enabled
            # (stock default `off` with no TTC options stays 100% bit-exact unchanged!).
            emit_bypass_headers = (
                (not ttc_opts.internal)
                and (ttc_opts.any_explicit() or self.ttc_config.mode != TtcMode.OFF)
                and bool(resolved.bypass_reason)
                and resolved.bypass_reason != "off"
            )
        else:
            emit_bypass_headers = False
            resolved = None

        # Update content-length header if rewritten
        if rewritten is not raw:
            new_headers = [
                (k, v) for (k, v) in scope.get("headers", []) if k.lower() != b"content-length"
            ]
            new_headers.append((b"content-length", str(len(rewritten)).encode("ascii")))
            scope = dict(scope)
            scope["headers"] = new_headers

        sent_body = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": rewritten, "more_body": False}
            return await receive()

        async def _send_with_bypass(message: dict[str, Any]) -> None:
            if (
                emit_bypass_headers
                and resolved is not None
                and message.get("type") == "http.response.start"
            ):
                hdrs = list(message.get("headers", []))
                hdrs.append((b"x-ttc-effective-n", b"1"))
                hdrs.append((b"x-ttc-strategy", f"bypass:{resolved.bypass_reason}".encode("ascii")))
                hdrs.append(
                    (
                        b"access-control-expose-headers",
                        ", ".join(TTC_CORS_EXPOSE_HEADERS).encode("ascii"),
                    )
                )
                message = dict(message)
                message["headers"] = hdrs
            await send(message)

        track_single = not ttc_opts.internal
        if track_single:
            self.ttc_tracker.acquire(1)
        try:
            await self.app(scope, _replay_receive, _send_with_bypass if emit_bypass_headers else send)
        finally:
            if track_single:
                self.ttc_tracker.release(1)


def attach_control_vector_api(
    app: FastAPI,
    registry: ControlVectorRegistry,
    *,
    validate_slots: bool = True,
    ttc_config: TtcConfig | None = None,
    ttc_tracker: TtcTracker | None = None,
) -> None:
    """Attach both the Radiance management router AND the OpenAI `control_vector` + TTC middleware."""
    app.include_router(create_control_vector_router(registry))
    app.add_middleware(
        ControlVectorOpenAIMiddleware,
        registry=registry,
        validate_slots=validate_slots,
        ttc_config=ttc_config,
        ttc_tracker=ttc_tracker,
    )


class CastV3EndpointPlugin:
    """vLLM `vllm.endpoint_plugins` plugin exposing `/v1/control-vectors`, `/admin/control-vectors`,
    `X-Control-Vector` / `reasoning_effort`, and opt-in native KV-shared parallel TTC."""

    name = "cast_v3_control_vectors_api"
    required_tasks = ("generate",)

    def __init__(
        self,
        registry: ControlVectorRegistry | None = None,
        ttc_config: TtcConfig | None = None,
    ) -> None:
        self._registry = registry
        self._ttc_config = ttc_config

    def _get_registry(self) -> ControlVectorRegistry:
        if self._registry is not None:
            return self._registry
        ctrl = get_global_controller()
        if ctrl is None:
            register_vllm_plugin()
            ctrl = get_global_controller()
        if ctrl is not None:
            self._registry = ctrl.registry
        else:
            self._registry = ControlVectorRegistry()
        return self._registry

    def attach_router(self, app: FastAPI) -> None:
        attach_control_vector_api(
            app,
            self._get_registry(),
            ttc_config=self._ttc_config,
        )

    async def init_state(self, engine_client: Any, state: Any, args: Any) -> None:
        state.control_vector_registry = self._get_registry()
        state.control_vector_engine_client = engine_client


def create_endpoint_plugin() -> CastV3EndpointPlugin:
    return CastV3EndpointPlugin()
