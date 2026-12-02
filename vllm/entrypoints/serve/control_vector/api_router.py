# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""API router for Radiance-compatible control-vector listing and live management."""

from __future__ import annotations

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from vllm.control_vector.loader import (
    K_CVEC_MAX_STACK,
    K_CVEC_MAX_STRENGTH,
    K_CVEC_UPLOAD_MAX_BYTES,
    CvecMode,
    CvecTune,
)
from vllm.control_vector.state import ControlVectorRegistry

router = APIRouter(tags=["control-vectors"])

CONTROL_VECTOR_HEADER = "x-control-vector"


def parse_control_vector_header(raw_value: str) -> bool | str | list[str]:
    """Parse Radiance-compatible `X-Control-Vector` HTTP header value.

    - `"true"` / `"1"` (case-insensitive, trimmed) -> `True`
    - `"false"` / `"0"` (case-insensitive, trimmed) -> `False`
    - Single slot name -> `"<name>"`
    - Comma-separated list of up to 3 trimmed names -> `list[str]`
    - Empty value, empty comma-separated item, or >3 items -> raises `ValueError`.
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


def apply_control_vector_header(request: object, raw_request: Request) -> JSONResponse | None:
    """Populate `request.control_vector` from `X-Control-Vector` header when body omitted/null,
    and validate slot names against the registry if attached to `app.state`.

    Returns a 400 `JSONResponse` on malformed header or unknown slot, or `None` on success.
    """
    if getattr(request, "control_vector", None) is None:
        hdr = raw_request.headers.get(CONTROL_VECTOR_HEADER)
        if hdr is not None:
            try:
                parsed = parse_control_vector_header(hdr)
            except ValueError as exc:
                return JSONResponse(
                    content={
                        "error": {
                            "message": str(exc),
                            "type": "invalid_request_error",
                            "param": "X-Control-Vector",
                            "code": 400,
                        }
                    },
                    status_code=400,
                )
            request.control_vector = parsed  # type: ignore[attr-defined]

    cv_sel = getattr(request, "control_vector", None)
    reg = _get_registry(raw_request)
    if cv_sel is not None and reg is not None:
        try:
            reg.resolve_request_spec(cv_sel)
        except (KeyError, ValueError) as exc:
            return JSONResponse(
                content={
                    "error": {
                        "message": str(exc),
                        "type": "invalid_request_error",
                        "param": "control_vector",
                        "code": 400,
                    }
                },
                status_code=400,
            )
    return None


def _get_registry(request: Request) -> ControlVectorRegistry | None:
    return getattr(request.app.state, "control_vector_registry", None)


def _parse_tune(data: dict) -> CvecTune:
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
            raise HTTPException(status_code=400, detail="invalid strength")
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


def attach_router(app: FastAPI) -> None:
    """Attach `/v1/control-vectors` and `/admin/control-vectors` routes to the API server."""

    @router.get("/v1/control-vectors")
    async def list_control_vectors_v1(request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None:
            return JSONResponse({"default_enabled": False, "control_vectors": []})
        return JSONResponse(reg.summary_dict())

    @router.get("/admin/control-vectors")
    async def list_control_vectors_admin(request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None:
            raise HTTPException(status_code=404, detail="control vectors not enabled")
        return JSONResponse(reg.summary_dict())

    @router.post("/admin/control-vectors")
    async def upload_control_vector(request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None:
            raise HTTPException(status_code=404, detail="control vectors not enabled")
        raw = await request.body()
        if len(raw) > K_CVEC_UPLOAD_MAX_BYTES:
            raise HTTPException(status_code=413, detail="control vector exceeds 32 MiB limit")
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype == "application/octet-stream":
            name = request.query_params.get("name", "").strip()
            if not name:
                raise HTTPException(status_code=400, detail="raw upload requires ?name=")
            tune = _parse_tune(dict(request.query_params))
            if tune.first is None or tune.last is None:
                raise HTTPException(status_code=400, detail="raw upload requires ?first=&last=")
            try:
                reg.load_bytes(name, raw, tune=tune, label=f"upload:{name}")
            except (ValueError, KeyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return JSONResponse(reg.summary_dict())

        body = await request.json()
        name = str(body.get("name", "")).strip()
        path = str(body.get("path", "")).strip()
        if not name or not path:
            raise HTTPException(status_code=400, detail="requires 'name' and 'path'")
        tune = _parse_tune(body)
        try:
            reg.load_file(name, path, tune=tune)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(reg.summary_dict())

    @router.post("/admin/control-vectors/{name}")
    async def retune_control_vector(name: str, request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None:
            raise HTTPException(status_code=404, detail="control vectors not enabled")
        body = await request.json()
        tune = _parse_tune(body)
        try:
            reg.retune(name, tune)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(reg.summary_dict())

    @router.delete("/admin/control-vectors/{name}")
    async def delete_control_vector(name: str, request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None:
            raise HTTPException(status_code=404, detail="control vectors not enabled")
        try:
            reg.remove(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(reg.summary_dict())

    @router.get("/admin/control-vector")
    async def get_default_control_vector(request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None or not reg.has_any():
            raise HTTPException(status_code=404, detail="no control vector loaded")
        return JSONResponse(reg.summary_dict())

    @router.post("/admin/control-vector")
    async def set_default_control_vector(request: Request) -> JSONResponse:
        reg = _get_registry(request)
        if reg is None or not reg.has_any():
            raise HTTPException(status_code=404, detail="no control vector loaded")
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            raise HTTPException(status_code=400, detail='expected {"enabled": true|false}')
        try:
            reg.set_default_enabled(body["enabled"])
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(reg.summary_dict())

    app.include_router(router)
    from vllm.control_vector.openai_middleware import ControlVectorOpenAIMiddleware
    from vllm.control_vector.ttc import TtcConfig, ttc_parse_effort_n, ttc_parse_mode

    cv_cfg = getattr(app.state, "control_vector_config", None)
    if cv_cfg is not None:
        ttc_cfg = TtcConfig(
            mode=ttc_parse_mode(str(getattr(cv_cfg, "ttc_default_mode", "off")))
            or TtcConfig.from_env().mode,
            max_n=max(1, min(16, int(getattr(cv_cfg, "ttc_max_n", 1)))),
            elastic=bool(getattr(cv_cfg, "ttc_elastic", True)),
            early_cancel=bool(getattr(cv_cfg, "ttc_early_cancel", True)),
            effort_n=(
                ttc_parse_effort_n(str(cv_cfg.ttc_effort_n))
                if getattr(cv_cfg, "ttc_effort_n", "")
                else {}
            ),
            max_ttc_seqs=max(0, int(getattr(cv_cfg, "max_ttc_seqs", 0))),
        )
    else:
        ttc_cfg = TtcConfig.from_env()
    app.add_middleware(
        ControlVectorOpenAIMiddleware,
        registry=getattr(app.state, "control_vector_registry", None),
        ttc_config=ttc_cfg,
    )
