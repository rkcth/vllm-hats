# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency single-file ``.hats`` v1.0 binary reader & writer for vllm_cast_v3.

Implements the exact ``.hats`` v1.0 binary format (64-byte header, UTF-8 JSON
manifest, 128-byte fixed-stride tensor table with C-contiguous row-major shapes,
64-byte aligned tensor payloads, and 64-byte whole-file SHA-256 footer).

Exposes the same tensor/KV interface as :class:`GgufFile` so ``loader.py`` loads
single-file ``.hats`` bundles and legacy ``.control-vector.gguf`` + ``.json`` pairs
through one unified, bit-exact validation and normalization path.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .gguf_reader import GGML_TYPE_F16, GGML_TYPE_F32, GgufTensorInfo

HATS_MAGIC = b"HATS\x00\x00\x00\x01"
HATS_FOOTER_MAGIC = b"HATSFTR\x01"
HATS_FORMAT_MAJOR = 1
HATS_FORMAT_MINOR = 0
HATS_TENSOR_ALIGN = 64

_HATS_HEADER_STRUCT = struct.Struct("<8sHHIIIQQQQQ")  # 64 B
_HATS_TENSOR_DESC_STRUCT = struct.Struct("<64sHHI4QQQQ")  # 128 B
_HATS_FOOTER_STRUCT = struct.Struct("<8sII32sQQ")  # 64 B

HATS_DTYPE_F32 = 0
HATS_DTYPE_F16 = 1
HATS_DTYPE_BF16 = 2
HATS_DTYPE_F64 = 3
HATS_DTYPE_I32 = 4
HATS_DTYPE_I64 = 5
HATS_DTYPE_U8 = 6

_HATS_ITEMSIZE = {
    HATS_DTYPE_F32: 4,
    HATS_DTYPE_F16: 2,
    HATS_DTYPE_BF16: 2,
    HATS_DTYPE_F64: 8,
    HATS_DTYPE_I32: 4,
    HATS_DTYPE_I64: 8,
    HATS_DTYPE_U8: 1,
}


def is_hats_bytes(data: bytes | bytearray | memoryview) -> bool:
    """Return True iff ``data`` begins with the 8-byte ``.hats`` v1.0 magic."""
    return len(data) >= 8 and bytes(data[:8]) == HATS_MAGIC


def is_hats_file(path: str | Path) -> bool:
    """Inspect the first 8 bytes of ``path`` to check for ``.hats`` v1.0 magic."""
    p = Path(path)
    if not p.is_file():
        return False
    with p.open("rb") as f:
        return f.read(8) == HATS_MAGIC


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class HatsFile:
    """Read-only single-file ``.hats`` v1.0 container compatible with :class:`GgufFile`."""

    def __init__(self, data: bytes | bytearray | memoryview, label: str = "<memory>"):
        self.label = label
        self._buf = memoryview(data)
        self.format_major: int = 0
        self.format_minor: int = 0
        self.artifact_version: int = 0
        self.flags: int = 0
        self.content_sha256: bytes = b""
        self.manifest: dict[str, Any] = {}
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.tensor_list: list[GgufTensorInfo] = []
        self._hats_dtypes: dict[str, int] = {}
        self._hats_byte_sizes: dict[str, int] = {}
        self.alignment: int = HATS_TENSOR_ALIGN
        self.data_offset: int = 0
        self._parse()

    @property
    def format_version(self) -> str:
        return f"{self.format_major}.{self.format_minor}"

    @classmethod
    def open(cls, path: str | Path) -> "HatsFile":
        p = Path(path)
        return cls(p.read_bytes(), label=str(p))

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, label: str = "<memory>") -> "HatsFile":
        return cls(data, label=label)

    def _parse(self) -> None:
        buf = self._buf
        nbytes = len(buf)
        if nbytes < 128:
            raise ValueError(f"{self.label}: HATS buffer too small ({nbytes} bytes)")
        if nbytes % HATS_TENSOR_ALIGN != 0:
            raise ValueError(f"{self.label}: HATS total size {nbytes} is not 64-byte aligned")

        (
            magic,
            fmt_major,
            fmt_minor,
            art_ver,
            flags,
            n_tensors,
            man_off,
            man_sz,
            tbl_off,
            data_off,
            total_sz,
        ) = _HATS_HEADER_STRUCT.unpack_from(buf, 0)

        if magic != HATS_MAGIC:
            raise ValueError(f"{self.label}: invalid HATS magic {magic!r}")
        if fmt_major != HATS_FORMAT_MAJOR:
            raise ValueError(f"{self.label}: unsupported HATS format_major {fmt_major}")
        if art_ver < 1:
            raise ValueError(f"{self.label}: invalid HATS artifact_version {art_ver}")
        if total_sz != nbytes:
            raise ValueError(f"{self.label}: HATS header total_size {total_sz} != {nbytes}")

        footer_off = total_sz - 64
        f_magic, f_ver, f_flags, f_sha, f_sz, _ = _HATS_FOOTER_STRUCT.unpack_from(buf, footer_off)
        if f_magic != HATS_FOOTER_MAGIC:
            raise ValueError(f"{self.label}: invalid HATS footer magic {f_magic!r}")
        if f_ver != art_ver or f_flags != flags or f_sz != total_sz:
            raise ValueError(f"{self.label}: HATS header/footer mismatch")

        actual_sha = hashlib.sha256(buf[:footer_off]).digest()
        if actual_sha != f_sha:
            raise ValueError(
                f"{self.label}: HATS SHA-256 integrity mismatch "
                f"(expected {f_sha.hex()}, got {actual_sha.hex()})"
            )

        tbl_sz = n_tensors * 128
        if man_off < 64 or man_sz == 0 or man_off + man_sz > tbl_off:
            raise ValueError(f"{self.label}: invalid HATS manifest bounds")
        if tbl_off % 8 != 0 or tbl_off + tbl_sz > data_off:
            raise ValueError(f"{self.label}: invalid HATS tensor table bounds")
        if data_off % HATS_TENSOR_ALIGN != 0 or data_off > footer_off:
            raise ValueError(f"{self.label}: invalid HATS data_offset {data_off}")

        try:
            manifest = json.loads(bytes(buf[man_off : man_off + man_sz]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{self.label}: invalid HATS JSON manifest: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"{self.label}: HATS manifest must be a JSON object")
        if int(manifest.get("artifact_version", -1)) != art_ver:
            raise ValueError(
                f"{self.label}: HATS manifest artifact_version ({manifest.get('artifact_version')!r}) "
                f"!= binary header ({art_ver})"
            )

        self.format_major = fmt_major
        self.format_minor = fmt_minor
        self.artifact_version = art_ver
        self.flags = flags
        self.content_sha256 = f_sha
        self.manifest = manifest
        self.data_offset = 0  # tensor descriptors store absolute offsets from byte 0

        # Synthesize GGUF-equivalent KV metadata so loader.py handles .hats identically
        kv: dict[str, Any] = {}
        src_kv = manifest.get("source_gguf_metadata")
        if isinstance(src_kv, dict):
            kv.update(src_kv)
        kv["general.architecture"] = "controlvector"
        model_hint = manifest.get("model_hint") or (manifest.get("hats_forge") or {}).get("arch_hint")
        if model_hint:
            kv["controlvector.model_hint"] = str(model_hint)
        if manifest.get("per_stream") or int(manifest.get("hc_streams", 1)) > 1:
            kv["controlvector.per_stream"] = 1
        self.kv = kv

        ranges: list[tuple[int, int, str]] = []
        for i in range(n_tensors):
            raw_name, dtype, ndim, _tflags, d0, d1, d2, d3, t_off, byte_sz, _ = (
                _HATS_TENSOR_DESC_STRUCT.unpack_from(buf, tbl_off + i * 128)
            )
            nul = raw_name.find(b"\x00")
            if nul <= 0:
                raise ValueError(f"{self.label}: HATS tensor[{i}] has invalid name")
            name = raw_name[:nul].decode("utf-8")
            if name in self.tensors:
                raise ValueError(f"{self.label}: duplicate HATS tensor '{name}'")
            if dtype not in _HATS_ITEMSIZE:
                raise ValueError(f"{self.label}: unsupported HATS dtype {dtype} for '{name}'")
            if ndim < 1 or ndim > 4:
                raise ValueError(f"{self.label}: invalid rank {ndim} for '{name}'")
            dims = (d0, d1, d2, d3)
            shape = tuple(int(x) for x in dims[:ndim])
            if any(x <= 0 for x in shape) or any(x != 0 for x in dims[ndim:]):
                raise ValueError(f"{self.label}: invalid shape {dims} for '{name}'")
            exp_bytes = int(np.prod(shape, dtype=np.int64)) * _HATS_ITEMSIZE[dtype]
            if byte_sz != exp_bytes:
                raise ValueError(f"{self.label}: tensor '{name}' byte_size {byte_sz} != {exp_bytes}")
            if t_off % HATS_TENSOR_ALIGN != 0 or t_off < data_off or t_off + byte_sz > footer_off:
                raise ValueError(f"{self.label}: tensor '{name}' out of bounds or unaligned ({t_off})")
            ranges.append((t_off, t_off + byte_sz, name))

            # Map HATS row-major shape -> GGML reversed ne[] for GgufTensorInfo parity
            ggml_equiv = GGML_TYPE_F16 if dtype == HATS_DTYPE_F16 else GGML_TYPE_F32
            info = GgufTensorInfo(
                name=name,
                ne=tuple(reversed(shape)),
                ggml_type=ggml_equiv,
                offset=t_off,
            )
            self.tensors[name] = info
            self.tensor_list.append(info)
            self._hats_dtypes[name] = dtype
            self._hats_byte_sizes[name] = byte_sz

        ranges.sort(key=lambda x: x[0])
        for idx in range(1, len(ranges)):
            if ranges[idx][0] < ranges[idx - 1][1]:
                raise ValueError(
                    f"{self.label}: overlapping HATS tensors '{ranges[idx - 1][2]}' and '{ranges[idx][2]}'"
                )

    def get_str(self, key: str) -> str | None:
        v = self.kv.get(key)
        return v if isinstance(v, str) else None

    def tensor(self, name: str) -> GgufTensorInfo | None:
        return self.tensors.get(name)

    def read_numpy_f32(self, info: GgufTensorInfo) -> np.ndarray:
        """Read tensor as contiguous little-endian float32 NumPy array in row-major C shape."""
        dtype = self._hats_dtypes[info.name]
        byte_sz = self._hats_byte_sizes[info.name]
        start = info.offset
        end = start + byte_sz
        raw = self._buf[start:end]
        if dtype == HATS_DTYPE_F32:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        elif dtype == HATS_DTYPE_F16:
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32, copy=True)
        elif dtype == HATS_DTYPE_BF16:
            u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
            arr = (u16 << 16).view(np.float32).copy()
        elif dtype == HATS_DTYPE_F64:
            arr = np.frombuffer(raw, dtype="<f8").astype(np.float32, copy=True)
        else:
            raise ValueError(
                f"{self.label}: tensor '{info.name}' has non-floating HATS dtype {dtype}"
            )
        return arr.reshape(info.c_shape)

    def read_torch_f32(
        self, info: GgufTensorInfo, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.from_numpy(self.read_numpy_f32(info)).to(device=device, dtype=torch.float32)


def write_hats_f32(
    path: str | Path,
    manifest: dict[str, Any],
    tensors: dict[str, np.ndarray],
    *,
    artifact_version: int = 1,
    artifact_semver: str | None = None,
    flags: int = 0,
) -> Path:
    """Write a spec-compliant ``.hats`` v1.0 single-file bundle (useful for tests/export)."""
    ver = int(artifact_version)
    if ver < 1:
        raise ValueError(f"artifact_version must be >= 1, got {artifact_version}")
    man = copy.deepcopy(manifest)
    man["format"] = "hats"
    man["format_version"] = f"{HATS_FORMAT_MAJOR}.{HATS_FORMAT_MINOR}"
    man["artifact_version"] = ver
    if artifact_semver is not None:
        man["artifact_semver"] = str(artifact_semver)

    man_bytes = json.dumps(man, indent=2).encode("utf-8")
    man_off = 64
    tbl_off = _align_up(man_off + len(man_bytes), 8)
    data_off = _align_up(tbl_off + len(tensors) * 128, HATS_TENSOR_ALIGN)

    cur = data_off
    descs = bytearray()
    blobs: list[tuple[int, bytes]] = []
    for name, arr_in in tensors.items():
        if arr_in.dtype == np.float16:
            dt = HATS_DTYPE_F16
            arr = np.ascontiguousarray(arr_in, dtype="<f2")
        else:
            dt = HATS_DTYPE_F32
            arr = np.ascontiguousarray(arr_in, dtype="<f4")
        raw = arr.tobytes(order="C")
        cur = _align_up(cur, HATS_TENSOR_ALIGN)
        shape4 = list(arr.shape) + [0] * (4 - arr.ndim)
        descs += _HATS_TENSOR_DESC_STRUCT.pack(
            name.encode("utf-8").ljust(64, b"\x00"),
            dt,
            arr.ndim,
            0,
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            cur,
            len(raw),
            0,
        )
        blobs.append((cur, raw))
        cur += len(raw)

    footer_off = _align_up(cur, HATS_TENSOR_ALIGN)
    total_sz = footer_off + 64
    out = bytearray(total_sz)
    out[0:64] = _HATS_HEADER_STRUCT.pack(
        HATS_MAGIC,
        HATS_FORMAT_MAJOR,
        HATS_FORMAT_MINOR,
        ver,
        int(flags),
        len(tensors),
        man_off,
        len(man_bytes),
        tbl_off,
        data_off,
        total_sz,
    )
    out[man_off : man_off + len(man_bytes)] = man_bytes
    out[tbl_off : tbl_off + len(descs)] = descs
    for off, raw in blobs:
        out[off : off + len(raw)] = raw
    sha = hashlib.sha256(memoryview(out)[:footer_off]).digest()
    out[footer_off:total_sz] = _HATS_FOOTER_STRUCT.pack(
        HATS_FOOTER_MAGIC, ver, int(flags), sha, total_sz, 0
    )

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(out))
    return p
