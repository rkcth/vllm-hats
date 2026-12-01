# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-dependency binary GGUF v2/v3 reader for Radiance control-vector files.

Supports both filesystem paths and in-memory byte buffers, reading F32 and F16
tensors with GGML dimension ordering (`ne[0]` is the fastest-varying / inner
dimension) converted into contiguous NumPy/PyTorch arrays.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"

# GGML tensor element types needed for control vectors.
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# GGUF metadata value types.
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}


@dataclass(frozen=True)
class GgufTensorInfo:
    """Descriptor for a single tensor in a GGUF file."""

    name: str
    ne: tuple[int, ...]  # GGML order: ne[0] is innermost (fastest-varying)
    ggml_type: int
    offset: int  # byte offset relative to tensor data section start

    @property
    def n_dims(self) -> int:
        return len(self.ne)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        if self.ggml_type == GGML_TYPE_F32:
            return self.numel * 4
        if self.ggml_type == GGML_TYPE_F16:
            return self.numel * 2
        raise ValueError(
            f"Unsupported GGML tensor dtype {self.ggml_type} for tensor '{self.name}'"
        )

    @property
    def c_shape(self) -> tuple[int, ...]:
        """Row-major (C / PyTorch) shape corresponding to GGML `ne`."""
        return tuple(reversed(self.ne))


class GgufFile:
    """Read-only GGUF v2/v3 container supporting F32 and F16 tensors."""

    def __init__(self, data: bytes | bytearray | memoryview, label: str = "<memory>"):
        self.label = label
        self._buf = memoryview(data)
        self.version: int = 0
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.tensor_list: list[GgufTensorInfo] = []
        self.alignment: int = 32
        self.data_offset: int = 0
        self._parse()

    @classmethod
    def open(cls, path: str | Path) -> "GgufFile":
        p = Path(path)
        raw = p.read_bytes()
        return cls(raw, label=str(p))

    @classmethod
    def from_bytes(cls, data: bytes, label: str = "<memory>") -> "GgufFile":
        return cls(data, label=label)

    def _read_u32(self, off: int) -> tuple[int, int]:
        if off + 4 > len(self._buf):
            raise ValueError(f"{self.label}: truncated GGUF header at offset {off}")
        return struct.unpack_from("<I", self._buf, off)[0], off + 4

    def _read_u64(self, off: int) -> tuple[int, int]:
        if off + 8 > len(self._buf):
            raise ValueError(f"{self.label}: truncated GGUF header at offset {off}")
        return struct.unpack_from("<Q", self._buf, off)[0], off + 8

    def _read_str(self, off: int) -> tuple[str, int]:
        n, off = self._read_u64(off)
        if off + n > len(self._buf):
            raise ValueError(f"{self.label}: truncated GGUF string of length {n}")
        s = bytes(self._buf[off : off + n]).decode("utf-8", errors="strict")
        return s, off + n

    def _read_val(self, vtype: int, off: int) -> tuple[Any, int]:
        if vtype in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[vtype]
            if off + sz > len(self._buf):
                raise ValueError(f"{self.label}: truncated GGUF scalar at offset {off}")
            return struct.unpack_from(fmt, self._buf, off)[0], off + sz
        if vtype == _GGUF_TYPE_STRING:
            return self._read_str(off)
        if vtype == _GGUF_TYPE_ARRAY:
            atype, off = self._read_u32(off)
            alen, off = self._read_u64(off)
            out = []
            for _ in range(alen):
                v, off = self._read_val(atype, off)
                out.append(v)
            return out, off
        raise ValueError(f"{self.label}: unknown GGUF value type {vtype}")

    def _parse(self) -> None:
        buf = self._buf
        if len(buf) < 24 or bytes(buf[:4]) != GGUF_MAGIC:
            raise ValueError(f"{self.label}: not a valid GGUF file (bad magic)")
        self.version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        if self.version not in (2, 3):
            raise ValueError(
                f"{self.label}: unsupported GGUF version {self.version} (expected 2 or 3)"
            )
        off = 24
        for _ in range(n_kv):
            key, off = self._read_str(off)
            vtype, off = self._read_u32(off)
            val, off = self._read_val(vtype, off)
            self.kv[key] = val

        align = self.kv.get("general.alignment", 32)
        if isinstance(align, int) and align > 0 and (align & (align - 1)) == 0:
            self.alignment = align
        else:
            self.alignment = 32

        for _ in range(n_tensors):
            name, off = self._read_str(off)
            n_dims, off = self._read_u32(off)
            if n_dims < 1 or n_dims > 4:
                raise ValueError(
                    f"{self.label}: tensor '{name}' has unsupported rank {n_dims}"
                )
            if off + 8 * n_dims + 12 > len(buf):
                raise ValueError(f"{self.label}: truncated tensor entry '{name}'")
            ne = struct.unpack_from(f"<{n_dims}Q", buf, off)
            off += 8 * n_dims
            ggml_type, rel_off = struct.unpack_from("<IQ", buf, off)
            off += 12
            info = GgufTensorInfo(
                name=name, ne=tuple(int(x) for x in ne), ggml_type=ggml_type, offset=rel_off
            )
            self.tensors[name] = info
            self.tensor_list.append(info)

        rem = off % self.alignment
        self.data_offset = off if rem == 0 else off + (self.alignment - rem)

    def get_str(self, key: str) -> str | None:
        v = self.kv.get(key)
        return v if isinstance(v, str) else None

    def tensor(self, name: str) -> GgufTensorInfo | None:
        return self.tensors.get(name)

    def read_numpy_f32(self, info: GgufTensorInfo) -> np.ndarray:
        """Read tensor as contiguous little-endian float32 NumPy array in C shape."""
        start = self.data_offset + info.offset
        end = start + info.nbytes
        if start < self.data_offset or end > len(self._buf):
            raise ValueError(
                f"{self.label}: tensor '{info.name}' lies outside file "
                f"([{start}, {end}) vs {len(self._buf)})"
            )
        raw = self._buf[start:end]
        if info.ggml_type == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        elif info.ggml_type == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32, copy=True)
        else:
            raise ValueError(
                f"{self.label}: tensor '{info.name}' has unsupported type {info.ggml_type}"
            )
        return arr.reshape(info.c_shape)

    def read_torch_f32(
        self, info: GgufTensorInfo, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        arr = self.read_numpy_f32(info)
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def write_gguf_f32(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, tuple[int, ...] | None]],
    kv: dict[str, Any] | None = None,
    alignment: int = 32,
) -> None:
    """Write a GGUF v3 container (useful for tests and exporting portable bundles).

    Each entry in `tensors` maps `name -> (array, ggml_ne_or_None)`. When
    `ggml_ne_or_None` is None, GGML `ne` is `tuple(reversed(array.shape))`.
    Supports float32 and float16 arrays.
    """
    kv_items = dict(kv or {})
    kv_items.setdefault("general.architecture", "controlvector")

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv_val(v: Any) -> tuple[int, bytes]:
        if isinstance(v, bool):
            return _GGUF_TYPE_BOOL, struct.pack("<?", v)
        if isinstance(v, int):
            return _GGUF_TYPE_UINT32, struct.pack("<I", v)
        if isinstance(v, float):
            return _GGUF_TYPE_FLOAT32, struct.pack("<f", v)
        if isinstance(v, str):
            return _GGUF_TYPE_STRING, _pack_str(v)
        raise TypeError(f"Unsupported KV type: {type(v)}")

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, v in kv_items.items():
        header += _pack_str(k)
        vt, vb = _pack_kv_val(v)
        header += struct.pack("<I", vt)
        header += vb

    payload_parts: list[bytes] = []
    cur_off = 0
    for name, (arr, ne_override) in tensors.items():
        if arr.dtype == np.float16:
            gtype = GGML_TYPE_F16
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            gtype = GGML_TYPE_F32
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        ne = ne_override if ne_override is not None else tuple(reversed(arr.shape))
        header += _pack_str(name)
        header += struct.pack("<I", len(ne))
        header += struct.pack(f"<{len(ne)}Q", *ne)
        header += struct.pack("<IQ", gtype, cur_off)
        payload_parts.append(raw)
        cur_off += len(raw)
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            payload_parts.append(b"\x00" * pad)
            cur_off += pad

    hpad = (alignment - (len(header) % alignment)) % alignment
    if hpad:
        header += b"\x00" * hpad

    Path(path).write_bytes(bytes(header) + b"".join(payload_parts))
