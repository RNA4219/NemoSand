"""Zero-copy read-only mmap reader and IEEE-754 Q8_0 dequantizer for 200GB+ GGUF Engram tables."""

from __future__ import annotations

import mmap
import os
import pathlib
import struct

Q8_0_BLOCK_SIZE = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte IEEE-754 FP16 delta + 32 signed int8 quants


def fp16_to_fp32(h: int) -> float:
    """Exact IEEE-754 half-precision uint16 to Python float."""
    raw = struct.pack("<H", h & 0xFFFF)
    return float(struct.unpack("<e", raw)[0])


def dequantize_q8_0_row(raw_row: bytes | memoryview, head_dim: int = 256) -> list[float]:
    """Dequantize one GGML Q8_0 row (e.g., 256 dims = 8 blocks = 272 bytes) into FP32."""
    if head_dim <= 0 or head_dim % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"head_dim ({head_dim}) must be a positive multiple of {Q8_0_BLOCK_SIZE}")
    n_blocks = head_dim // Q8_0_BLOCK_SIZE
    expected = n_blocks * Q8_0_BLOCK_BYTES
    if len(raw_row) != expected:
        raise ValueError(f"Expected {expected} bytes for Q8_0 row, got {len(raw_row)}")

    mv = memoryview(raw_row)
    out = [0.0] * head_dim
    for b in range(n_blocks):
        base = b * Q8_0_BLOCK_BYTES
        (d,) = struct.unpack_from("<e", mv, base)
        qs = struct.unpack_from("<32b", mv, base + 2)
        out_base = b * Q8_0_BLOCK_SIZE
        for j in range(Q8_0_BLOCK_SIZE):
            out[out_base + j] = float(d) * float(qs[j])
    return out


class EngramMmapTable:
    """Cross-OS read-only mmap reader over a flat GGUF Q8_0 per_layer_token_embd tensor."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        data_offset: int,
        num_rows: int,
        head_dim: int = 256,
    ) -> None:
        if head_dim <= 0 or head_dim % Q8_0_BLOCK_SIZE != 0:
            raise ValueError("Invalid head_dim for Q8_0 table")
        self.path = pathlib.Path(path)
        self.data_offset = int(data_offset)
        self.num_rows = int(num_rows)
        self.head_dim = int(head_dim)
        self.row_bytes = (self.head_dim // Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES

        file_size = self.path.stat().st_size
        needed = self.data_offset + self.num_rows * self.row_bytes
        if file_size < needed:
            raise ValueError(f"File too small ({file_size} bytes) for {self.num_rows} rows (need {needed})")

        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def get_row(self, row_id: int) -> list[float]:
        if self._mm is None:
            raise RuntimeError("EngramMmapTable is closed")
        if row_id < 0 or row_id >= self.num_rows:
            raise IndexError(f"row_id {row_id} out of range [0, {self.num_rows})")
        start = self.data_offset + row_id * self.row_bytes
        raw = self._mm[start : start + self.row_bytes]
        return dequantize_q8_0_row(raw, head_dim=self.head_dim)

    def gather_concat(self, row_ids: list[int]) -> list[float]:
        out: list[float] = []
        for rid in row_ids:
            out.extend(self.get_row(rid))
        return out

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> EngramMmapTable:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
