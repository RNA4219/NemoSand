"""Binary capture readers and shared byte-boundary alignment for the M4/M5 trainers."""

from __future__ import annotations

import os
import struct
from typing import BinaryIO

import numpy as np

DS_EMBD, DS_HC = 5120, 4
NC_EMBD, NC_HC = 3072, 3
ROW_DIM = 6144
SENTINEL_BEND = 0xFFFFFFFF


def _read_exact(f: BinaryIO, nbytes: int, path: str | os.PathLike[str]) -> bytes:
    buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"{path}: unexpected EOF (wanted {nbytes} bytes, got {len(buf)})")
    return buf


def _seek_checked(f: BinaryIO, offset: int, file_size: int, path: str | os.PathLike[str]) -> None:
    target = f.tell() + offset
    if target < 0 or target > file_size:
        raise ValueError(f"{path}: truncated file (seek to {target} exceeds size {file_size})")
    f.seek(target)


def read_ds_bin(path: str | os.PathLike[str]) -> dict[str, dict[str, np.ndarray]]:
    segs: dict[str, dict[str, np.ndarray]] = {}
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        (ns,) = struct.unpack("<I", _read_exact(f, 4, path))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", _read_exact(f, 4, path))
            sid = _read_exact(f, lid, path).decode("utf-8")
            (nt,) = struct.unpack("<I", _read_exact(f, 4, path))
            if sid in segs:
                raise ValueError(f"{path}: duplicate segment {sid!r}")
            tokens = np.frombuffer(_read_exact(f, nt * 4, path), dtype="<i4").copy()
            bends = np.frombuffer(_read_exact(f, nt * 4, path), dtype="<u4").copy()
            x0 = np.frombuffer(_read_exact(f, nt * DS_EMBD * DS_HC * 2, path), dtype="<f2").reshape(nt, DS_HC, DS_EMBD).copy()
            _seek_checked(f, nt * DS_EMBD * DS_HC * 2, file_size, path)
            lo0 = np.frombuffer(_read_exact(f, nt * DS_EMBD * DS_HC * 2, path), dtype="<f2").reshape(nt, DS_HC, DS_EMBD).copy()
            _seek_checked(f, nt * DS_EMBD * DS_HC * 2, file_size, path)
            dot0 = np.frombuffer(_read_exact(f, nt * DS_HC * 4, path), dtype="<f4").reshape(nt, DS_HC).copy()
            _seek_checked(f, nt * DS_HC * 4, file_size, path)
            g0 = np.frombuffer(_read_exact(f, nt * DS_HC * 4, path), dtype="<f4").reshape(nt, DS_HC).copy()
            _seek_checked(f, nt * DS_HC * 4, file_size, path)
            segs[sid] = {"tokens": tokens, "bends": bends, "x0": x0, "lo0": lo0, "dot0": dot0, "g0": g0}
        if f.tell() != file_size:
            raise ValueError(f"{path}: trailing bytes ({file_size - f.tell()} unread)")
    return segs


def read_nc_bin(path: str | os.PathLike[str]) -> dict[str, dict[str, np.ndarray]]:
    segs: dict[str, dict[str, np.ndarray]] = {}
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        ns, sr = struct.unpack("<II", _read_exact(f, 8, path))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", _read_exact(f, 4, path))
            sid = _read_exact(f, lid, path).decode("utf-8")
            (nt,) = struct.unpack("<I", _read_exact(f, 4, path))
            if sid in segs:
                raise ValueError(f"{path}: duplicate segment {sid!r}")
            tokens = np.frombuffer(_read_exact(f, nt * 4, path), dtype="<i4").copy()
            bends = np.frombuffer(_read_exact(f, nt * 4, path), dtype="<u4").copy()
            x0 = np.frombuffer(_read_exact(f, nt * NC_EMBD * NC_HC * 2, path), dtype="<f2").reshape(nt, NC_HC, NC_EMBD).copy()
            _seek_checked(f, nt * NC_EMBD * NC_HC * 2, file_size, path)
            lo0 = np.frombuffer(_read_exact(f, nt * NC_EMBD * NC_HC * 2, path), dtype="<f2").reshape(nt, NC_HC, NC_EMBD).copy()
            _seek_checked(f, nt * NC_EMBD * NC_HC * 2 * 3, file_size, path)
            segs[sid] = {"tokens": tokens, "bends": bends, "x0": x0, "lo0": lo0}
            if sr:
                segs[sid]["r0"] = np.frombuffer(_read_exact(f, nt * ROW_DIM * 2, path), dtype="<f2").reshape(nt, ROW_DIM).copy()
                _seek_checked(f, nt * ROW_DIM * 2, file_size, path)
        if f.tell() != file_size:
            raise ValueError(f"{path}: trailing bytes ({file_size - f.tell()} unread)")
    return segs


def _validated_bends(bends: np.ndarray, sid: str, label: str) -> list[tuple[int, int]]:
    valid: list[tuple[int, int]] = []
    prev = -1
    for idx, raw_be in enumerate(bends):
        be = int(raw_be)
        if be == SENTINEL_BEND:
            continue
        if be <= prev:
            raise ValueError(f"{sid}: non-monotonic or duplicate {label} byte end {be} after {prev}")
        prev = be
        valid.append((idx, be))
    return valid


def align_splits(
    ds_s: dict[str, dict[str, np.ndarray]],
    rows_s: dict[str, dict[str, np.ndarray]],
    mx_s: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    xd, ld, dd, gd, xm, lm, rr = [], [], [], [], [], [], []
    if not ds_s or ds_s.keys() != rows_s.keys() or ds_s.keys() != mx_s.keys():
        raise ValueError("Teacher, row and activation captures must contain the same segments")
    for sid in sorted(mx_s):
        ds, rw, mx = ds_s[sid], rows_s[sid], mx_s[sid]
        # The two Nano captures share a tokenizer. A token shift invalidates the
        # entire suffix, even where subsequent byte ends happen to agree.
        if not np.array_equal(rw["bends"], mx["bends"]) or not np.array_equal(rw["tokens"], mx["tokens"]):
            raise ValueError(f"{sid}: row and activation token IDs or byte ends differ")
        if rw.get("r0") is None or len(rw["r0"]) != len(mx["bends"]):
            raise ValueError(f"{sid}: missing or incomplete Engram rows")
        ds_valid = _validated_bends(ds["bends"], sid, "teacher")
        mx_valid = _validated_bends(mx["bends"], sid, "student")
        if not ds_valid or not mx_valid:
            continue
        if ds_valid[-1][1] != mx_valid[-1][1]:
            raise ValueError(
                f"{sid}: teacher/student final byte ends differ ({ds_valid[-1][1]} vs {mx_valid[-1][1]})"
            )
        # The bridge zeroes the complete row for a skipped lookup, including
        # byte-fallback tokens that do not yet complete a UTF-8 character.
        live = np.any(rw["r0"] != 0, axis=1)
        bmap = {be: j for j, be in ds_valid}
        idn, idd = [], []
        for i, be in mx_valid:
            if live[i] and be in bmap:
                idn.append(i)
                idd.append(bmap[be])
        if not idn:
            continue
        idn_arr, idd_arr = np.array(idn), np.array(idd)
        xd.append(ds["x0"][idd_arr])
        ld.append(ds["lo0"][idd_arr])
        dd.append(ds["dot0"][idd_arr])
        gd.append(ds["g0"][idd_arr])
        xm.append(mx["x0"][idn_arr])
        lm.append(mx["lo0"][idn_arr])
        rr.append(rw["r0"][idn_arr])
    if not rr:
        raise ValueError("No live rows at common donor/recipient byte ends")
    return {
        "x_ds": np.concatenate(xd),
        "lo_ds": np.concatenate(ld),
        "dot_ds": np.concatenate(dd),
        "g_ds": np.concatenate(gd),
        "x_mx": np.concatenate(xm),
        "lo_mx": np.concatenate(lm),
        "rows": np.concatenate(rr),
    }
