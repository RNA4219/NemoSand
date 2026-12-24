"""Binary capture readers and shared byte-boundary alignment for the M4/M5 trainers."""

from __future__ import annotations

import struct

import numpy as np

DS_EMBD, DS_HC = 5120, 4
NC_EMBD, NC_HC = 3072, 3
ROW_DIM = 6144


def read_ds_bin(path: str) -> dict[str, dict[str, np.ndarray]]:
    segs: dict[str, dict[str, np.ndarray]] = {}
    with open(path, "rb") as f:
        (ns,) = struct.unpack("<I", f.read(4))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", f.read(4))
            sid = f.read(lid).decode("utf-8")
            (nt,) = struct.unpack("<I", f.read(4))
            if sid in segs:
                raise ValueError(f"{path}: duplicate segment {sid!r}")
            tokens = np.frombuffer(f.read(nt * 4), dtype="<i4")
            bends = np.frombuffer(f.read(nt * 4), dtype=np.uint32).copy()
            x0 = np.frombuffer(f.read(nt * DS_EMBD * DS_HC * 2), dtype=np.float16).reshape(nt, DS_HC, DS_EMBD).copy()
            f.seek(nt * DS_EMBD * DS_HC * 2, 1)
            lo0 = np.frombuffer(f.read(nt * DS_EMBD * DS_HC * 2), dtype=np.float16).reshape(nt, DS_HC, DS_EMBD).copy()
            f.seek(nt * DS_EMBD * DS_HC * 2, 1)
            dot0 = np.frombuffer(f.read(nt * DS_HC * 4), dtype=np.float32).reshape(nt, DS_HC).copy()
            f.seek(nt * DS_HC * 4, 1)
            g0 = np.frombuffer(f.read(nt * DS_HC * 4), dtype=np.float32).reshape(nt, DS_HC).copy()
            f.seek(nt * DS_HC * 4, 1)
            segs[sid] = {"tokens": tokens, "bends": bends, "x0": x0, "lo0": lo0, "dot0": dot0, "g0": g0}
    return segs


def read_nc_bin(path: str) -> dict[str, dict[str, np.ndarray]]:
    segs: dict[str, dict[str, np.ndarray]] = {}
    with open(path, "rb") as f:
        ns, sr = struct.unpack("<II", f.read(8))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", f.read(4))
            sid = f.read(lid).decode("utf-8")
            (nt,) = struct.unpack("<I", f.read(4))
            if sid in segs:
                raise ValueError(f"{path}: duplicate segment {sid!r}")
            tokens = np.frombuffer(f.read(nt * 4), dtype="<i4")
            bends = np.frombuffer(f.read(nt * 4), dtype=np.uint32).copy()
            x0 = np.frombuffer(f.read(nt * NC_EMBD * NC_HC * 2), dtype=np.float16).reshape(nt, NC_HC, NC_EMBD).copy()
            f.seek(nt * NC_EMBD * NC_HC * 2, 1)
            lo0 = np.frombuffer(f.read(nt * NC_EMBD * NC_HC * 2), dtype=np.float16).reshape(nt, NC_HC, NC_EMBD).copy()
            f.seek(nt * NC_EMBD * NC_HC * 2 * 3, 1)
            segs[sid] = {"tokens": tokens, "bends": bends, "x0": x0, "lo0": lo0}
            if sr:
                segs[sid]["r0"] = np.frombuffer(f.read(nt * ROW_DIM * 2), dtype=np.float16).reshape(nt, ROW_DIM).copy()
                f.seek(nt * ROW_DIM * 2, 1)
    return segs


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
        # The bridge zeroes the complete row for a skipped lookup, including
        # byte-fallback tokens that do not yet complete a UTF-8 character.
        live = np.any(rw["r0"] != 0, axis=1)
        bmap = {int(be): j for j, be in enumerate(ds["bends"]) if be != 0xFFFFFFFF}
        idn, idd = [], []
        for i, be in enumerate(mx["bends"]):
            if live[i] and be != 0xFFFFFFFF and int(be) in bmap:
                idn.append(i)
                idd.append(bmap[int(be)])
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
