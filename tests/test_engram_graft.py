"""Cross-OS unit, numerical, CLI, mmap, and zero-leak sanitization tests for engram-graft."""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import subprocess
import sys

import pytest

from engram_graft import (
    CausalCrossTokenizerBridge,
    EngramMmapTable,
    apply_mhc_stream_mask,
    apply_sparse_gate_threshold,
    compute_engram_row_ids,
    dequantize_q8_0_row,
    engram_signed_sqrt_gate,
    fold_linear_projection_stdlib,
    match_shared_vocabulary,
    shuffle_in_bucket,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_rolling_hash_and_shuffled_control_invariants() -> None:
    token_map = list(range(1024))
    mult = (76632096046245, 4839876093313, 35959672319349, 73987337458391)
    primes = tuple(16000057 + 2 * i for i in range(24))
    offsets = tuple(i * 16000200 for i in range(24))

    ds_ids = [101, 205, 309, 412]
    r_true = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=False,
    )
    r_shuf = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=True,
        shuffle_seed=42,
    )
    assert len(r_true) == 24
    assert len(r_shuf) == 24
    assert r_true != r_shuf
    for col in range(24):
        assert offsets[col] <= r_true[col] < offsets[col] + primes[col]
        assert offsets[col] <= r_shuf[col] < offsets[col] + primes[col]

    # Determinism check
    r_true_2 = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=False,
    )
    assert r_true == r_true_2


def test_causal_cross_tokenizer_bridge_byte_equivalence() -> None:
    # Different subword splits producing identical byte boundary at end of sequence
    recip_a = {10: b"Import", 11: b"-", 12: b"attribut", 13: b"ing"}
    recip_b = {20: b"Im", 21: b"port-attri", 22: b"buting"}

    def donor_bpe(raw: bytes) -> list[int]:
        # Group every 3 bytes deterministically
        return [100 + sum(raw[i : i + 3]) for i in range(0, len(raw), 3)]

    br_a = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: recip_a[t],
        recipient_is_control=lambda t: t < 10,
        donor_encode_utf8=donor_bpe,
        window_tokens=8,
    )
    br_b = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: recip_b[t],
        recipient_is_control=lambda t: t < 10,
        donor_encode_utf8=donor_bpe,
        window_tokens=8,
    )

    dead_a, ids_a = br_a.donor_suffix_ids([1, 10, 11, 12, 13], pos=4)  # token 1 is BOS control
    dead_b, ids_b = br_b.donor_suffix_ids([1, 20, 21, 22], pos=3)
    assert not dead_a and not dead_b
    assert ids_a == ids_b

    # Control token itself is marked DEAD
    dead_bos, ids_bos = br_a.donor_suffix_ids([1, 10], pos=0)
    assert dead_bos and ids_bos == []


def test_q8_0_dequant_and_cross_os_mmap(tmp_path: pathlib.Path) -> None:
    # Construct 3 rows of 256-dim Q8_0 (8 blocks * 34 bytes = 272 bytes/row) + 192-byte header
    header = b"GGUF" + b"\x00" * 188
    rows_raw = bytearray(header)
    for row_idx in range(3):
        scale = 0.25 * (row_idx + 1)
        scale_f16 = struct.pack("<e", scale)
        for blk in range(8):
            qs = bytes(((j + blk - 16) & 0xFF) for j in range(32))
            rows_raw.extend(scale_f16 + qs)

    fpath = tmp_path / "mini_engram_q8_0.gguf_file"
    fpath.write_bytes(bytes(rows_raw))

    with EngramMmapTable(fpath, data_offset=192, num_rows=3, head_dim=256) as tbl:
        r0 = tbl.get_row(0)
        r2 = tbl.get_row(2)
        cat = tbl.gather_concat([0, 2])
    assert len(r0) == 256
    assert len(cat) == 512
    # Row 0 block 0 j=0 has q = -16, scale = 0.25 -> -4.0
    assert math.isclose(r0[0], -4.0, rel_tol=1e-5)
    # Row 2 block 0 j=0 has q = -16, scale = 0.75 -> -12.0
    assert math.isclose(r2[0], -12.0, rel_tol=1e-5)
    # Verify Windows NTFS file can be unlinked cleanly after context-manager exit
    fpath.unlink()
    assert not fpath.exists()


def test_post_sigmoid_mhc_mask_avoids_zero_dot_half_open_trap() -> None:
    # At dot == 0.0, DeepSeek-V4.1 signed-sqrt gate returns sigmoid(sqrt(1e-6)) ~= 0.50025!
    g_zero = engram_signed_sqrt_gate(0.0)
    assert 0.500 < g_zero < 0.501

    # Post-sigmoid stream_mask={0, 0, 1} forces Streams 0 & 1 to exact 0.0 even when dot=0.0!
    masked = apply_mhc_stream_mask([0.0, 2.0, 1.0], tau=0.05, stream_mask=(0.0, 0.0, 1.0), alpha=0.80)
    assert masked[0] == 0.0
    assert masked[1] == 0.0
    assert masked[2] > 0.0

    # Hard sparsity threshold silences low background leakage completely
    assert apply_sparse_gate_threshold(0.049, tau=0.05) == 0.0
    assert math.isclose(apply_sparse_gate_threshold(0.18, tau=0.05), 0.13, rel_tol=1e-6)


def test_donor_projection_folding_exactness() -> None:
    # Verify (P @ W_donor) @ r == P @ (W_donor @ r)
    p_mat = [[0.5, -1.0, 0.25], [1.5, 0.0, -0.5]]
    w_donor = [[2.0, -1.0, 0.5, 1.0], [0.0, 3.0, -2.0, 0.5], [-4.0, 1.0, 1.0, -2.0]]
    r_vec = [1.2, -0.4, 2.5, -1.0]

    w_folded = fold_linear_projection_stdlib(p_mat, w_donor)
    y_folded = [sum(w_folded[i][j] * r_vec[j] for j in range(4)) for i in range(2)]

    mid = [sum(w_donor[k][j] * r_vec[j] for j in range(4)) for k in range(3)]
    y_two_step = [sum(p_mat[i][k] * mid[k] for k in range(3)) for i in range(2)]
    for a, b in zip(y_folded, y_two_step):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def test_shared_vocab_matching_and_cli_execution() -> None:
    donor = [(0, b"<bos>", True), (10, b" sequence", False), (11, b" sequence", False), (12, b"Goby\xc3\xb4", False)]
    recip = [(1, b"<s>", True), (500, b" sequence", False), (800, b"other", False), (900, b"Goby\xc3\xb4", False)]
    pairs = match_shared_vocabulary(donor, recip)
    assert pairs == [(10, 500, b" sequence"), (12, 900, b"Goby\xc3\xb4")]

    p1 = subprocess.run(
        [sys.executable, "-m", "engram_graft", "hash-demo"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(p1.stdout)
    assert d1["n_heads"] == 24 and not d1["dead"]

    p2 = subprocess.run(
        [sys.executable, "-m", "engram_graft", "audit-results", "--results-dir", "results"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(p2.stdout)
    assert d2["mxfp4_m4_sparse_omni100"]["grafted_acc"] == 0.18
    assert d2["mxfp4_m4_sparse_omni100"]["shuffled_acc"] == 0.14


def test_zero_private_leaks_across_repository() -> None:
    # Build patterns dynamically so this test file itself contains zero literal forbidden strings
    forbidden = [
        re.compile(r"[C-Z]:\\Users\\", re.IGNORECASE),
        re.compile(r"/home/" + r"rna4219", re.IGNORECASE),
        re.compile(r"\bR-" + r"ASI\b"),
        re.compile(r"unified-swarm-" + r"architecture", re.IGNORECASE),
        re.compile(r"qa-knowledge-" + r"base", re.IGNORECASE),
    ]
    checked = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(p.startswith(".git") or p.endswith(".tsuzuri") or p in ("__pycache__", ".pytest_cache") for p in rel_parts):
            continue
        if path.suffix.lower() in (".pyc", ".pyd", ".so", ".dll", ".exe", ".bin", ".npy", ".jpg", ".jpeg", ".png", ".webp"):
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        checked += 1
        for pat in forbidden:
            m = pat.search(txt)
            assert m is None, f"Forbidden leak {pat.pattern!r} found in {path.relative_to(REPO_ROOT)}: {m.group(0)!r}"
    assert checked >= 8


def test_deploy_templates_and_auto_init_patch_contract() -> None:
    svc = (REPO_ROOT / "deploy" / "nemosand.service.example").read_text(encoding="utf-8")
    sh = (REPO_ROOT / "deploy" / "run_nemosand_server.sh").read_text(encoding="utf-8")
    diff = (REPO_ROOT / "patches" / "llama_cpp_b13522" / "nemochonk.cpp.diff").read_text(encoding="utf-8")

    for text in (svc, sh, diff):
        assert "NEMOSAND_ENGRAM_AUTO" in text
        assert "NEMOSAND_KV_BIN" in text
        assert "NEMOSAND_GATE_BIN" in text
    assert "NEMOSAND_ALPHA0=0.80" in svc
    assert "NEMOSAND_TAU0=0.05" in svc
    assert "NEMOSAND_SMASK=0,0,1" in svc
    assert "nc_engram_maybe_auto_init" in diff
