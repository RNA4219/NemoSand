"""Command-line entrypoint for engram-graft."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

from .hash_bridge import CausalCrossTokenizerBridge, compute_engram_row_ids
from .q8_mmap import EngramMmapTable

DS41_BLK1_MULTIPLIERS = (76632096046245, 4839876093313, 35959672319349, 73987337458391)
DS41_DEMO_PRIMES = tuple(16000057 + 2 * i for i in range(24))
DS41_DEMO_OFFSETS = tuple(i * 16000200 for i in range(24))


def mcnemar_exact_p(b_wins: int, c_losses: int) -> float:
    n = b_wins + c_losses
    if n == 0:
        return 1.0
    k = min(b_wins, c_losses)
    prob = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return min(1.0, 2.0 * prob)


def _cmd_hash_demo(args: argparse.Namespace) -> int:
    pieces = [p.encode("utf-8") for p in args.pieces]
    # One donor ID per byte, independent of the number of recipient pieces.
    token_map = range(10 + 256)

    def recip_decode(tid: int) -> bytes:
        return pieces[tid]

    def recip_ctrl(tid: int) -> bool:
        return tid < 0

    def donor_encode(raw: bytes) -> list[int]:
        # Deterministic byte-level fallback for standalone demo
        return [10 + b for b in raw]

    bridge = CausalCrossTokenizerBridge(
        recipient_decode_piece=recip_decode,
        recipient_is_control=recip_ctrl,
        donor_encode_utf8=donor_encode,
        window_tokens=args.window,
    )
    seq = list(range(len(pieces)))
    dead, ds_ids = bridge.donor_suffix_ids(seq, len(seq) - 1)
    true_rows = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=DS41_BLK1_MULTIPLIERS,
        head_offsets=DS41_DEMO_OFFSETS,
        head_primes=DS41_DEMO_PRIMES,
        dead_current=dead,
        shuffled=False,
    )
    shuf_rows = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=DS41_BLK1_MULTIPLIERS,
        head_offsets=DS41_DEMO_OFFSETS,
        head_primes=DS41_DEMO_PRIMES,
        dead_current=dead,
        shuffled=True,
        shuffle_seed=args.seed,
    )
    payload = {
        "pieces": args.pieces,
        "dead": dead,
        "donor_suffix_len": len(ds_ids),
        "true_hash_rows_head6": true_rows[:6],
        "shuffled_hash_rows_head6": shuf_rows[:6],
        "n_heads": len(true_rows),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def _cmd_inspect_q8(args: argparse.Namespace) -> int:
    with EngramMmapTable(
        args.file,
        data_offset=args.data_offset,
        num_rows=args.num_rows,
        head_dim=args.head_dim,
    ) as tbl:
        vec = tbl.get_row(args.row_id)
    l2 = math.sqrt(sum(v * v for v in vec))
    payload = {
        "file": str(pathlib.Path(args.file).name),
        "row_id": args.row_id,
        "head_dim": len(vec),
        "l2_norm": round(l2, 6),
        "head8": [round(v, 6) for v in vec[:8]],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def _cmd_audit_results(args: argparse.Namespace) -> int:
    res_dir = pathlib.Path(args.results_dir)
    summary_path = res_dir / "summary_metrics.json"
    if not summary_path.is_file():
        print(json.dumps({"error": f"Missing {summary_path}"}), file=sys.stderr)
        return 2
    data: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    mxfp4_m1 = data["mxfp4_phase_m1_aa_omni_300_tf"]
    signal_vs_shuf = round(mxfp4_m1["true_item_nll"] - mxfp4_m1["shuffled_item_nll"], 6)
    leak_noise = round(mxfp4_m1["shuffled_item_nll"] - mxfp4_m1["base_item_nll"], 6)

    m4 = data["mxfp4_m4_sparse_aa_omni_100_direct"]
    p_val = round(mcnemar_exact_p(m4["wins_vs_base"], m4["losses_vs_base"]), 6)

    out: dict[str, Any] = {
        "iq2xs_gap_closed_pct": data["iq2xs_m3_nll_gap_closed_pct"],
        "mxfp4_unthresholded_decomposition": {
            "true_minus_shuffled_signal_nats": signal_vs_shuf,
            "shuffled_minus_base_leak_nats": leak_noise,
            "net_true_minus_base_nats": round(signal_vs_shuf + leak_noise, 6),
        },
        "mxfp4_m4_sparse_omni100": {
            "base_acc": m4["base_exact_acc"],
            "shuffled_acc": m4["shuffled_exact_acc"],
            "grafted_acc": m4["true_exact_acc"],
            "relative_lift_pct": round((m4["true_exact_acc"] - m4["base_exact_acc"]) / m4["base_exact_acc"] * 100.0, 2),
            "gate_selectivity_ratio": round(m4["true_active_rate"] / m4["shuffled_active_rate"], 1),
            "gate_rate_source": m4.get("gate_rate_source", "summary_metrics.json (unspecified split)"),
            "mcnemar_comparator": "base",
            "mcnemar_p_two_sided": p_val,
        },
    }
    v02_path = res_dir / "v02_ablation" / "v02_ablation_summary.json"
    if v02_path.is_file():
        v02 = json.loads(v02_path.read_text(encoding="utf-8"))
        out["v02_kernel_and_selective_audit"] = {
            "warm_fetch_speedup_x": v02["h5_kernel_and_hot_row_cache_verification"]["warm_fetch_speedup_x"],
            "cache_max_delta_logit": v02["h5_kernel_and_hot_row_cache_verification"]["cache_pass2_vs_uncached_max_delta_logit"],
            "fp16_kv_sustained_decode_tps": v02["h5_kernel_and_hot_row_cache_verification"]["fp16_kv_aaii128_sustained_decode_tps"],
            "mx1_omni32_semantic_abstain": v02["h7_dual_selective_risk_coverage_omni32"]["mx1_m4_sparse_all_token"]["semantic_abstain"],
            "union_mx1_and_3phase_aaii128_correct": v02["h4_h6_ablation_negative_result"]["aaii128_bf_m5_hybrid_085x_3phase"]["union_with_mx1_correct"],
        }
    print(json.dumps(out, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="engram-graft", description="Cross-model Engram conditional memory grafting CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("hash-demo", help="Compute causal cross-tokenizer TRUE vs SHUFFLED 24-head row IDs")
    p_h.add_argument("--pieces", nargs="+", default=["attribute", "-", "specifier", "-", "sequence"])
    p_h.add_argument("--window", type=int, default=8)
    p_h.add_argument("--seed", type=int, default=42)
    p_h.add_argument("--pretty", action="store_true")
    p_h.set_defaults(func=_cmd_hash_demo)

    p_q = sub.add_parser("inspect-q8", help="Read and dequantize one Q8_0 row from an mmap Engram table")
    p_q.add_argument("--file", required=True)
    p_q.add_argument("--data-offset", type=int, default=192)
    p_q.add_argument("--num-rows", type=int, required=True)
    p_q.add_argument("--head-dim", type=int, default=256)
    p_q.add_argument("--row-id", type=int, default=0)
    p_q.add_argument("--pretty", action="store_true")
    p_q.set_defaults(func=_cmd_inspect_q8)

    p_a = sub.add_parser("audit-results", help="Verify empirical NLL decomposition and AA-Omniscience lift metrics")
    p_a.add_argument("--results-dir", default="results")
    p_a.add_argument("--pretty", action="store_true")
    p_a.set_defaults(func=_cmd_audit_results)
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
