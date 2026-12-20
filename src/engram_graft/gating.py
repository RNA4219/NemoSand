"""Sparse sentinel gating, post-sigmoid mHC trunk isolation, and single-matrix folding."""

from __future__ import annotations

import math
from collections.abc import Sequence


def engram_signed_sqrt_gate(dot: float, clamp_eps: float = 1e-6) -> float:
    """DeepSeek-V4.1 signed square-root sigmoid gate: sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)).

    Note: At dot == 0.0, copysign(+1, +0.0) yields sigmoid(+1e-3) ~= 0.50025 (half-open!).
    Therefore, mHC stream masking MUST be applied post-sigmoid rather than zeroing w_gate.
    """
    mag = math.sqrt(max(abs(dot), clamp_eps))
    signed = -mag if dot < 0.0 else mag
    if signed >= 0.0:
        return 1.0 / (1.0 + math.exp(-signed))
    ez = math.exp(signed)
    return ez / (1.0 + ez)


def apply_sparse_gate_threshold(gate: float, tau: float) -> float:
    """Post-sigmoid hard sparsity threshold: clamp(gate - tau, 0.0, 1.0).

    Eliminates background orthogonal leakage on ordinary grammar tokens and hash collisions.
    """
    if tau < 0.0:
        raise ValueError("tau must be >= 0.0")
    val = gate - tau
    if val <= 0.0:
        return 0.0
    return 1.0 if val >= 1.0 else val


def apply_mhc_stream_mask(
    stream_dots: Sequence[float],
    *,
    tau: float = 0.0,
    stream_mask: Sequence[float] = (0.0, 0.0, 1.0),
    alpha: float = 1.0,
    keep: float = 1.0,
) -> list[float]:
    """Compute effective per-stream mHC gates with post-sigmoid sparsity threshold and stream isolation."""
    if len(stream_dots) != len(stream_mask):
        raise ValueError("stream_dots and stream_mask length mismatch")
    out: list[float] = []
    for dot, sm in zip(stream_dots, stream_mask):
        g = engram_signed_sqrt_gate(dot)
        g = apply_sparse_gate_threshold(g, tau)
        out.append(g * float(keep) * float(sm) * float(alpha))
    return out


def fold_linear_projection_stdlib(
    translator: Sequence[Sequence[float]],
    donor_weight: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Fold W_grafted = translator @ donor_weight so zero extra runtime matmul is incurred."""
    if not translator or not donor_weight:
        raise ValueError("Matrices must be non-empty")
    d_out = len(translator)
    d_mid = len(translator[0])
    if len(donor_weight) != d_mid:
        raise ValueError(f"Dimension mismatch: translator cols={d_mid} vs donor rows={len(donor_weight)}")
    d_in = len(donor_weight[0])
    folded = [[0.0] * d_in for _ in range(d_out)]
    for i in range(d_out):
        t_row = translator[i]
        f_row = folded[i]
        for k in range(d_mid):
            tk = t_row[k]
            if tk == 0.0:
                continue
            d_row = donor_weight[k]
            for j in range(d_in):
                f_row[j] += tk * d_row[j]
    return folded
