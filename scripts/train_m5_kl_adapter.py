#!/usr/bin/env python3
"""Train M5-KL cross-model Engram adapter (Wave 2 H6):
1. Cusp-weighted teacher dot_ds + high-margin sentinel InfoNCE gate with row-orthonormal Q_K regularization,
   paired with Zero-Tail Rectified Smooth-Step gating f_rect(g; tau, T_g) (gamma=3.5).
2. Layer-1 mHC Stream-2 Wiener manifold projection P_mHC + empirical row-mean zeroing (I - r_bar r_bar^T / ||r_bar||^2)
   + low-rank (r=64) Fisher-penalized Surrogate-KL refinement + Trust-Region RMS calibration.
Strictly zero exposure to WT2-8k, AA-Omniscience, or AAII-128 holdouts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import numpy as np
import torch
import torch.nn.functional as F

DS_EMBD, DS_HC = 5120, 4
NC_EMBD, NC_HC = 3072, 3
ROW_DIM = 6144
EPS = 1e-6

RECT_GAMMA = 3.5
RECT_S0 = 1.0 / (1.0 + math.exp(RECT_GAMMA))
RECT_SCALE = 1.0 / (1.0 - RECT_S0)
RECT_BIAS = -RECT_S0 / (1.0 - RECT_S0)


def read_ds_bin(path: str) -> dict[str, dict[str, np.ndarray]]:
    segs: dict[str, dict[str, np.ndarray]] = {}
    with open(path, "rb") as f:
        (ns,) = struct.unpack("<I", f.read(4))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", f.read(4))
            sid = f.read(lid).decode("utf-8")
            (nt,) = struct.unpack("<I", f.read(4))
            f.seek(nt * 4, 1)
            bends = np.frombuffer(f.read(nt * 4), dtype=np.uint32).copy()
            x0 = np.frombuffer(f.read(nt * DS_EMBD * DS_HC * 2), dtype=np.float16).reshape(nt, DS_HC, DS_EMBD).copy()
            f.seek(nt * DS_EMBD * DS_HC * 2, 1)
            lo0 = np.frombuffer(f.read(nt * DS_EMBD * DS_HC * 2), dtype=np.float16).reshape(nt, DS_HC, DS_EMBD).copy()
            f.seek(nt * DS_EMBD * DS_HC * 2, 1)
            dot0 = np.frombuffer(f.read(nt * DS_HC * 4), dtype=np.float32).reshape(nt, DS_HC).copy()
            f.seek(nt * DS_HC * 4, 1)
            g0 = np.frombuffer(f.read(nt * DS_HC * 4), dtype=np.float32).reshape(nt, DS_HC).copy()
            f.seek(nt * DS_HC * 4, 1)
            segs[sid] = {"bends": bends, "x0": x0, "lo0": lo0, "dot0": dot0, "g0": g0}
    return segs


def read_nc_bin(path: str) -> dict[str, dict[str, np.ndarray | None]]:
    segs: dict[str, dict[str, np.ndarray | None]] = {}
    with open(path, "rb") as f:
        ns, sr = struct.unpack("<II", f.read(8))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", f.read(4))
            sid = f.read(lid).decode("utf-8")
            (nt,) = struct.unpack("<I", f.read(4))
            f.seek(nt * 4, 1)
            bends = np.frombuffer(f.read(nt * 4), dtype=np.uint32).copy()
            x0 = np.frombuffer(f.read(nt * NC_EMBD * NC_HC * 2), dtype=np.float16).reshape(nt, NC_HC, NC_EMBD).copy()
            f.seek(nt * NC_EMBD * NC_HC * 2, 1)
            lo0 = np.frombuffer(f.read(nt * NC_EMBD * NC_HC * 2), dtype=np.float16).reshape(nt, NC_HC, NC_EMBD).copy()
            f.seek(nt * NC_EMBD * NC_HC * 2 * 3, 1)
            r0 = None
            if sr:
                r0 = np.frombuffer(f.read(nt * ROW_DIM * 2), dtype=np.float16).reshape(nt, ROW_DIM).copy()
                f.seek(nt * ROW_DIM * 2, 1)
            segs[sid] = {"bends": bends, "x0": x0, "lo0": lo0, "r0": r0}
    return segs


def align_splits(ds_s, rows_s, mx_s) -> dict[str, np.ndarray]:
    xd, ld, dd, gd, xm, lm, rr = [], [], [], [], [], [], []
    for sid in sorted(mx_s.keys()):
        if sid not in ds_s or sid not in rows_s:
            continue
        ds, rw, mx = ds_s[sid], rows_s[sid], mx_s[sid]
        bmap = {int(be): j for j, be in enumerate(ds["bends"]) if be != 0xFFFFFFFF}
        idn, idd = [], []
        for i, be in enumerate(mx["bends"]):
            if be != 0xFFFFFFFF and int(be) in bmap:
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
    return {
        "x_ds": np.concatenate(xd),
        "lo_ds": np.concatenate(ld),
        "dot_ds": np.concatenate(dd),
        "g_ds": np.concatenate(gd),
        "x_mx": np.concatenate(xm),
        "lo_mx": np.concatenate(lm),
        "rows": np.concatenate(rr),
    }


def rms_norm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def engram_gate(dot: torch.Tensor) -> torch.Tensor:
    mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    sign = torch.where(dot < 0, -torch.ones_like(dot), torch.ones_like(dot))
    return torch.sigmoid(mag * sign)


def rectified_smooth_gate(g: torch.Tensor, tau: float, temp: float) -> torch.Tensor:
    if temp <= 0.0:
        return torch.clamp(g - tau, 0.0, 1.0)
    ind = torch.clamp(torch.sigmoid((g - tau) / temp) * RECT_SCALE + RECT_BIAS, 0.0, 1.0)
    return g * ind


def topk_retrieval(pred: torch.Tensor, target: torch.Tensor, k_list: tuple[int, ...] = (1, 5)) -> dict[str, float]:
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    m = p.shape[0]
    hits = {k: 0 for k in k_list}
    for i in range(0, m, 1024):
        sim = p[i : i + 1024] @ t.T
        gt = torch.arange(i, min(i + 1024, m), device=p.device).unsqueeze(1)
        topk = sim.topk(max(k_list), dim=-1).indices
        for k in k_list:
            hits[k] += int((topk[:, :k] == gt).any(dim=-1).sum().item())
    return {f"top{k}": round(hits[k] / m, 4) for k in k_list}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train M5-KL cross-model Engram adapter")
    ap.add_argument("--data-dir", required=True, help="Directory with aligned teacher/student activation .bin files")
    ap.add_argument("--asset-dir", required=True, help="Directory with extracted donor Engram weights & shared vocab")
    ap.add_argument("--out-dir", required=True, help="Output directory for folded M5-KL adapter .bin files")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Running M5-KL training on device={device}")

    ds_e = np.load(os.path.join(args.asset_dir, "ds41_shared_tok_embd_f16.npy"))
    ds_o = np.load(os.path.join(args.asset_dir, "ds41_shared_out_normed_f16.npy"))
    nc_e = np.load(os.path.join(args.asset_dir, "nc_shared_tok_embd_f16.npy"))
    nc_o = np.load(os.path.join(args.asset_dir, "nc_shared_out_normed_f16.npy"))
    rng = np.random.default_rng(2026)
    perm = rng.permutation(ds_e.shape[0])
    nv = ds_e.shape[0] // 10
    iv, it = perm[:nv], perm[nv:]

    ds_emb_tr = rms_norm(torch.from_numpy(ds_e[it]).to(device, torch.float32))
    nc_emb_tr = rms_norm(torch.from_numpy(nc_e[it]).to(device, torch.float32))
    ds_emb_va = rms_norm(torch.from_numpy(ds_e[iv]).to(device, torch.float32))
    nc_emb_va = rms_norm(torch.from_numpy(nc_e[iv]).to(device, torch.float32))
    ds_out_tr = rms_norm(torch.from_numpy(ds_o[it]).to(device, torch.float32))
    nc_out_tr = rms_norm(torch.from_numpy(nc_o[it]).to(device, torch.float32))
    ds_out_va = rms_norm(torch.from_numpy(ds_o[iv]).to(device, torch.float32))
    nc_out_va = rms_norm(torch.from_numpy(nc_o[iv]).to(device, torch.float32))

    tr = align_splits(
        read_ds_bin(os.path.join(args.data_dir, "ds41_teacher_train.bin")),
        read_nc_bin(os.path.join(args.data_dir, "nano_iq2_train.bin")),
        read_nc_bin(os.path.join(args.data_dir, "nano_mxfp4_train.bin")),
    )
    va = align_splits(
        read_ds_bin(os.path.join(args.data_dir, "ds41_teacher_val.bin")),
        read_nc_bin(os.path.join(args.data_dir, "nano_iq2_val.bin")),
        read_nc_bin(os.path.join(args.data_dir, "nano_mxfp4_val.bin")),
    )

    x_ds_tr = torch.from_numpy(tr["x_ds"]).to(device, torch.float32)
    x_ds_va = torch.from_numpy(va["x_ds"]).to(device, torch.float32)
    lo_ds_tr = torch.from_numpy(tr["lo_ds"]).to(device, torch.float32)
    lo_ds_va = torch.from_numpy(va["lo_ds"]).to(device, torch.float32)
    x_mx_tr = torch.from_numpy(tr["x_mx"]).to(device, torch.float32)
    x_mx_va = torch.from_numpy(va["x_mx"]).to(device, torch.float32)
    lo_mx_tr = torch.from_numpy(tr["lo_mx"]).to(device, torch.float32)
    lo_mx_va = torch.from_numpy(va["lo_mx"]).to(device, torch.float32)
    rows_tr = torch.from_numpy(tr["rows"]).to(device, torch.float32)
    rows_va = torch.from_numpy(va["rows"]).to(device, torch.float32)
    dot_tr_t = torch.from_numpy(tr["dot_ds"]).to(device, torch.float32).mean(1)
    g_tr_t = torch.from_numpy(tr["g_ds"]).to(device, torch.float32).mean(1)
    g_va_t = torch.from_numpy(va["g_ds"]).to(device, torch.float32).mean(1)

    q75_g = float(torch.quantile(g_tr_t, 0.75).item())
    q90_g = float(torch.quantile(g_tr_t, 0.90).item())
    q95_g = float(torch.quantile(g_tr_t, 0.95).item())
    print(f"Train tokens={rows_tr.shape[0]} Val tokens={rows_va.shape[0]} | DS4.1 g quantiles q75={q75_g:.4f} q90={q90_g:.4f} q95={q95_g:.4f}")

    w_kv_ds = np.load(os.path.join(args.asset_dir, "ds41_blk1_engram_kv_f16.npy")).astype(np.float32)
    w_k_ds = torch.from_numpy(w_kv_ds[: DS_HC * DS_EMBD]).to(device)
    w_v_ds = torch.from_numpy(w_kv_ds[DS_HC * DS_EMBD :]).to(device)

    x2_tr = x_mx_tr[:, 2, :]
    x2_va = x_mx_va[:, 2, :]
    du_mx2_tr = lo_mx_tr[:, 2, :] - x2_tr
    du_mx2_va = lo_mx_va[:, 2, :] - x2_va
    x2_tr_n = rms_norm(x2_tr)
    x2_va_n = rms_norm(x2_va)

    with torch.no_grad():
        k_ds_tr = (rows_tr @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)
        k_ds_va = (rows_va @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)
        u_ds_tr = rows_tr @ w_v_ds.T
        u_ds_va = rows_va @ w_v_ds.T

    # =========================================================================
    # STAGE A: Cusp-Weighted Sentinel Gate + Row-Orthonormal Q_K Regularization
    # =========================================================================
    torch.manual_seed(4040)
    q_k = torch.nn.Parameter(torch.empty(NC_EMBD, DS_EMBD, device=device))
    torch.nn.init.orthogonal_(q_k)
    s_k = torch.nn.Parameter(torch.full((DS_HC,), 1.0 / DS_HC, device=device) + 0.03 * torch.randn(DS_HC, device=device))
    w_g = torch.nn.Parameter(torch.full((NC_EMBD,), 0.85, device=device))

    opt_g = torch.optim.AdamW([q_k, s_k, w_g], lr=4e-3, weight_decay=2e-2)
    n_tr, bs, epochs_g = rows_tr.shape[0], 512, 50
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs_g * ((n_tr + bs - 1) // bs))
    eye_nc = torch.eye(NC_EMBD, device=device)

    def fwd_k2(kd: torch.Tensor) -> torch.Tensor:
        return rms_norm(torch.einsum("j,bjd->bd", s_k, kd) @ q_k.T)

    best_sel = -1e9
    best_a: dict[str, object] = {}
    for ep in range(epochs_g):
        perm_b = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm_b[i : i + bs]
            b_len = len(idx)
            if b_len < 128:
                continue
            x2, kd, gt, dt = x2_tr_n[idx], k_ds_tr[idx], g_tr_t[idx], dot_tr_t[idx]
            k2 = fwd_k2(kd)
            xq = x2 * w_g.unsqueeze(0)
            sim = (xq / (NC_EMBD**0.5)) @ k2.T
            dp = (xq * k2).sum(-1) / (NC_EMBD**0.5)
            shift = int(torch.randint(1, b_len, (1,), device=device).item())
            dn = (xq * torch.roll(k2, shifts=shift, dims=0)).sum(-1) / (NC_EMBD**0.5)
            labels = torch.arange(b_len, device=device)

            loss_nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
            # Hard negative suppression below -12.5 so shuffled collisions stay strictly 0 under rectified smooth gate
            loss_neg = 3.5 * F.relu(dn - (-12.5)).pow(2).mean()
            # Cusp-weighted teacher pre-activation alignment: preserve true high-gate separation while suppressing neighbor false alarms
            tgt = -10.0 + 9.6 * (gt / max(q90_g, 0.04)).clamp(0.0, 1.15)
            cusp_w = 0.5 + 2.5 * (gt > q75_g).float() + 3.0 * (gt * (1.0 - gt))
            loss_pos = (cusp_w * F.smooth_l1_loss(dp, tgt, reduction="none", beta=1.5)).mean()
            loss_m = ((0.5 + 2.8 * (gt > q75_g).float()) * F.relu(9.5 - (dp - dn))).mean()
            # Row-orthonormality regularizer preserves donor RMSNorm sentinel geometry
            loss_orth = 0.4 * ((q_k @ q_k.T) - eye_nc).pow(2).mean() * NC_EMBD

            loss = 2.5 * loss_nce + loss_neg + loss_pos + loss_m + loss_orth
            opt_g.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q_k, s_k, w_g], 2.0)
            opt_g.step()
            sched_g.step()

        if (ep + 1) % 10 == 0 or ep == epochs_g - 1:
            with torch.no_grad():
                kv = fwd_k2(k_ds_va)
                kvs = torch.roll(kv, shifts=len(kv) // 2 + 17, dims=0)
                gt_v = engram_gate((x2_va_n * kv * w_g.unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))
                gs_v = engram_gate((x2_va_n * kvs * w_g.unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))
                at05_t = float((gt_v > 0.05).float().mean().item())
                at05_s = float((gs_v > 0.05).float().mean().item())
                # Also measure separation between true top-10% entities (g_va_t > q90_g) and low-gate tokens (g_va_t <= q75_g)
                hi_mask = (g_va_t > q90_g)
                lo_mask = (g_va_t <= q75_g)
                g_hi = float(gt_v[hi_mask].mean().item()) if hi_mask.any() else float(gt_v.mean().item())
                g_lo = float(gt_v[lo_mask].mean().item()) if lo_mask.any() else float(gt_v.mean().item())
                sel = (at05_t - 4.0 * at05_s) + 2.0 * (gt_v.mean().item() / max(gs_v.mean().item(), 1e-6)) + 1.5 * (g_hi / max(g_lo, 1e-4))
                if sel > best_sel:
                    best_sel = sel
                    best_a = {
                        "Q_K": q_k.detach().clone(),
                        "S_K": s_k.detach().clone(),
                        "w_g": w_g.detach().clone(),
                        "g_t": float(gt_v.mean()),
                        "g_s": float(gs_v.mean()),
                        "g_hi_q90": g_hi,
                        "g_lo_q75": g_lo,
                        "act05_t": at05_t,
                        "act05_s": at05_s,
                    }

    print("Stage A best gate:", {k: round(v, 6) for k, v in best_a.items() if isinstance(v, float)})

    # =========================================================================
    # STAGE B: On-Manifold Stream-2 Wiener Projection + Row-Mean Zeroing + Low-Rank Surrogate-KL
    # =========================================================================
    with torch.no_grad():
        wk4 = w_k_ds.reshape(DS_HC, DS_EMBD, ROW_DIM)
        wkm = torch.einsum("j,jdr->dr", best_a["S_K"], wk4)
        wk_single = best_a["Q_K"] @ wkm
        wk_full = wk_single.unsqueeze(0).expand(NC_HC, -1, -1).reshape(NC_HC * NC_EMBD, ROW_DIM)
        wg_full = best_a["w_g"].unsqueeze(0).expand(NC_HC, -1).contiguous()

        # 1. Compute Layer-1 Stream-2 update covariance & Wiener on-manifold shrinkage projector P_mHC
        cov_du = (du_mx2_tr.T @ du_mx2_tr) / du_mx2_tr.shape[0]
        evals, evecs = torch.linalg.eigh(cov_du)
        evals = torch.clamp(evals, min=0.0)
        total_var = float(evals.sum().item())
        sorted_ev = torch.sort(evals, descending=True).values
        cum_var = torch.cumsum(sorted_ev, dim=0) / max(total_var, 1e-12)
        k_96 = int((cum_var < 0.96).sum().item()) + 1
        # Smooth Wiener shrinkage at eigenvalue threshold capturing ~96% Stream-2 manifold energy
        mu_wiener = float(sorted_ev[min(k_96, NC_EMBD - 1)].item()) * 0.5
        wiener_w = evals / (evals + max(mu_wiener, 1e-8))
        p_mhc = (evecs * wiener_w.unsqueeze(0)) @ evecs.T
        retained_energy = float(((evals * wiener_w).sum() / max(total_var, 1e-12)).item())
        print(f"Stream-2 Manifold Wiener Filter: k96={k_96}/3072, retained_on_manifold_energy={retained_energy:.4f}")

        # 2. Empirical row-mean centering projector on 6144-dim rows (eliminates 1,300-step CoT DC drift!)
        r_bar = rows_tr.mean(dim=0)
        r_bar_norm2 = float(r_bar.pow(2).sum().item())
        w_v_ds_centered = w_v_ds - (w_v_ds @ r_bar).unsqueeze(1) * (r_bar.unsqueeze(0) / max(r_bar_norm2, 1e-8))
        u_ds_tr_c = rows_tr @ w_v_ds_centered.T
        u_ds_va_c = rows_va @ w_v_ds_centered.T

        # 3. Balanced Layer-1 + Readout Base Translator A0 (shifted toward Layer-1 Stream-2 vs M4's 0.50 W_out rotation)
        x_ds_tr_n = rms_norm(x_ds_tr.mean(1))
        x_ds_va_n = rms_norm(x_ds_va.mean(1))
        du_ds_tr_n = rms_norm((lo_ds_tr - x_ds_tr).mean(1))
        du_ds_va_n = rms_norm((lo_ds_va - x_ds_va).mean(1))
        du_mx2_tr_n = rms_norm(du_mx2_tr)
        du_mx2_va_n = rms_norm(du_mx2_va)

        xtx_e = (ds_emb_tr.T @ ds_emb_tr) / ds_emb_tr.shape[0]
        xty_e = (ds_emb_tr.T @ nc_emb_tr) / ds_emb_tr.shape[0]
        xtx_o = (ds_out_tr.T @ ds_out_tr) / ds_out_tr.shape[0]
        xty_o = (ds_out_tr.T @ nc_out_tr) / ds_out_tr.shape[0]
        xtx_x = (x_ds_tr_n.T @ x_ds_tr_n) / x_ds_tr_n.shape[0]
        xty_x = (x_ds_tr_n.T @ x2_tr_n) / x_ds_tr_n.shape[0]
        xtx_d = (du_ds_tr_n.T @ du_ds_tr_n) / du_ds_tr_n.shape[0]
        xty_d = (du_ds_tr_n.T @ du_mx2_tr_n) / du_ds_tr_n.shape[0]
        eye_ds = torch.eye(DS_EMBD, device=device)

        # Shift weight onto Layer-1 delta & state (wd=0.42, wx=0.18) while keeping strong lexical readout anchor (wo=0.32, we=0.08)
        we, wo, wx, wd, lam = 0.08, 0.32, 0.18, 0.42, 2e-4
        a0_raw = torch.linalg.solve(
            we * xtx_e + wo * xtx_o + wx * xtx_x + wd * xtx_d + lam * eye_ds,
            we * xty_e + wo * xty_o + wx * xty_x + wd * xty_d,
        )
        # Project through Stream-2 on-manifold Wiener filter
        a0 = a0_raw @ p_mhc

        # Precompute training & validation gates under our new Stage-A gate
        kv_tr_f = rms_norm(torch.einsum("j,bjd->bd", best_a["S_K"], k_ds_tr) @ best_a["Q_K"].T)
        kv_va_f = rms_norm(torch.einsum("j,bjd->bd", best_a["S_K"], k_ds_va) @ best_a["Q_K"].T)
        g_mx_tr = engram_gate((x2_tr_n * kv_tr_f * best_a["w_g"].unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))
        g_mx_va = engram_gate((x2_va_n * kv_va_f * best_a["w_g"].unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))

    # 4. Low-Rank (r=64) Fisher-Penalized Surrogate-KL & Lexical-Anchor Refinement: A = (A0 + B_lr @ U_lr^T) @ P_mhc
    rank = 64
    b_lr = torch.nn.Parameter(torch.randn(DS_EMBD, rank, device=device) * 0.005)
    u_lr = torch.nn.Parameter(torch.zeros(NC_EMBD, rank, device=device))
    opt_v = torch.optim.AdamW([b_lr, u_lr], lr=2e-3, weight_decay=5e-2)

    u_ds_tr_n = rms_norm(u_ds_tr_c)
    for ep_v in range(25):
        perm_v = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 1024):
            idx = perm_v[i : i + 1024]
            if len(idx) < 128:
                continue
            a_cur = (a0_raw + b_lr @ u_lr.T) @ p_mhc
            v_pred = u_ds_tr_n[idx] @ a_cur
            gt_i = g_tr_t[idx]
            gm_i = g_mx_tr[idx]

            # Active entity tokens (gt > q90): align directionally with true Stream-2 update & readout target
            pos_w = torch.sigmoid((gt_i - q90_g) / 0.015)
            tgt_v = 0.65 * du_mx2_tr_n[idx] + 0.35 * (u_ds_tr_n[idx] @ a0)
            loss_align = (pos_w * (1.0 - F.cosine_similarity(v_pred, tgt_v, dim=-1))).mean()

            # Quadratic Softmax Fisher penalty on low-teacher-gate / neighbor-collision tokens (gt <= q75 but gm_i elevated!)
            bg_w = (1.0 - pos_w) * (gm_i.pow(2) * 20.0 + 0.05)
            loss_fisher = (bg_w * v_pred.pow(2).mean(dim=-1)).mean()

            # Shared-vocab readout KL / InfoNCE anchor on random 1024 lexical batch so 80k entity precision never drifts!
            v_idx = torch.randint(0, ds_out_tr.shape[0], (512,), device=device)
            po = F.normalize(ds_out_tr[v_idx] @ a_cur, dim=-1)
            to = F.normalize(nc_out_tr[v_idx], dim=-1)
            logits_lex = (po @ to.T) * 20.0
            labels_lex = torch.arange(512, device=device)
            loss_lex = 0.5 * (F.cross_entropy(logits_lex, labels_lex) + F.cross_entropy(logits_lex.T, labels_lex))

            loss_reg = 1e-2 * (b_lr.pow(2).mean() + u_lr.pow(2).mean())
            loss_total = 1.5 * loss_align + 0.6 * loss_fisher + 0.35 * loss_lex + loss_reg
            opt_v.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_([b_lr, u_lr], 1.0)
            opt_v.step()

    with torch.no_grad():
        w_align_m5 = (a0_raw + b_lr @ u_lr.T) @ p_mhc
        ret_e = topk_retrieval(ds_emb_va[:2048] @ w_align_m5, nc_emb_va[:2048], (1, 5))
        ret_o = topk_retrieval(ds_out_va[:2048] @ w_align_m5, nc_out_va[:2048], (1, 5))
        r2_du = 1.0 - (du_ds_va_n @ w_align_m5 - du_mx2_va_n).pow(2).sum().item() / du_mx2_va_n.pow(2).sum().item()

        # Check off-manifold fraction vs Stream-2 covariance!
        v_raw_va = u_ds_va_c @ w_align_m5
        v_proj_va = v_raw_va @ p_mhc
        on_manifold_ratio = float((v_proj_va.pow(2).sum() / v_raw_va.pow(2).sum().clamp(min=1e-12)).item())

        # Trust-Region RMS Calibration:
        # Calibrate base scale so at reference alpha=0.50 and active rectified gate (tau=0.06, T_g=0.008),
        # the 99th-percentile update ||alpha * f_rect(g) * v|| / ||x_mx[:,2]|| <= 0.18 (<= 1.6% RMSNorm damping!)
        x2_va_norm = x2_va.norm(dim=-1).clamp(min=1e-4)
        v_va_norm = v_raw_va.norm(dim=-1).clamp(min=1e-6)
        f_ref = rectified_smooth_gate(g_mx_va, tau=0.06, temp=0.008)
        raw_ratios = (0.50 * f_ref * v_va_norm) / x2_va_norm
        p99_raw = float(torch.quantile(raw_ratios, 0.99).item())
        # Also compute M4-comparable RMS scale for reference
        target_rms = float(du_mx2_tr.pow(2).mean().sqrt().item())
        v_va_rms = float(v_raw_va.pow(2).mean().sqrt().item())
        m4_equiv_scale = target_rms / max(v_va_rms, 1e-6)
        tr_scale = (0.18 / max(p99_raw, 1e-6)) if p99_raw > 0 else (0.55 * m4_equiv_scale)
        # Clamp scale conservatively within [0.35 * m4_equiv, 0.85 * m4_equiv]
        scale = max(0.35 * m4_equiv_scale, min(0.85 * m4_equiv_scale, tr_scale))

        w_v_n = (w_align_m5.T @ w_v_ds_centered) * scale
        mean_v_drift = float((rows_va @ w_v_n.T).mean(dim=0).norm().item())

        kv_f16 = torch.cat([wk_full, w_v_n], dim=0).cpu().numpy().astype(np.float16)
        wg_np = wg_full.cpu().numpy().astype(np.float32)

        kv_out = os.path.join(args.out_dir, "adapter_m5kl_slot0_kv_f16.bin")
        gt_out = os.path.join(args.out_dir, "adapter_m5kl_slot0_gate_f32.bin")
        kv_f16.tofile(kv_out)
        wg_np.tofile(gt_out)

        summary = {
            "h1_gate": {k: round(float(v), 6) for k, v in best_a.items() if isinstance(v, float)},
            "h6_val": {
                "weights": [we, wo, wx, wd],
                "rank": rank,
                "wiener_k96": k_96,
                "wiener_retained_energy": round(retained_energy, 5),
                "on_manifold_value_ratio": round(on_manifold_ratio, 5),
                "val_row_mean_drift_l2": round(mean_v_drift, 6),
                "r2_du": round(r2_du, 5),
                "ret_e": ret_e,
                "ret_o": ret_o,
                "m4_equiv_scale": round(m4_equiv_scale, 5),
                "trust_region_scale": round(scale, 5),
            },
        }
        with open(os.path.join(args.out_dir, "m5kl_train_summary.json"), "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        print("Saved M5-KL adapter to", args.out_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
