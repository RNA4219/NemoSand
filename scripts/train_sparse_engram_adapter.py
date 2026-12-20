#!/usr/bin/env python3
"""Train M4-Sparse cross-model Engram adapter (high-margin sentinel gate + readout-weighted 80k lexical anchor).

Requires optional dependencies: pip install -e ".[train]"
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import numpy as np
import torch
import torch.nn.functional as F

DS_EMBD, DS_HC = 5120, 4
NC_EMBD, NC_HC = 3072, 3
ROW_DIM = 6144
EPS = 1e-6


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


def align_splits(
    ds_s: dict[str, dict[str, np.ndarray]],
    rows_s: dict[str, dict[str, np.ndarray | None]],
    mx_s: dict[str, dict[str, np.ndarray | None]],
) -> dict[str, np.ndarray]:
    xd, ld, dd, gd, xm, lm, rr = [], [], [], [], [], [], []
    for sid in sorted(mx_s.keys()):
        if sid not in ds_s or sid not in rows_s:
            continue
        ds, rw, mx = ds_s[sid], rows_s[sid], mx_s[sid]
        bmap = {int(be): j for j, be in enumerate(ds["bends"]) if be != 0xFFFFFFFF}
        idn, idd = [], []
        assert mx["bends"] is not None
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
        assert mx["x0"] is not None and mx["lo0"] is not None and rw["r0"] is not None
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
    ap = argparse.ArgumentParser(description="Train M4-Sparse cross-model Engram adapter")
    ap.add_argument("--data-dir", required=True, help="Directory with aligned teacher/student activation .bin files")
    ap.add_argument("--asset-dir", required=True, help="Directory with extracted donor Engram weights & shared vocab")
    ap.add_argument("--out-dir", required=True, help="Output directory for folded adapter .bin files")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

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
    g_tr_t = torch.from_numpy(tr["g_ds"]).to(device, torch.float32).mean(1)
    q90_g = float(torch.quantile(g_tr_t, 0.90).item())
    q75_g = float(torch.quantile(g_tr_t, 0.75).item())

    w_kv_ds = np.load(os.path.join(args.asset_dir, "ds41_blk1_engram_kv_f16.npy")).astype(np.float32)
    w_k_ds = torch.from_numpy(w_kv_ds[: DS_HC * DS_EMBD]).to(device)
    w_v_ds = torch.from_numpy(w_kv_ds[DS_HC * DS_EMBD :]).to(device)

    x2_tr_n = rms_norm(x_mx_tr[:, 2, :])
    x2_va_n = rms_norm(x_mx_va[:, 2, :])
    with torch.no_grad():
        k_ds_tr = (rows_tr @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)
        k_ds_va = (rows_va @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)

    torch.manual_seed(4040)
    q_k = torch.nn.Parameter(torch.empty(NC_EMBD, DS_EMBD, device=device))
    torch.nn.init.orthogonal_(q_k)
    s_k = torch.nn.Parameter(torch.full((DS_HC,), 1.0 / DS_HC, device=device) + 0.05 * torch.randn(DS_HC, device=device))
    w_g = torch.nn.Parameter(torch.full((NC_EMBD,), 0.8, device=device))

    opt = torch.optim.AdamW([q_k, s_k, w_g], lr=5e-3, weight_decay=3e-2)
    n_tr, bs, epochs = rows_tr.shape[0], 512, 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n_tr + bs - 1) // bs))

    def fwd_k2(kd: torch.Tensor) -> torch.Tensor:
        return rms_norm(torch.einsum("j,bjd->bd", s_k, kd) @ q_k.T)

    best_sel = -1e9
    best_a: dict[str, object] = {}
    for ep in range(epochs):
        perm_b = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm_b[i : i + bs]
            b_len = len(idx)
            if b_len < 128:
                continue
            x2, kd, gt = x2_tr_n[idx], k_ds_tr[idx], g_tr_t[idx]
            k2 = fwd_k2(kd)
            xq = x2 * w_g.unsqueeze(0)
            sim = (xq / (NC_EMBD**0.5)) @ k2.T
            dp = (xq * k2).sum(-1) / (NC_EMBD**0.5)
            shift = int(torch.randint(1, b_len, (1,), device=device).item())
            dn = (xq * torch.roll(k2, shifts=shift, dims=0)).sum(-1) / (NC_EMBD**0.5)
            labels = torch.arange(b_len, device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
            loss_neg = 3.0 * F.relu(dn - (-11.5)).pow(2).mean()
            tgt = -9.5 + 9.0 * (gt / max(q90_g, 0.04)).clamp(0.0, 1.0)
            act = (gt > q75_g).float()
            loss_pos = ((0.5 + 2.0 * act) * F.smooth_l1_loss(dp, tgt, reduction="none", beta=2.0)).mean()
            loss_m = ((0.5 + 2.5 * act) * F.relu(9.0 - (dp - dn))).mean()
            loss = 2.5 * loss_nce + loss_neg + loss_pos + loss_m
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q_k, s_k, w_g], 2.0)
            opt.step()
            sched.step()

        if (ep + 1) % 15 == 0 or ep == epochs - 1:
            with torch.no_grad():
                kv = fwd_k2(k_ds_va)
                kvs = torch.roll(kv, shifts=len(kv) // 2 + 17, dims=0)
                gt_v = engram_gate((x2_va_n * kv * w_g.unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))
                gs_v = engram_gate((x2_va_n * kvs * w_g.unsqueeze(0)).sum(-1) / (NC_EMBD**0.5))
                at05_t = float((gt_v > 0.05).float().mean().item())
                at05_s = float((gs_v > 0.05).float().mean().item())
                sel = (at05_t - 3.0 * at05_s) + 2.0 * (gt_v.mean().item() / max(gs_v.mean().item(), 1e-6))
                if sel > best_sel:
                    best_sel = sel
                    best_a = {
                        "Q_K": q_k.detach().clone(),
                        "S_K": s_k.detach().clone(),
                        "w_g": w_g.detach().clone(),
                        "g_t": float(gt_v.mean()),
                        "g_s": float(gs_v.mean()),
                        "act05_t": at05_t,
                        "act05_s": at05_s,
                    }

    with torch.no_grad():
        wk4 = w_k_ds.reshape(DS_HC, DS_EMBD, ROW_DIM)
        wkm = torch.einsum("j,jdr->dr", best_a["S_K"], wk4)
        wk_single = best_a["Q_K"] @ wkm
        wk_full = wk_single.unsqueeze(0).expand(NC_HC, -1, -1).reshape(NC_HC * NC_EMBD, ROW_DIM)
        wg_full = best_a["w_g"].unsqueeze(0).expand(NC_HC, -1).contiguous()

        x_ds_tr_n = rms_norm(x_ds_tr.mean(1))
        x_ds_va_n = rms_norm(x_ds_va.mean(1))
        du_ds_tr_n = rms_norm((lo_ds_tr - x_ds_tr).mean(1))
        du_ds_va_n = rms_norm((lo_ds_va - x_ds_va).mean(1))
        du_mx2_tr_n = rms_norm(lo_mx_tr[:, 2, :] - x_mx_tr[:, 2, :])
        du_mx2_va_n = rms_norm(lo_mx_va[:, 2, :] - x_mx_va[:, 2, :])

        xtx_e = (ds_emb_tr.T @ ds_emb_tr) / ds_emb_tr.shape[0]
        xty_e = (ds_emb_tr.T @ nc_emb_tr) / ds_emb_tr.shape[0]
        xtx_o = (ds_out_tr.T @ ds_out_tr) / ds_out_tr.shape[0]
        xty_o = (ds_out_tr.T @ nc_out_tr) / ds_out_tr.shape[0]
        xtx_x = (x_ds_tr_n.T @ x_ds_tr_n) / x_ds_tr_n.shape[0]
        xty_x = (x_ds_tr_n.T @ x2_tr_n) / x_ds_tr_n.shape[0]
        xtx_d = (du_ds_tr_n.T @ du_ds_tr_n) / du_ds_tr_n.shape[0]
        xty_d = (du_ds_tr_n.T @ du_mx2_tr_n) / du_ds_tr_n.shape[0]
        eye = torch.eye(DS_EMBD, device=device)

        we, wo, wx, wd, lam = 0.10, 0.50, 0.10, 0.30, 1e-4
        w_align = torch.linalg.solve(
            we * xtx_e + wo * xtx_o + wx * xtx_x + wd * xtx_d + lam * eye,
            we * xty_e + wo * xty_o + wx * xty_x + wd * xty_d,
        )
        ret_e = topk_retrieval(ds_emb_va[:2048] @ w_align, nc_emb_va[:2048], (1, 5))
        ret_o = topk_retrieval(ds_out_va[:2048] @ w_align, nc_out_va[:2048], (1, 5))
        r2_du = 1.0 - (du_ds_va_n @ w_align - du_mx2_va_n).pow(2).sum().item() / du_mx2_va_n.pow(2).sum().item()

        target_rms = float((lo_mx_tr[:, 2, :] - x_mx_tr[:, 2, :]).pow(2).mean().sqrt().item())
        v_va_rms = float(((rows_va @ w_v_ds.T) @ w_align).pow(2).mean().sqrt().item())
        scale = target_rms / max(v_va_rms, 1e-6)
        w_v_n = (w_align.T @ w_v_ds) * scale
        kv_f16 = torch.cat([wk_full, w_v_n], dim=0).cpu().numpy().astype(np.float16)
        wg_np = wg_full.cpu().numpy().astype(np.float32)

        kv_f16.tofile(os.path.join(args.out_dir, "adapter_m4mx_slot0_kv_f16.bin"))
        wg_np.tofile(os.path.join(args.out_dir, "adapter_m4mx_slot0_gate_f32.bin"))
        with open(os.path.join(args.out_dir, "m4mx_train_summary.json"), "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "h1_gate": {k: v for k, v in best_a.items() if isinstance(v, float)},
                    "h2_val": {"w": [we, wo, wx, wd], "lam": lam, "r2_du": r2_du, "ret_e": ret_e, "ret_o": ret_o},
                    "scale": scale,
                },
                sf,
                indent=2,
            )


if __name__ == "__main__":
    main()
