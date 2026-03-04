# # -*- coding: utf-8 -*-
# """
# test.py (script runnable)
#
# Usage (run inside src/):
#   python test.py --ckpt ..\runs\sim_m1024\best.pt --out_dir ..\test_outputs --batch_size 64 --num_workers 0
#
# Optional:
#   --use_ema          # if ckpt has ema weights, use them
#   --topk 20          # print top-k worst samples by MSE
#   --save_n 12        # save curves + O for first N of top-k
# """
#
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# import sys
# from pathlib import Path
# import argparse
# import numpy as np
# import torch
# from torch.utils.data import DataLoader
# from tqdm import tqdm
#
# # -----------------------------
# # Make this file runnable as a script from src/
# # so that "import data/model/utils" works.
# # -----------------------------
# THIS_FILE = Path(__file__).resolve()
# SRC_DIR = THIS_FILE.parent
# if str(SRC_DIR) not in sys.path:
#     sys.path.insert(0, str(SRC_DIR))
#
# # local imports (no relative import!)
# from data import BucketDataset
# from model import build_model
# from utils import set_global_seed, pad_to_length, crop_to_length, MADNorm
#
#
# # -----------------------------
# # Metrics
# # -----------------------------
# def pearson_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
#     x = x.astype(np.float64)
#     y = y.astype(np.float64)
#     x = x - x.mean()
#     y = y - y.mean()
#     denom = (np.sqrt((x * x).sum()) * np.sqrt((y * y).sum())) + eps
#     return float((x * y).sum() / denom)
#
#
# def snr_db(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
#     pred = pred.astype(np.float64)
#     target = target.astype(np.float64)
#     num = float((target * target).sum())
#     den = float(((pred - target) ** 2).sum()) + eps
#     return float(10.0 * np.log10(num / den))
#
#
# def psnr_db(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
#     pred = pred.astype(np.float64)
#     target = target.astype(np.float64)
#     rmse = float(np.sqrt(((pred - target) ** 2).mean())) + eps
#     peak = float(np.max(np.abs(target)) + eps)
#     return float(20.0 * np.log10(peak / rmse))
#
#
# def bin_by_edges(vals: np.ndarray, edges: np.ndarray) -> np.ndarray:
#     # returns bin index in [0, len(edges)-2]
#     return np.clip(np.digitize(vals, edges) - 1, 0, len(edges) - 2)
#
#
# def summarize_group(records, key: str):
#     groups = {}
#     for r in records:
#         gid = r[key]
#         groups.setdefault(gid, []).append(r)
#
#     out = {}
#     for gid, rs in groups.items():
#         out[gid] = {
#             "n": int(len(rs)),
#             "mse": float(np.mean([x["mse"] for x in rs])),
#             "corr": float(np.mean([x["corr"] for x in rs])),
#             "snr": float(np.mean([x["snr"] for x in rs])),
#             "psnr": float(np.mean([x["psnr"] for x in rs])),
#         }
#     return out
#
#
# # -----------------------------
# # Plot/save helpers
# # -----------------------------
# def save_curve_png(path, b_real, pred, target, title=""):
#     import matplotlib.pyplot as plt
#     plt.figure()
#     plt.plot(b_real, label="b_real")
#     plt.plot(pred, label="pred")
#     plt.plot(target, label="target")
#     plt.legend()
#     plt.title(title)
#     plt.tight_layout()
#     plt.savefig(path, dpi=150)
#     plt.close()
#
#
# def save_gt_png(path, gt_image, title="O (gt_image)"):
#     import matplotlib.pyplot as plt
#     # gt_image: (1,64,64) or (64,64)
#     im = np.asarray(gt_image).squeeze()
#     plt.figure()
#     plt.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
#     plt.title(title)
#     plt.axis("off")
#     plt.tight_layout()
#     plt.savefig(path, dpi=150)
#     plt.close()
#
#
# # -----------------------------
# # Main
# # -----------------------------
# def parse_args():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--ckpt", type=str, required=True, help="path to best.pt")
#     ap.add_argument("--out_dir", type=str, default="test_outputs", help="output directory")
#     ap.add_argument("--batch_size", type=int, default=64)
#     ap.add_argument("--num_workers", type=int, default=0)
#     ap.add_argument("--topk", type=int, default=20)
#     ap.add_argument("--save_n", type=int, default=12)
#     ap.add_argument("--use_ema", action="store_true", help="use ckpt['ema'] if available")
#     return ap.parse_args()
#
#
# def main():
#     args = parse_args()
#
#     ckpt = torch.load(args.ckpt, map_location="cpu")
#     if "cfg" not in ckpt:
#         raise KeyError("Checkpoint does not contain 'cfg'. Please save cfg into best.pt.")
#     cfg = ckpt["cfg"]
#
#     # seed (for torch ops; dataset randomness may still be non-deterministic if you didn't patch RNG)
#     set_global_seed(cfg.get("seed", 2026), cfg.get("deterministic", False))
#
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     os.makedirs(args.out_dir, exist_ok=True)
#
#     # dataset/loader
#     ds = BucketDataset(cfg, split="test")
#     loader = DataLoader(
#         ds,
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=args.num_workers,
#         pin_memory=True,
#     )
#
#     # model
#     model = build_model(cfg).to(device)
#
#     # load weights (model or ema)
#     state_dict = ckpt.get("model", None)
#     if state_dict is None:
#         raise KeyError("Checkpoint does not contain 'model' state dict.")
#
#     if args.use_ema:
#         ema_sd = ckpt.get("ema", None)
#         if ema_sd is not None:
#             print("[Info] Using EMA weights from ckpt['ema'].")
#             state_dict = ema_sd
#         else:
#             print("[Warn] --use_ema was set but ckpt['ema'] is None. Falling back to ckpt['model'].")
#
#     model.load_state_dict(state_dict, strict=True)
#     model.eval()
#
#     # normalization config
#     use_mad = bool(cfg["train"].get("use_madnorm", False))
#     madnorm = MADNorm().to(device)
#
#     M_target = int(cfg["data"].get("M_target", cfg["data"]["M"]))
#
#     records = []
#     worst = []  # list of tuples (mse, global_idx, payload...)
#     global_idx = 0
#
#     # sigma/alpha bins (log10)
#     # 你可按自己训练范围调整；这里给一个通用分箱
#     sigma_edges = np.array([-6, -5, -4, -3, -2, -1, 0], dtype=np.float64)
#     alpha_edges = np.array([0, 2, 3, 3.5, 4, 4.7, 6], dtype=np.float64)
#
#     with torch.no_grad():
#         for batch in tqdm(loader, desc="Testing"):
#             # gt_image on CPU by default
#             gt_img = batch.get("gt_image", None)  # (B,1,64,64)
#
#             b_real = batch["b_real"].to(device).unsqueeze(1)   # (B,1,M)
#             b_clean = batch["b_clean"].to(device).unsqueeze(1)
#
#             # pad/crop to M_target (currently your M==M_target mostly)
#             b_real, M_orig = pad_to_length(b_real, M_target)
#             b_clean, _ = pad_to_length(b_clean, M_target)
#
#             # IMPORTANT: training target is normalized using (med,mad) of b_real if use_madnorm
#             if use_mad:
#                 x, med, mad = madnorm(b_real)
#                 target = (b_clean - med) / (mad + 1e-6)
#             else:
#                 x, target = b_real, b_clean
#
#             pred, _ = model(x)
#
#             # If you ever enable variable M: compute metrics only on M_orig
#             # pred = crop_to_length(pred, M_orig)
#             # target = crop_to_length(target, M_orig)
#             # b_real_eval = crop_to_length(b_real, M_orig)
#
#             pred_np = pred.squeeze(1).detach().cpu().numpy()       # (B,M)
#             tgt_np = target.squeeze(1).detach().cpu().numpy()      # (B,M)
#             real_np = b_real.squeeze(1).detach().cpu().numpy()     # (B,M)
#
#             # noise stats: dataset returns noise_stats = [sigma_r, log10_alpha]
#             if "noise_stats" in batch:
#                 ns = batch["noise_stats"].detach().cpu().numpy()
#                 sigma_r = ns[:, 0].astype(np.float64)
#                 log10_alpha = ns[:, 1].astype(np.float64)
#             else:
#                 # fallback if not available
#                 sigma_r = np.full((pred_np.shape[0],), np.nan, dtype=np.float64)
#                 log10_alpha = np.full((pred_np.shape[0],), np.nan, dtype=np.float64)
#
#             domain = batch.get("scatter_domain", torch.zeros((pred_np.shape[0],), dtype=torch.int64)).cpu().numpy().astype(int)
#
#             # gt images
#             if gt_img is not None:
#                 gt_np = gt_img.detach().cpu().numpy()  # (B,1,64,64)
#             else:
#                 gt_np = None
#
#             B = pred_np.shape[0]
#             for i in range(B):
#                 p = pred_np[i]
#                 t = tgt_np[i]
#                 r = real_np[i]
#
#                 mse = float(np.mean((p - t) ** 2))
#                 corrv = pearson_corr(p, t)
#                 snrv = snr_db(p, t)
#                 psnrv = psnr_db(p, t)
#
#                 rec = {
#                     "idx": int(global_idx),
#                     "scatter_domain": int(domain[i]),
#                     "sigma_r": float(sigma_r[i]) if np.isfinite(sigma_r[i]) else float("nan"),
#                     "log10_alpha": float(log10_alpha[i]) if np.isfinite(log10_alpha[i]) else float("nan"),
#                     "mse": mse,
#                     "corr": corrv,
#                     "snr": snrv,
#                     "psnr": psnrv,
#                 }
#
#                 # bins
#                 if np.isfinite(rec["sigma_r"]):
#                     rec["sigma_bin"] = int(bin_by_edges(np.array([np.log10(rec["sigma_r"] + 1e-12)]), sigma_edges)[0])
#                 else:
#                     rec["sigma_bin"] = -1
#
#                 if np.isfinite(rec["log10_alpha"]):
#                     rec["alpha_bin"] = int(bin_by_edges(np.array([rec["log10_alpha"]]), alpha_edges)[0])
#                 else:
#                     rec["alpha_bin"] = -1
#
#                 records.append(rec)
#
#                 O = gt_np[i] if gt_np is not None else None  # (1,64,64)
#                 worst.append((mse, global_idx, r.copy(), p.copy(), t.copy(), (None if O is None else O.copy()), rec))
#                 global_idx += 1
#
#     # -----------------------------
#     # Print summaries
#     # -----------------------------
#     overall = {
#         "n": int(len(records)),
#         "mse": float(np.mean([x["mse"] for x in records])),
#         "corr": float(np.mean([x["corr"] for x in records])),
#         "snr": float(np.mean([x["snr"] for x in records])),
#         "psnr": float(np.mean([x["psnr"] for x in records])),
#     }
#     print("\n=== Overall ===")
#     print(overall)
#
#     g_domain = summarize_group(records, "scatter_domain")
#     print("\n=== Group by scatter_domain ===")
#     for k in sorted(g_domain.keys()):
#         print(f"domain {k}: {g_domain[k]}")
#
#     g_sigma = summarize_group(records, "sigma_bin")
#     print("\n=== Group by sigma_r bins (log10) ===")
#     for k in sorted(g_sigma.keys()):
#         if k == -1:
#             print(f"bin -1 (unknown): {g_sigma[k]}")
#         else:
#             lo, hi = sigma_edges[k], sigma_edges[k + 1]
#             print(f"bin {k} [{lo},{hi}): {g_sigma[k]}")
#
#     g_alpha = summarize_group(records, "alpha_bin")
#     print("\n=== Group by log10(alpha) bins ===")
#     for k in sorted(g_alpha.keys()):
#         if k == -1:
#             print(f"bin -1 (unknown): {g_alpha[k]}")
#         else:
#             lo, hi = alpha_edges[k], alpha_edges[k + 1]
#             print(f"bin {k} [{lo},{hi}): {g_alpha[k]}")
#
#     # top-k worst by MSE
#     worst.sort(key=lambda x: x[0], reverse=True)
#     topk = worst[: args.topk]
#
#     print(f"\n=== Top-{args.topk} worst (by MSE) ===")
#     for rank, (mse, idx, _, _, _, _, rec) in enumerate(topk):
#         print(
#             f"{rank:02d} idx={idx} mse={mse:.3e} "
#             f"dom={rec['scatter_domain']} sigma_r={rec['sigma_r']:.3e} log10_alpha={rec['log10_alpha']:.3f} "
#             f"snr={rec['snr']:.2f} corr={rec['corr']:.4f}"
#         )
#
#     # -----------------------------
#     # Save curves + O images for first save_n of topk
#     # -----------------------------
#     curves_dir = os.path.join(args.out_dir, "curves_topk")
#     os.makedirs(curves_dir, exist_ok=True)
#
#     gt_dir = os.path.join(args.out_dir, "O_gt_topk")
#     os.makedirs(gt_dir, exist_ok=True)
#
#     npy_dir = os.path.join(args.out_dir, "npy_topk")
#     os.makedirs(npy_dir, exist_ok=True)
#
#     n_save = min(args.save_n, len(topk))
#     for rank in range(n_save):
#         mse, idx, b_real, pred, target, O, rec = topk[rank]
#         base = f"worst_{rank:02d}_idx{idx}_dom{rec['scatter_domain']}_mse{mse:.3e}"
#
#         # save curve plot
#         curve_png = os.path.join(curves_dir, base + "_curve.png")
#         save_curve_png(
#             curve_png,
#             b_real=b_real,
#             pred=pred,
#             target=target,
#             title=f"{base} | snr={rec['snr']:.2f} corr={rec['corr']:.4f}",
#         )
#
#         # save O (gt_image)
#         if O is not None:
#             gt_png = os.path.join(gt_dir, base + "_O.png")
#             save_gt_png(gt_png, O, title=f"O (gt) | {base}")
#
#         # save npy bundle (for later recon scripts)
#         bundle_path = os.path.join(npy_dir, base + ".npy")
#         np.save(
#             bundle_path,
#             {"b_real": b_real, "pred": pred, "target": target, "O": O, "meta": rec},
#             allow_pickle=True,
#         )
#
#     print(f"\nSaved top-k curves to: {curves_dir}")
#     print(f"Saved top-k O(gt_image) to: {gt_dir}")
#     print(f"Saved top-k bundles to: {npy_dir}")
#
#     # Extra note about normalization domain
#     if use_mad:
#         print("\n[Note] cfg.train.use_madnorm=True")
#         print("       pred/target are in MAD-normalized domain (normalized using b_real's median/MAD).")
#         print("       If you want to reconstruct physical-domain images from pred/target, you must inverse MADNorm first.")
#     else:
#         print("\n[Note] cfg.train.use_madnorm=False: pred/target are in physical bucket domain.")
#
#
# if __name__ == "__main__":
#     main()






# src/test.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import BucketDataset
from .model import build_model
from .utils import set_global_seed, pad_to_length, crop_to_length, MADNorm

def pearson_corr(x, y, eps=1e-12):
    # x,y: (M,)
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.sqrt((x*x).sum()) * np.sqrt((y*y).sum())) + eps
    return float((x*y).sum() / denom)

def snr_db(pred, target, eps=1e-12):
    num = float((target * target).sum())
    den = float(((pred - target) ** 2).sum()) + eps
    return 10.0 * np.log10(num / den)

def psnr_db(pred, target, eps=1e-12):
    rmse = float(np.sqrt(((pred - target) ** 2).mean())) + eps
    peak = float(np.max(np.abs(target)) + eps)
    return 20.0 * np.log10(peak / rmse)

def bin_by_edges(vals, edges):
    # returns bin index in [0, len(edges)-2]
    return np.clip(np.digitize(vals, edges) - 1, 0, len(edges) - 2)

def summarize_group(records, key):
    # records: list of dict
    groups = {}
    for r in records:
        gid = r[key]
        groups.setdefault(gid, []).append(r)
    out = {}
    for gid, rs in groups.items():
        out[gid] = {
            "n": len(rs),
            "snr": float(np.mean([x["snr"] for x in rs])),
            "psnr": float(np.mean([x["psnr"] for x in rs])),
            "corr": float(np.mean([x["corr"] for x in rs])),
            "mse": float(np.mean([x["mse"] for x in rs])),
        }
    return out

def save_curve_png(path, b_real, pred, b_clean, title=""):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(b_real, label="b_real")
    plt.plot(pred, label="pred")
    plt.plot(b_clean, label="b_clean")
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=False, default="")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="test_outputs")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--save_n", type=int, default=12)
    ap.add_argument("--use_ema", action="store_true", help="use ckpt['ema'] if available (recommended when training used EMA)")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["cfg"]
    if args.config:
        # 若你希望用外部 config 覆盖，可以自行实现 merge；这里默认用 ckpt 内 cfg
        pass

    set_global_seed(cfg["seed"], cfg.get("deterministic", False))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.out_dir, exist_ok=True)

    ds = BucketDataset(cfg, split="test")
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(cfg).to(device)
    state_dict = ckpt.get("model")
    if args.use_ema and ckpt.get("ema") is not None:
        state_dict = ckpt["ema"]
        print("[Info] Using EMA weights from ckpt['ema'].")
    elif args.use_ema:
        print("[Warn] --use_ema set but ckpt['ema'] is None. Using ckpt['model'].")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    use_mad = cfg["train"]["use_madnorm"]
    madnorm = MADNorm().to(device)

    M_target = int(cfg["data"]["M_target"])

    records = []
    worst = []  # store (mse, global_index, payload)

    global_idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            b_real = batch["b_real"].to(device).unsqueeze(1)   # (B,1,M)
            b_clean = batch["b_clean"].to(device).unsqueeze(1)

            b_real, M_orig = pad_to_length(b_real, M_target)
            b_clean, _ = pad_to_length(b_clean, M_target)

            if use_mad:
                x, med, mad = madnorm(b_real)
                y = (b_clean - med) / (mad + 1e-6)
            else:
                x, y = b_real, b_clean

            pred, _ = model(x)

            # 若未来 M 可变：只在原始长度统计
            # pred = crop_to_length(pred, M_orig)
            # y    = crop_to_length(y, M_orig)
            # b_real_eval  = crop_to_length(b_real, M_orig)
            pred_np = pred.squeeze(1).detach().cpu().numpy()
            y_np = y.squeeze(1).detach().cpu().numpy()
            b_real_np = b_real.squeeze(1).detach().cpu().numpy()

            domain = batch["scatter_domain"].cpu().numpy().astype(int)
            sigma_r = batch.get("sigma_r", batch["noise_stats"][:, 0]).cpu().numpy()
            log10_alpha = batch.get("log10_alpha", batch["noise_stats"][:, 1]).cpu().numpy()
            psf_ids = batch.get("psf_id", None)  # ✅必须在循环前取
            psf_params = batch.get("psf_params", None)  # ✅可选

            B = pred_np.shape[0]
            for i in range(B):
                p = pred_np[i]
                t = y_np[i]
                r = b_real_np[i]

                mse = float(np.mean((p - t) ** 2))
                rec = {
                    "idx": global_idx,
                    "scatter_domain": int(domain[i]),
                    "psf_id": psf_ids[i] if psf_ids is not None else str(domain[i]),  # ✅新增
                    "sigma_r": float(sigma_r[i]),
                    "log10_alpha": float(log10_alpha[i]),
                    "mse": mse,
                    "snr": snr_db(p, t),
                    "psnr": psnr_db(p, t),
                    "corr": pearson_corr(p, t),
                }

                # 可选：保存 psf_params（如果 Dataset 返回了它）
                if psf_params is not None:
                    pp = psf_params[i].cpu().numpy()
                    rec["psf_ksize"] = float(pp[0])
                    rec["psf_sigma_c"] = float(pp[1])
                    rec["psf_mu"] = float(pp[2])
                    rec["psf_log10_sigma2"] = float(pp[3])

                had_idx = batch["hadamard_idx"][i].cpu().numpy().astype(int)
                rec["hadamard_idx"] = had_idx.tolist()

                records.append(rec)
                worst.append((mse, global_idx, r.copy(), p.copy(), t.copy(), rec))
                global_idx += 1

    # overall
    overall = {
        "n": len(records),
        "snr": float(np.mean([x["snr"] for x in records])),
        "psnr": float(np.mean([x["psnr"] for x in records])),
        "corr": float(np.mean([x["corr"] for x in records])),
        "mse": float(np.mean([x["mse"] for x in records])),
    }
    print("\n=== Overall ===")
    print(overall)

    # group by scatter_domain
    g_domain = summarize_group(records, "scatter_domain")
    print("\n=== Group by scatter_domain ===")
    for k in sorted(g_domain.keys()):
        print(k, g_domain[k])

    # group by psf_id (strict OOD analysis)
    g_psf = summarize_group(records, "psf_id")
    print("\n=== Group by psf_id (PSF OOD) ===")
    items = sorted(g_psf.items(), key=lambda kv: kv[1]["mse"], reverse=True)
    for pid, s in items[:20]:  # 只打印最差 20 个，避免太长
        print(pid, s)

    # bin by sigma_r (log10 bins)
    log_sigma = np.log10(np.array([x["sigma_r"] + 1e-12 for x in records], dtype=np.float64))
    sigma_edges = np.array([-6, -5, -4, -3, -2, -1, 0], dtype=np.float64)  # 你可按 range 调整
    sigma_bins = bin_by_edges(log_sigma, sigma_edges)
    for i, r in enumerate(records):
        r["sigma_bin"] = int(sigma_bins[i])
    g_sigma = summarize_group(records, "sigma_bin")
    print("\n=== Group by sigma_r bins (log10) ===")
    for k in sorted(g_sigma.keys()):
        lo, hi = sigma_edges[k], sigma_edges[k+1]
        print(f"bin{k} [{lo},{hi}):", g_sigma[k])

    # bin by log10_alpha
    loga = np.array([x["log10_alpha"] for x in records], dtype=np.float64)
    alpha_edges = np.array([0, 2, 3, 3.5, 4, 4.7, 6], dtype=np.float64)  # 你可按训练范围调整
    alpha_bins = bin_by_edges(loga, alpha_edges)
    for i, r in enumerate(records):
        r["alpha_bin"] = int(alpha_bins[i])
    g_alpha = summarize_group(records, "alpha_bin")
    print("\n=== Group by log10(alpha) bins ===")
    for k in sorted(g_alpha.keys()):
        lo, hi = alpha_edges[k], alpha_edges[k+1]
        print(f"bin{k} [{lo},{hi}):", g_alpha[k])

    # top-k worst
    worst.sort(key=lambda x: x[0], reverse=True)
    topk = worst[: args.topk]
    print(f"\n=== Top-{args.topk} worst (by MSE) ===")
    for rank, (mse, idx, _, _, _, rec) in enumerate(topk):
        print(rank, "idx=", idx, "mse=", mse, "domain=", rec["scatter_domain"],
              "sigma_r=", rec["sigma_r"], "log10_alpha=", rec["log10_alpha"],
              "snr=", rec["snr"], "corr=", rec["corr"])

    # save curves
    save_dir = os.path.join(args.out_dir, "curves")
    os.makedirs(save_dir, exist_ok=True)

    # 保存最差若干 + 随机若干
    to_save = topk[: min(args.save_n, len(topk))]
    for rank, (mse, idx, b_real, pred, b_clean, rec) in enumerate(to_save):
        npy_path = os.path.join(save_dir, f"worst_{rank:02d}_idx{idx}.npy")
        png_path = os.path.join(save_dir, f"worst_{rank:02d}_idx{idx}.png")
        np.save(npy_path, {"b_real": b_real, "pred": pred, "b_clean": b_clean, "meta": rec}, allow_pickle=True)
        save_curve_png(png_path, b_real, pred, b_clean,
                       title=f"idx={idx} mse={mse:.3e} dom={rec['scatter_domain']}")

    print(f"\nSaved curves to: {save_dir}")

if __name__ == "__main__":
    main()
