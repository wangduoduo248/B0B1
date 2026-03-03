import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch

# ---------- make imports work ----------
THIS_DIR = Path(__file__).resolve().parent              # E:\B0B1\data
DATASETS_DIR = THIS_DIR / "datasets"                   # E:\B0B1\data\datasets
sys.path.insert(0, str(DATASETS_DIR))

from datasets_loader import get_dataset_and_loaders


# --------------------------
# Noise presets (paper-friendly)
# --------------------------
NOISE_PRESETS = {
    "clean": {
        "sigma_g": 0.0,
        "b0": 0.0,
        "b_drift_std": 0.0,
        "alpha": 0.0,          # 0 disables Poisson
        "sigma_r": 0.0,
        "quant_bits": 0,
    },
    "noisy_low": {
        "sigma_g": 0.005,
        "b0": 0.0,             # keep very small; you can set e.g. 1e-4 later
        "b_drift_std": 0.0,
        "alpha": 5e4,
        "sigma_r": 0.0,        # "very small" -> start with 0; tune to e.g. 1e-4 * mean(B)
        "quant_bits": 0,
    },
    "noisy_mid": {
        "sigma_g": 0.01,
        "b0": 0.0,
        "b_drift_std": 0.0,
        "alpha": 1e4,
        "sigma_r": 0.0,        # "medium" -> tune later if you need
        "quant_bits": 0,
    },
    "noisy_high": {
        "sigma_g": 0.02,
        "b0": 0.0,
        "b_drift_std": 0.0,
        "alpha": 2e3,
        "sigma_r": 0.0,        # "larger" -> tune later if you need
        "quant_bits": 0,
    }
}


def _apply_noise(
    Bp: np.ndarray, Bm: np.ndarray,
    rng: np.random.Generator,
    sigma_g: float,
    b0: float,
    b_drift_std: float,
    alpha: float,
    sigma_r: float,
    quant_bits: int
):
    """
    Measurement noise model:
      gain drift per frame (per k),
      background + optional drift (per k),
      Poisson shot noise (counts),
      Gaussian read noise,
      optional quantization.
    """
    B, K = Bp.shape

    # 1) gain drift per frame (same for all samples in a frame)
    if sigma_g > 0:
        g_plus = rng.normal(1.0, sigma_g, size=(K,)).astype(np.float32)
        g_minus = rng.normal(1.0, sigma_g, size=(K,)).astype(np.float32)
        Bp *= g_plus[None, :]
        Bm *= g_minus[None, :]

    # 2) background + drift
    if b0 != 0.0 or b_drift_std != 0.0:
        if b_drift_std > 0:
            drift_plus = rng.normal(0.0, b_drift_std, size=(K,)).astype(np.float32)
            drift_minus = rng.normal(0.0, b_drift_std, size=(K,)).astype(np.float32)
        else:
            drift_plus = 0.0
            drift_minus = 0.0
        Bp += (b0 + drift_plus)[None, :]
        Bm += (b0 + drift_minus)[None, :]

    # 3) shot noise (Poisson)
    if alpha and alpha > 0:
        lam_p = np.clip(Bp * alpha, 0.0, None)
        lam_m = np.clip(Bm * alpha, 0.0, None)
        Cp = rng.poisson(lam=lam_p).astype(np.float32)
        Cm = rng.poisson(lam=lam_m).astype(np.float32)
        Bp = Cp / alpha
        Bm = Cm / alpha

    # 4) read noise
    if sigma_r > 0:
        Bp += rng.normal(0.0, sigma_r, size= Bp.shape).astype(np.float32)
        Bm += rng.normal(0.0, sigma_r, size= Bm.shape).astype(np.float32)

    # 5) quantization
    if quant_bits and quant_bits > 0:
        maxv = float(max(Bp.max(), Bm.max(), 1e-12))
        levels = (2 ** quant_bits) - 1
        Bp = np.round(np.clip(Bp, 0.0, maxv) / maxv * levels) / levels * maxv
        Bm = np.round(np.clip(Bm, 0.0, maxv) / maxv * levels) / levels * maxv

    return Bp.astype(np.float32), Bm.astype(np.float32)


def _compute_bucket_batch(O: np.ndarray, S_plus_flat: np.ndarray, S_minus_flat: np.ndarray):
    """
    O: (B,64,64) float32 in [0,1]
    S_*_flat: (K,4096) float32
    return Bp,Bm: (B,K)
    """
    B = O.shape[0]
    O_flat = O.reshape(B, -1).astype(np.float32)
    Bp = O_flat @ S_plus_flat.T
    Bm = O_flat @ S_minus_flat.T
    return Bp.astype(np.float32), Bm.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--dataset", required=True, choices=["mnist", "cifar10", "cifar100", "tiny"])
    ap.add_argument("--data_root", default=r"E:\B0B1\data\datasets")

    ap.add_argument("--illum_npz", required=True)
    ap.add_argument("--K", type=int, required=True, choices=[1024, 2048, 4095])
    ap.add_argument("--scatter_tag", type=str, required=True, choices=["weak", "medium", "strong"])

    ap.add_argument("--noise", type=str, default="clean",
                    choices=["clean", "noisy_low", "noisy_mid", "noisy_high"])
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)

    ap.add_argument("--eta", type=float, default=1.0, help="Global illumination scale.")

    # output control
    ap.add_argument("--save_pair", action="store_true",
                    help="If set, save B_plus and B_minus. Otherwise only save B_diff.")
    ap.add_argument("--out_root", default=r"E:\B0B1\data\bucket_out")

    ap.add_argument("--shard_size", type=int, default=2000)

    args = ap.parse_args()

    # --------- load illumination ----------
    illum = np.load(args.illum_npz, allow_pickle=False)
    S_plus = illum["S_plus"]
    S_minus = illum["S_minus"]
    K_total = S_plus.shape[0]
    K_use = min(args.K, K_total)

    # numerical safety: clip tiny negatives from FFT
    S_plus = np.clip(S_plus[:K_use], 0.0, None).astype(np.float32) * float(args.eta)
    S_minus = np.clip(S_minus[:K_use], 0.0, None).astype(np.float32) * float(args.eta)

    S_plus_flat = S_plus.reshape(K_use, -1)
    S_minus_flat = S_minus.reshape(K_use, -1)

    # --------- dataset loader (train) ----------
    splits, loaders = get_dataset_and_loaders(
        args.dataset,
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed
    )
    train_loader = loaders["train"]
    n_train = len(splits.train)

    # --------- noise params ----------
    noise_cfg = NOISE_PRESETS[args.noise].copy()

    rng = np.random.default_rng(args.seed)

    # --------- output directory ----------
    out_dir = Path(args.out_root) / args.dataset / f"K{K_use}" / args.scatter_tag / args.noise
    out_dir.mkdir(parents=True, exist_ok=True)

    # --------- meta record ----------
    meta = {
        "created_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "data_root": args.data_root,
        "illum_npz": args.illum_npz,
        "scatter_tag": args.scatter_tag,
        "K_use": K_use,
        "eta": float(args.eta),
        "save_pair": bool(args.save_pair),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "shard_size": int(args.shard_size),
        "noise_name": args.noise,
        "noise_params": noise_cfg,
        "notes": [
            "O is grayscale 1x64x64 in [0,1] from datasets_loader.py",
            "Bucket model: B = sum(O * S) per pattern; B_diff = B_plus - B_minus",
            "S_plus/S_minus are clipped to remove tiny FFT negatives",
        ],
        "np_versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
        }
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # --------- shard buffers ----------
    shard_size = int(args.shard_size)
    buf = {"Bd": [], "y": []}
    if args.save_pair:
        buf["Bp"] = []
        buf["Bm"] = []

    shard_id = 0
    total_written = 0

    def flush():
        nonlocal shard_id, total_written
        if len(buf["Bd"]) == 0:
            return
        Bd = np.concatenate(buf["Bd"], axis=0)
        y = np.concatenate(buf["y"], axis=0)

        save_dict = {"B_diff": Bd, "y": y}
        if args.save_pair:
            save_dict["B_plus"] = np.concatenate(buf["Bp"], axis=0)
            save_dict["B_minus"] = np.concatenate(buf["Bm"], axis=0)

        out_path = out_dir / f"{args.dataset}_K{K_use}_{args.scatter_tag}_{args.noise}_shard{shard_id:04d}.npz"
        np.savez_compressed(out_path, **save_dict)

        total_written += Bd.shape[0]
        print(f"[SAVE] {out_path.name}  samples={Bd.shape[0]}  total={total_written}/{n_train}")

        shard_id += 1
        for k in buf.keys():
            buf[k].clear()

    print(f"[INFO] Start: dataset={args.dataset}, K={K_use}, scatter={args.scatter_tag}, noise={args.noise}, save_pair={args.save_pair}")
    print(f"[INFO] illum={args.illum_npz}")
    print(f"[INFO] out_dir={out_dir}")

    for x, y in train_loader:
        # x: (B,1,64,64) -> (B,64,64)
        O = x.squeeze(1).cpu().numpy().astype(np.float32)
        y = y.cpu().numpy().astype(np.int64)

        Bp, Bm = _compute_bucket_batch(O, S_plus_flat, S_minus_flat)

        if args.noise != "clean":
            Bp, Bm = _apply_noise(
                Bp, Bm, rng=rng,
                sigma_g=float(noise_cfg["sigma_g"]),
                b0=float(noise_cfg["b0"]),
                b_drift_std=float(noise_cfg["b_drift_std"]),
                alpha=float(noise_cfg["alpha"]),
                sigma_r=float(noise_cfg["sigma_r"]),
                quant_bits=int(noise_cfg["quant_bits"]),
            )

        Bd = (Bp - Bm).astype(np.float32)

        buf["Bd"].append(Bd)
        buf["y"].append(y)
        if args.save_pair:
            buf["Bp"].append(Bp)
            buf["Bm"].append(Bm)

        cur = sum(arr.shape[0] for arr in buf["Bd"])
        if cur >= shard_size:
            flush()

    flush()
    print("[DONE] Bucket signals generated.")
    print(f"[DONE] Output: {out_dir}")


if __name__ == "__main__":
    main()
