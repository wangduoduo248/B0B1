"""
你现在 scatter_illumination.py 是“选一个 psf_npz → 算一个 scattered_illumination_symm.npz”。
要做范围采样，你只需要写一个新的脚本，比如 generate_scatter_bank.py，完成：

循环采样 N 次参数

调 generate_cgrf_psf() 生成 psf

载入 hadamard64_diff_patterns.npz（4095 行）

计算 S_plus/S_minus（4095 行）

存成 scattered_illumination_symm_{id}.npz

同时把每个文件的参数记录到一个 scatter_bank_meta.csv/json

这样训练时就只需要读这些 npz 文件，不用在线卷积，速度也快。
"""


import os
import json
import csv
import argparse
from pathlib import Path
import numpy as np

# ============================================================
# Utilities: FFT conv + CGRF PSF + scattering ("symm reflect", "same")
# ============================================================

def gaussian_kernel_2d(ksize: int, sigma_c: float, normalize_sum: bool = True) -> np.ndarray:
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd.")
    if sigma_c <= 0:
        raise ValueError("sigma_c must be > 0.")
    r = ksize // 2
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    g = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_c**2)).astype(np.float64)
    if normalize_sum:
        g = g / (g.sum() + 1e-12)
    return g

def conv2_same_fft(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """2D convolution with output same size as input a, via FFT (full -> crop center)."""
    H, W = a.shape
    kh, kw = k.shape
    outH = H + kh - 1
    outW = W + kw - 1
    A = np.fft.fft2(a, s=(outH, outW))
    K = np.fft.fft2(k, s=(outH, outW))
    full = np.fft.ifft2(A * K).real
    start_y = (kh - 1) // 2
    start_x = (kw - 1) // 2
    return full[start_y:start_y + H, start_x:start_x + W]

def generate_cgrf_psf(mu: float, sigma2: float, ksize: int, sigma_c: float,
                      seed: int | None = None, return_debug: bool = False):
    """
    Strict pipeline:
      w ~ N(0,1)
      z = w ⊗ g_{sigma_c} (same)
      h0 = mu + alpha*z, alpha calibrated so Var(h0)=sigma2
      h1 = max(h0,0)
      h = h1/sum(h1)
    """
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd.")
    if sigma2 < 0:
        raise ValueError("sigma2 must be >= 0.")
    if sigma_c <= 0:
        raise ValueError("sigma_c must be > 0.")

    rng = np.random.default_rng(seed)
    w = rng.standard_normal((ksize, ksize)).astype(np.float64)
    g = gaussian_kernel_2d(ksize=ksize, sigma_c=sigma_c, normalize_sum=True)
    z = conv2_same_fft(w, g)

    z_std = float(z.std())
    if sigma2 == 0.0:
        alpha = 0.0
    else:
        alpha = np.sqrt(sigma2) / (z_std + 1e-12)

    h0 = mu + alpha * z
    h1 = np.maximum(h0, 0.0)
    s = float(h1.sum())
    if s <= 1e-18:
        h1 = h1 + 1e-12
        s = float(h1.sum())
    h = h1 / s

    if not return_debug:
        return h

    debug = {
        "alpha": float(alpha),
        "stats": {
            "z_mean": float(z.mean()),
            "z_var": float(z.var()),
            "h0_mean": float(h0.mean()),
            "h0_var": float(h0.var()),
            "zero_ratio_h1": float(np.mean(h1 <= 0.0)),
            "h_sum": float(h.sum()),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
        }
    }
    return h, debug

def conv2_full_fft(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full convolution using FFT."""
    Ha, Wa = a.shape
    Hb, Wb = b.shape
    outH = Ha + Hb - 1
    outW = Wa + Wb - 1
    A = np.fft.fft2(a, s=(outH, outW))
    B = np.fft.fft2(b, s=(outH, outW))
    full = np.fft.ifft2(A * B).real
    return full

def apply_scattering_symm(pattern: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """
    Convolution with symmetric (reflect) boundary, output "same" size as pattern.
    """
    pattern = pattern.astype(np.float64)
    psf = psf.astype(np.float64)

    kh, kw = psf.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("PSF size should be odd.")

    pad_y = kh // 2
    pad_x = kw // 2

    padded = np.pad(pattern, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
    full = conv2_full_fft(padded, psf)

    start_y = kh - 1
    start_x = kw - 1
    Hpad, Wpad = padded.shape
    out = full[start_y:start_y + Hpad, start_x:start_x + Wpad]

    H, W = pattern.shape
    out_same = out[pad_y:pad_y + H, pad_x:pad_x + W]
    return out_same

def compute_scattered_illumination(patterns_plus: np.ndarray,
                                  patterns_minus: np.ndarray,
                                  psf: np.ndarray,
                                  max_patterns: int | None = None,
                                  verbose: bool = True):
    K, H, W = patterns_plus.shape
    assert patterns_minus.shape == (K, H, W)

    K_use = K if max_patterns is None else min(K, int(max_patterns))

    S_plus = np.zeros((K_use, H, W), dtype=np.float32)
    S_minus = np.zeros((K_use, H, W), dtype=np.float32)

    it = range(K_use)
    if verbose:
        # simple progress
        print(f"  [Scatter] computing {K_use} patterns ...")

    for k in it:
        S_plus[k] = apply_scattering_symm(patterns_plus[k], psf).astype(np.float32)
        S_minus[k] = apply_scattering_symm(patterns_minus[k], psf).astype(np.float32)

        if verbose and (k + 1) % 256 == 0:
            print(f"    done {k+1}/{K_use}")

    return S_plus, S_minus


# ============================================================
# Parameter sampling (3 tiers, mu biased to 0)
# ============================================================

TIERS = {
    "weak":   {"ksize": 9,  "sigma_c_range": (0.7, 1.4), "sigma2_range": (0.03, 0.15), "mu_max": 0.6},
    "medium": {"ksize": 15, "sigma_c_range": (1.8, 3.2), "sigma2_range": (0.12, 0.60), "mu_max": 1.2},
    "strong": {"ksize": 21, "sigma_c_range": (3.0, 5.0), "sigma2_range": (0.40, 1.30), "mu_max": 2.0},
}

def split_counts(total: int, n_groups: int = 3):
    """Even split; earlier groups get +1 if remainder."""
    base = total // n_groups
    rem = total % n_groups
    out = [base + (1 if i < rem else 0) for i in range(n_groups)]
    return out

def sample_psf_params(rng: np.random.Generator, tier_name: str,
                      mu_beta_a: float, mu_beta_b: float):
    t = TIERS[tier_name]
    ksize = t["ksize"]
    sigma_c = float(rng.uniform(*t["sigma_c_range"]))
    sigma2 = float(rng.uniform(*t["sigma2_range"]))
    # mu biased to 0 using Beta(a,b) in [0,1] then scale to [0, mu_max]
    mu = float(t["mu_max"] * rng.beta(mu_beta_a, mu_beta_b))
    return ksize, sigma_c, mu, sigma2

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def save_meta_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hadamard_npz", type=str, required=True,
                    help="Path to hadamard64_diff_patterns.npz (patterns_plus/minus)")
    ap.add_argument("--out_root", type=str, required=True,
                    help="Output root dir, will create train/ and test/ subfolders")
    ap.add_argument("--n_train", type=int, default=20)
    ap.add_argument("--n_test", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026,
                    help="Master RNG seed for bank generation (not PSF seed itself)")
    ap.add_argument("--psf_seed_start", type=int, default=1,
                    help="PSF seed start (each domain uses a unique seed)")
    ap.add_argument("--max_patterns", type=int, default=4095,
                    help="How many hadamard rows to use (for quick debug set 256/1024). Use 4095 for full.")
    ap.add_argument("--float16", action="store_true",
                    help="Save S_plus/S_minus as float16 to reduce disk size (may reduce fidelity).")
    ap.add_argument("--mu_beta_a", type=float, default=0.7,
                    help="Beta(a,b) for mu bias toward 0. Smaller a, larger b -> more near 0.")
    ap.add_argument("--mu_beta_b", type=float, default=3.0)
    ap.add_argument("--zero_ratio_max", type=float, default=0.85,
                    help="Reject PSF samples if clip-to-zero ratio exceeds this (resample).")
    ap.add_argument("--resample_limit", type=int, default=50,
                    help="Max resamples per domain if PSF rejected.")
    args = ap.parse_args()

    hadamard_npz = Path(args.hadamard_npz)
    out_root = Path(args.out_root)
    out_train = out_root / "train"
    out_test = out_root / "test"
    ensure_dir(out_train)
    ensure_dir(out_test)

    # ---- load hadamard patterns
    if not hadamard_npz.exists():
        raise FileNotFoundError(str(hadamard_npz))
    d = np.load(hadamard_npz, allow_pickle=False)

    patterns_plus = d["patterns_plus"]
    patterns_minus = d["patterns_minus"]
    Nx = int(d["Nx"])
    Ny = int(d["Ny"])
    include_dc = bool(d["include_dc_pattern"])
    used_k = d["used_k_indices"]

    if patterns_plus.shape != patterns_minus.shape:
        raise RuntimeError("patterns_plus/minus shape mismatch.")
    Npat = patterns_plus.shape[0]

    # Decide K_use
    K_use = int(args.max_patterns)
    if K_use > Npat:
        raise ValueError(f"max_patterns={K_use} > available Npat={Npat}")
    patterns_plus = patterns_plus[:K_use]
    patterns_minus = patterns_minus[:K_use]

    print(f"[Hadamard] Loaded: Npat={Npat}, using K_use={K_use}, Nx={Nx}, Ny={Ny}, include_dc={include_dc}")
    print(f"[Hadamard] used_k_indices range: {int(used_k.min())}..{int(used_k.max())} (len={len(used_k)})")

    # ---- decide counts per tier
    tiers = ["weak", "medium", "strong"]

    train_counts = split_counts(args.n_train, 3)  # e.g. 20 -> [7,7,6]
    test_counts = split_counts(args.n_test, 3)    # e.g. 4  -> [2,1,1]

    print("[Plan] Train counts:", dict(zip(tiers, train_counts)))
    print("[Plan] Test  counts:", dict(zip(tiers, test_counts)))

    rng = np.random.default_rng(args.seed)
    psf_seed = args.psf_seed_start

    def generate_set(set_name: str, out_dir: Path, counts: list[int]):
        nonlocal psf_seed
        rows = []
        domain_id = 0

        for tier_name, n_dom in zip(tiers, counts):
            for j in range(n_dom):
                # ---- sample PSF params, reject if too many zeros after clipping
                ok = False
                dbg_keep = None
                for attempt in range(args.resample_limit):
                    ksize, sigma_c, mu, sigma2 = sample_psf_params(
                        rng, tier_name, args.mu_beta_a, args.mu_beta_b
                    )
                    psf, dbg = generate_cgrf_psf(mu=mu, sigma2=sigma2, ksize=ksize,
                                                sigma_c=sigma_c, seed=psf_seed, return_debug=True)
                    zero_ratio = dbg["stats"]["zero_ratio_h1"]
                    if zero_ratio <= args.zero_ratio_max:
                        ok = True
                        dbg_keep = dbg
                        break
                if not ok:
                    raise RuntimeError(f"Failed to sample PSF for tier={tier_name} after {args.resample_limit} tries.")

                # ---- compute scattered illumination
                print(f"\n[{set_name.upper()}] domain={domain_id:03d} tier={tier_name} "
                      f"psf_seed={psf_seed} ksize={ksize} sigma_c={sigma_c:.3f} mu={mu:.3f} sigma2={sigma2:.3f} "
                      f"zero_ratio={dbg_keep['stats']['zero_ratio_h1']:.3f}")

                S_plus, S_minus = compute_scattered_illumination(
                    patterns_plus, patterns_minus, psf,
                    max_patterns=None,  # already sliced
                    verbose=True
                )

                if args.float16:
                    S_plus_save = S_plus.astype(np.float16)
                    S_minus_save = S_minus.astype(np.float16)
                    psf_save = psf.astype(np.float16)
                    dtype_save = "float16"
                else:
                    S_plus_save = S_plus.astype(np.float32)
                    S_minus_save = S_minus.astype(np.float32)
                    psf_save = psf.astype(np.float32)
                    dtype_save = "float32"

                fname = f"scat_{set_name}_{domain_id:03d}_{tier_name}_k{ksize}_sc{sigma_c:.3f}_mu{mu:.3f}_s2{sigma2:.3f}_seed{psf_seed}.npz"
                out_path = out_dir / fname

                meta = {
                    "set": set_name,
                    "domain_id": int(domain_id),
                    "tier": tier_name,
                    "psf_seed": int(psf_seed),
                    "ksize": int(ksize),
                    "sigma_c": float(sigma_c),
                    "mu": float(mu),
                    "sigma2": float(sigma2),
                    "zero_ratio_h1": float(dbg_keep["stats"]["zero_ratio_h1"]),
                    "alpha_calib": float(dbg_keep["alpha"]),
                    "dtype_saved": dtype_save,
                    "K_use": int(K_use),
                    "Nx": int(Nx),
                    "Ny": int(Ny),
                    "hadamard_source": str(hadamard_npz),
                    "boundary": "symm(reflect)",
                    "mode": "same",
                    "avoid_dc": (not include_dc),
                    "used_k_min": int(used_k.min()),
                    "used_k_max": int(used_k.max()),
                }

                np.savez_compressed(
                    out_path,
                    S_plus=S_plus_save,
                    S_minus=S_minus_save,
                    psf=psf_save,
                    meta=json.dumps(meta, ensure_ascii=False),
                )

                rows.append({
                    "file": str(out_path),
                    **meta
                })

                psf_seed += 1
                domain_id += 1

        return rows

    # ---- generate train / test sets
    rows_train = generate_set("train", out_train, train_counts)
    rows_test = generate_set("test", out_test, test_counts)

    # ---- save meta csv
    save_meta_csv(out_root / "meta_train.csv", rows_train)
    save_meta_csv(out_root / "meta_test.csv", rows_test)

    print("\n[DONE]")
    print(" Train set:", out_train)
    print(" Test  set:", out_test)
    print(" meta_train.csv:", out_root / "meta_train.csv")
    print(" meta_test.csv :", out_root / "meta_test.csv")
    print("\nNext step:")
    print("  - Put train/*.npz paths into YAML scatter_npz_list for training")
    print("  - Put test/*.npz paths into YAML scatter_npz_list for testing (OOD PSF)")

if __name__ == "__main__":
    main()
