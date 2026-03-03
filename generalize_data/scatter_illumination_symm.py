import numpy as np
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x: x


# ============================================================
# 1) FFT-based 2D convolution (full) on same-size arrays
# ============================================================
def conv2_full_fft(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Full convolution using FFT.
    a: (Ha, Wa)
    b: (Hb, Wb)
    return: (Ha+Hb-1, Wa+Wb-1)
    """
    Ha, Wa = a.shape
    Hb, Wb = b.shape
    outH = Ha + Hb - 1
    outW = Wa + Wb - 1

    A = np.fft.fft2(a, s=(outH, outW))
    B = np.fft.fft2(b, s=(outH, outW))
    full = np.fft.ifft2(A * B).real
    return full


# ============================================================
# 2) apply_scattering with boundary="symm" (mirror/reflect)
#    S = conv2(pattern, psf, mode="same", boundary="symm")
# ============================================================
def apply_scattering_symm(pattern: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """
    Apply scattering via convolution with symmetric (mirror/reflect) boundary.
    pattern: (H, W) e.g. (64,64)
    psf: (ksize, ksize), odd recommended, sum(psf)=1
    returns: (H, W) same size
    """
    pattern = pattern.astype(np.float64)
    psf = psf.astype(np.float64)

    kh, kw = psf.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("PSF size should be odd in both dimensions for clean 'same' alignment.")

    pad_y = kh // 2
    pad_x = kw // 2

    # --- symmetric boundary: reflect about the edge (no repeated edge pixel)
    # This is the common "symm-like" mirror extension in image processing.
    padded = np.pad(pattern, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")

    # full convolution of padded with psf
    full = conv2_full_fft(padded, psf)

    # crop to get "same" output relative to padded input
    # For full conv, the top-left of 'valid alignment' is at (kh-1, kw-1)
    start_y = kh - 1
    start_x = kw - 1
    H, W = pattern.shape
    out = full[start_y:start_y + padded.shape[0], start_x:start_x + padded.shape[1]]

    # Now crop back to original pattern size (remove padding region)
    out_same = out[pad_y:pad_y + H, pad_x:pad_x + W]
    return out_same


# ============================================================
# 3) Batch convolution for all Hadamard patterns
# ============================================================
def compute_scattered_illumination(
    patterns_plus: np.ndarray,
    patterns_minus: np.ndarray,
    psf: np.ndarray,
    max_patterns: int | None = None,
    verbose: bool = True
):
    """
    Compute S_k^+ = P_k^+ ⊗ h, S_k^- = P_k^- ⊗ h for a batch of patterns.

    patterns_plus/minus: (K, H, W) in {0,1}
    psf: (ksize, ksize)
    max_patterns: optionally limit K for quick test (e.g., 200)
    return:
        S_plus, S_minus : (K, H, W) float64
    """
    K, H, W = patterns_plus.shape
    assert patterns_minus.shape == (K, H, W)

    if max_patterns is not None:
        K_use = min(K, int(max_patterns))
    else:
        K_use = K

    S_plus = np.zeros((K_use, H, W), dtype=np.float64)
    S_minus = np.zeros((K_use, H, W), dtype=np.float64)

    it = range(K_use)
    if verbose:
        it = tqdm(it)

    for k in it:
        S_plus[k] = apply_scattering_symm(patterns_plus[k], psf)
        S_minus[k] = apply_scattering_symm(patterns_minus[k], psf)

    return S_plus, S_minus


# ============================================================
# 4) Main: load patterns + load one PSF + compute scattered illumination
# ============================================================
def main():
    # ----------- input paths -----------
    hadamard_npz = Path("./hadamard64_diff/hadamard64_diff_patterns.npz")
    # 你从 cgrf_psf_triplet_out 里选一个 npz（weak/medium/strong 任意）
    # psf_npz = Path("./cgrf_psf_triplet_out/cgrf_weak_k9_sc1.0_mu0.6_s20.09_seed1.npz")
    # psf_npz = Path("./cgrf_psf_triplet_out/cgrf_medium_k15_sc2.5_mu1.2_s20.36_seed2.npz")
    psf_npz = Path("./cgrf_psf_triplet_out/cgrf_strong_k21_sc4.0_mu2.0_s21.0_seed3.npz")

    # ----------- output -----------
    out_dir = Path("./scattered_illum_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "scattered_illumination_symm.npz"

    # ----------- load hadamard patterns -----------
    if not hadamard_npz.exists():
        raise FileNotFoundError(f"Hadamard patterns not found: {hadamard_npz.resolve()}")
    data = np.load(hadamard_npz, allow_pickle=False)
    patterns_plus = data["patterns_plus"]   # (K,64,64) uint8
    patterns_minus = data["patterns_minus"] # (K,64,64) uint8
    Nx = int(data["Nx"])
    Ny = int(data["Ny"])

    # ----------- load psf -----------
    if not psf_npz.exists():
        raise FileNotFoundError(f"PSF not found: {psf_npz.resolve()}")
    psf_data = np.load(psf_npz, allow_pickle=False)
    psf = psf_data["psf"].astype(np.float64)

    # sanity checks
    if np.any(psf < -1e-12):
        print("[WARN] PSF has negative values (should be nonnegative).")
    psf_sum = float(psf.sum())
    print("[INFO] PSF sum =", psf_sum)
    if abs(psf_sum - 1.0) > 1e-6:
        print("[WARN] PSF not normalized. Renormalizing now.")
        psf = psf / (psf_sum + 1e-12)

    print("[INFO] patterns_plus shape:", patterns_plus.shape)
    print("[INFO] patterns_minus shape:", patterns_minus.shape)
    print("[INFO] Nx, Ny:", Nx, Ny)
    print("[INFO] psf shape:", psf.shape)

    # ----------- compute scattered illumination -----------
    # 建议先用 max_patterns=200 快速验证，再跑全量 K
    S_plus, S_minus = compute_scattered_illumination(
        patterns_plus, patterns_minus, psf,
        # max_patterns=200,  # <- 验证通过后改成 None 跑全量
        max_patterns=None,
        # max_patterns=1024,
        # max_patterns=2048,
        verbose=True
    )

    # ----------- save result -----------
    np.savez_compressed(
        out_npz,
        S_plus=S_plus,
        S_minus=S_minus,
        psf=psf,
        hadamard_source=str(hadamard_npz),
        psf_source=str(psf_npz),
        boundary="symm(reflect)",
        mode="same",
        Nx=Nx, Ny=Ny
    )

    print("[DONE] Scattered illumination saved to:", out_npz.resolve())

    # quick energy sanity check on one pattern
    k0 = 0
    in_sum = float(patterns_plus[k0].sum())
    out_sum = float(S_plus[k0].sum())
    print(f"[CHECK] k={k0} input sum={in_sum:.3f}, output sum={out_sum:.3f} (symm boundary ~ energy preserved)")


if __name__ == "__main__":
    main()
