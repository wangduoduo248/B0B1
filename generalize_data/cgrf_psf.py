import numpy as np
from pathlib import Path

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None

# Optional: only for making a triplet montage image
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# ============================================================
# 1) 2D Gaussian kernel g_{sigma_c}
# ============================================================
def gaussian_kernel_2d(ksize: int, sigma_c: float, normalize_sum: bool = True) -> np.ndarray:
    """
    Build a 2D Gaussian kernel g_{sigma_c}.
    ksize: odd integer
    sigma_c: correlation length in pixels
    normalize_sum: if True, enforce sum(g)=1 (recommended)
    """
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


# ============================================================
# 2) 2D convolution "same" via FFT (fast, no scipy needed)
# ============================================================
def conv2_same_fft(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    2D convolution with output same size as input a, using FFT.
    a: (H, W)
    k: (kh, kw)
    return: (H, W)
    """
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


# ============================================================
# 3) CGRF-PSF generator (STRICT pipeline you required)
#     w -> z=w⊗g -> h0=mu+alpha*z -> h1=max(h0,0) -> h=h1/sum(h1)
# ============================================================
def generate_cgrf_psf(
    mu: float,
    sigma2: float,
    ksize: int,
    sigma_c: float,
    seed: int | None = None,
    return_debug: bool = False,
):
    """
    Generate PSF using CGRF with strict pipeline.

    Statistical definition:
      (mu, sigma2) are defined at h0 stage (before nonneg & normalize).
      h0 = mu + alpha*z, z = w ⊗ g_{sigma_c}
      alpha calibrated so Var(h0)=sigma2.

    Returns:
      h: final PSF with h>=0 and sum(h)=1
      debug: optional dict
    """
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd.")
    if sigma2 < 0:
        raise ValueError("sigma2 must be >= 0.")
    if sigma_c <= 0:
        raise ValueError("sigma_c must be > 0.")

    rng = np.random.default_rng(seed)

    # ---- Step 1: w ~ N(0,1)
    w = rng.standard_normal((ksize, ksize)).astype(np.float64)

    # ---- Step 2: z = w ⊗ g_{sigma_c}
    g = gaussian_kernel_2d(ksize=ksize, sigma_c=sigma_c, normalize_sum=True)
    z = conv2_same_fft(w, g)

    # ---- Step 3: h0 = mu + alpha*z, enforce Var(h0)=sigma2 by alpha calibration
    z_std = float(z.std())
    if sigma2 == 0.0:
        alpha = 0.0
    else:
        alpha = np.sqrt(sigma2) / (z_std + 1e-12)
    h0 = mu + alpha * z

    # ---- Step 4: h1 = max(h0,0)
    h1 = np.maximum(h0, 0.0)

    # ---- Step 5: h = h1 / sum(h1)
    s = float(h1.sum())
    if s <= 1e-18:
        # If everything is clipped to zero (mu too small vs sigma), add tiny pedestal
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
            "h0_var": float(h0.var()),  # should be ~ sigma2
            "zero_ratio_h1": float(np.mean(h1 <= 0.0)),
            "h_sum": float(h.sum()),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
        }
    }
    return h, debug


# ============================================================
# 4) Save PSF as NPZ and PNG
# ============================================================
def save_psf(psf: np.ndarray, out_dir: Path, basename: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save npz for simulation
    np.savez_compressed(out_dir / f"{basename}.npz", psf=psf)

    # Save png for visualization
    if imageio is not None:
        vis = psf - psf.min()
        vis = vis / (vis.max() + 1e-12)
        imageio.imwrite(out_dir / f"{basename}.png", (vis * 255).astype(np.uint8))
    else:
        print("[WARN] imageio not installed, PNG not saved. pip install imageio")


def save_triplet_montage(psf_list, title_list, out_path: Path):
    """
    Save a 1x3 montage using matplotlib (optional).
    """
    if plt is None:
        print("[WARN] matplotlib not installed, montage not saved. pip install matplotlib")
        return

    fig = plt.figure(figsize=(12, 4))
    for i, (psf, t) in enumerate(zip(psf_list, title_list), start=1):
        ax = fig.add_subplot(1, 3, i)
        ax.imshow(psf, cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ============================================================
# 5) Main: generate three PSFs with three parameter sets
# ============================================================
if __name__ == "__main__":
    out_dir = Path("./cgrf_psf_triplet_out")

    # --- Three parameter combinations (edit these 3 lines to match your figure) ---
    # Each item: (name, ksize, sigma_c, mu, sigma2, seed)
    CONFIGS = [
        ("weak",   9,  1.0, 0.6, 0.09,  1),
        ("medium", 15, 2.5, 1.2, 0.36,  2),
        ("strong", 21, 4.0, 2.0, 1.00,  3),
    ]

    psfs = []
    titles = []

    for name, ksize, sigma_c, mu, sigma2, seed in CONFIGS:
        psf, dbg = generate_cgrf_psf(
            mu=mu, sigma2=sigma2, ksize=ksize, sigma_c=sigma_c,
            seed=seed, return_debug=True
        )

        basename = f"cgrf_{name}_k{ksize}_sc{sigma_c}_mu{mu}_s2{sigma2}_seed{seed}"
        save_psf(psf, out_dir, basename)

        print(f"\n[{name.upper()}] {basename}")
        print("[INFO] alpha =", dbg["alpha"])
        print("[INFO] stats =", dbg["stats"])

        psfs.append(psf)
        titles.append(f"{name}\nksize={ksize}, sc={sigma_c}\nmu={mu}, s2={sigma2}")

    # Optional: save a triplet montage image for comparison
    save_triplet_montage(psfs, titles, out_dir / "psf_triplet.png")

    print("\n[DONE] All PSFs saved to:", str(out_dir.resolve()))
