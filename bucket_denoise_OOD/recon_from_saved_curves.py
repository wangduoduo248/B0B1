import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt

from recon_hadamard import load_hadamard_pdiff_full, recon_from_bucket_torch


def _to_np(img):
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
    else:
        arr = np.asarray(img)
    return arr.squeeze().astype(np.float32)


def psnr(img, ref, eps: float = 1e-8) -> float:
    x = _to_np(img)
    y = _to_np(ref)
    mse = float(np.mean((x - y) ** 2))
    if mse < eps:
        return float("inf")
    maxv = float(max(y.max(), 1.0))
    return float(20.0 * np.log10(maxv / np.sqrt(mse + eps)))


def ssim(img, ref, eps: float = 1e-8) -> float:
    """
    简化版全局 SSIM（单通道）：不做滑窗，只用整幅图的均值/方差/协方差。
    对对比不同方法的趋势足够，若需论文级精确 SSIM 可改用 skimage.metrics.structural_similarity。
    """
    x = _to_np(img)
    y = _to_np(ref)
    mu_x = float(x.mean())
    mu_y = float(y.mean())
    var_x = float(((x - mu_x) ** 2).mean())
    var_y = float(((y - mu_y) ** 2).mean())
    cov_xy = float(((x - mu_x) * (y - mu_y)).mean())

    # 假设图像范围约为 [0,1]
    C1 = (0.01 ** 2)
    C2 = (0.03 ** 2)

    num = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
    return float(num / (den + eps))


def save_img(path, img, title=""):
    im = _to_np(img)
    plt.figure()
    plt.imshow(im, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def main():
    ap = argparse.ArgumentParser(description="Reconstruct images from saved curve .npy (b_real, pred, b_clean + hadamard_idx)")
    ap.add_argument("--hadamard_npz", type=str,
                    default=os.path.join(os.path.dirname(__file__), "..", "generalize_data", "hadamard64_diff", "hadamard64_diff_patterns.npz"),
                    help="Path to hadamard64_diff_patterns.npz")
    ap.add_argument("--curves_dir", type=str, default="test_outputs/curves",
                    help="Directory containing .npy curve files (from test.py output)")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Output directory for recon images (default: <curves_dir>/../recon_imgs)")
    ap.add_argument("--max_n", type=int, default=0,
                    help="Max number of .npy files to process (0 = all)")
    args = ap.parse_args()

    hadamard_npz = os.path.abspath(args.hadamard_npz)
    curves_dir = os.path.abspath(args.curves_dir)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(curves_dir), "recon_imgs")
    out_dir = os.path.abspath(out_dir)

    if not os.path.isfile(hadamard_npz):
        raise FileNotFoundError(f"Hadamard npz not found: {hadamard_npz}")
    if not os.path.isdir(curves_dir):
        raise FileNotFoundError(f"Curves dir not found: {curves_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Pdiff_full = load_hadamard_pdiff_full(hadamard_npz, hw=(64, 64), device=device)
    os.makedirs(out_dir, exist_ok=True)

    npy_files = sorted(glob.glob(os.path.join(curves_dir, "*.npy")))
    if args.max_n > 0:
        npy_files = npy_files[: args.max_n]
    print(f"[Info] Processing {len(npy_files)} .npy from {curves_dir} -> {out_dir}")

    # 统计图像域指标（以 img_clean 作为“理想重建”）
    metrics = []

    for f in npy_files:
        d = np.load(f, allow_pickle=True).item()
        meta = d.get("meta", {})
        idxs = meta.get("hadamard_idx", None)

        b_real = torch.tensor(d["b_real"], device=device, dtype=torch.float32)
        pred   = torch.tensor(d["pred"],   device=device, dtype=torch.float32)
        b_clean= torch.tensor(d["b_clean"],device=device, dtype=torch.float32)

        K = int(b_real.numel())
        if idxs is None:
            # 兼容旧 npy：退化为前K行（不推荐）
            Pdiff = Pdiff_full[:K]
        else:
            idxs_t = torch.tensor(np.array(idxs, dtype=np.int64), device=device)
            Pdiff = Pdiff_full.index_select(0, idxs_t)  # (K,4096)

        img_real  = recon_from_bucket_torch(b_real,  Pdiff, hw=(64,64), normalize="minmax")
        img_pred  = recon_from_bucket_torch(pred,    Pdiff, hw=(64,64), normalize="minmax")
        img_clean = recon_from_bucket_torch(b_clean, Pdiff, hw=(64,64), normalize="minmax")

        # 图像域指标：以 img_clean 为 reference
        psnr_real = psnr(img_real, img_clean)
        psnr_pred = psnr(img_pred, img_clean)
        ssim_real = ssim(img_real, img_clean)
        ssim_pred = ssim(img_pred, img_clean)
        metrics.append({
            "psnr_real": psnr_real,
            "psnr_pred": psnr_pred,
            "ssim_real": ssim_real,
            "ssim_pred": ssim_pred,
        })

        base = os.path.splitext(os.path.basename(f))[0]
        save_img(os.path.join(out_dir, base + "_real.png"),  img_real,  title=base+" real")
        save_img(os.path.join(out_dir, base + "_pred.png"),  img_pred,  title=base+" pred")
        save_img(os.path.join(out_dir, base + "_clean.png"), img_clean, title=base+" clean")

    print(f"Done. Saved {len(npy_files)} samples to {out_dir}")

    if metrics:
        psnr_real_mean = float(np.mean([m["psnr_real"] for m in metrics]))
        psnr_pred_mean = float(np.mean([m["psnr_pred"] for m in metrics]))
        ssim_real_mean = float(np.mean([m["ssim_real"] for m in metrics]))
        ssim_pred_mean = float(np.mean([m["ssim_pred"] for m in metrics]))
        print("\n[Image metrics vs img_clean (bucket-ideal recon)]")
        print(f"  real : PSNR={psnr_real_mean:.2f} dB, SSIM={ssim_real_mean:.4f}")
        print(f"  pred : PSNR={psnr_pred_mean:.2f} dB, SSIM={ssim_pred_mean:.4f}")

if __name__ == "__main__":
    main()
