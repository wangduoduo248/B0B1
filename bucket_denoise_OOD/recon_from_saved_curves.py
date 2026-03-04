import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt

from recon_hadamard import load_hadamard_pdiff_full, recon_from_bucket_torch

def save_img(path, img, title=""):
    if isinstance(img, torch.Tensor):
        im = img.squeeze().detach().cpu().numpy()
    else:
        im = img.squeeze()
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

        base = os.path.splitext(os.path.basename(f))[0]
        save_img(os.path.join(out_dir, base + "_real.png"),  img_real,  title=base+" real")
        save_img(os.path.join(out_dir, base + "_pred.png"),  img_pred,  title=base+" pred")
        save_img(os.path.join(out_dir, base + "_clean.png"), img_clean, title=base+" clean")

    print(f"Done. Saved {len(npy_files)} samples to {out_dir}")

if __name__ == "__main__":
    main()
