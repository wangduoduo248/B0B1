import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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
    hadamard_npz = r"E:/B0B1/generalize_data/hadamard64_diff/hadamard64_diff_patterns.npz"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载全量 4095 行 Pdiff
    Pdiff_full = load_hadamard_pdiff_full(hadamard_npz, hw=(64,64), device=device)

    in_dir = r"test_outputs_k1024/curves"
    out_dir = r"test_outputs_k1024/recon_imgs"
    os.makedirs(out_dir, exist_ok=True)

    npy_files = sorted(glob.glob(os.path.join(in_dir, "*.npy")))
    for f in npy_files[:50]:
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

    print("Done. Saved to:", out_dir)

if __name__ == "__main__":
    main()
