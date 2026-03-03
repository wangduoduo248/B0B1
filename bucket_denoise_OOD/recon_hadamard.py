import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch

def load_hadamard_pdiff(hadamard_npz_path: str, K: int, hw=(64, 64), device="cpu"):
    """
    读取 hadamard npz，返回 P_diff: (K, H*W) torch.float32
    兼容 keys: (patterns_plus, patterns_minus) / (P_plus,P_minus) / (H_plus,H_minus) 等
    """
    data = np.load(hadamard_npz_path)
    cand_pairs = [
        ("patterns_plus", "patterns_minus"),
        ("P_plus", "P_minus"),
        ("H_plus", "H_minus"),
        ("plus", "minus"),
        ("Hp", "Hm"),
    ]

    Pp = Pm = None
    for kp, km in cand_pairs:
        if kp in data.files and km in data.files:
            Pp, Pm = data[kp], data[km]
            print(f"[Hadamard] Using keys: {kp}, {km}")
            break
    if Pp is None:
        raise KeyError(f"Hadamard keys not found. Available keys: {data.files}")

    H, W = hw
    Pp = Pp[:K].reshape(K, H * W).astype(np.float32)
    Pm = Pm[:K].reshape(K, H * W).astype(np.float32)
    Pdiff = torch.from_numpy(Pp - Pm).to(device=device, dtype=torch.float32)
    return Pdiff

# ===== recon_hadamard.py 追加这个函数 =====
def load_hadamard_pdiff_full(hadamard_npz_path: str, hw=(64,64), device="cpu"):
    data = np.load(hadamard_npz_path)
    cand_pairs = [
        ("patterns_plus", "patterns_minus"),
        ("P_plus", "P_minus"),
        ("H_plus", "H_minus"),
        ("plus", "minus"),
        ("Hp", "Hm"),
    ]
    Pp = Pm = None
    for kp, km in cand_pairs:
        if kp in data.files and km in data.files:
            Pp, Pm = data[kp], data[km]
            break
    if Pp is None:
        raise KeyError(f"Hadamard keys not found. Available keys: {data.files}")

    Npat = Pp.shape[0]  # 4095
    H,W = hw
    Pp = Pp.reshape(Npat, H*W).astype(np.float32)
    Pm = Pm.reshape(Npat, H*W).astype(np.float32)
    Pdiff = torch.from_numpy(Pp - Pm).to(device=device, dtype=torch.float32)
    return Pdiff  # (4095,4096)


@torch.no_grad()
def recon_from_bucket_torch(b: torch.Tensor, Pdiff: torch.Tensor, hw=(64, 64), normalize="minmax"):
    """
    b: (B,K) or (K,)
    Pdiff: (K, N)
    return: (B,1,H,W) or (1,H,W)
    """
    if b.dim() == 1:
        b2 = b[None, :]  # (1,K)
        squeeze = True
    else:
        b2 = b
        squeeze = False

    # 反投影/相关重建：O_hat_flat = (b @ Pdiff) / K
    K = Pdiff.shape[0]
    o_flat = (b2 @ Pdiff) / float(K)  # (B,N)

    H, W = hw
    o = o_flat.view(-1, 1, H, W)

    if normalize is None:
        out = o
    elif normalize == "minmax":
        # 按样本 min-max 到 [0,1]（便于可视化，不代表物理尺度）
        mn = o.amin(dim=(2, 3), keepdim=True)
        mx = o.amax(dim=(2, 3), keepdim=True)
        out = (o - mn) / (mx - mn + 1e-8)
    elif normalize == "zscore":
        mu = o.mean(dim=(2, 3), keepdim=True)
        sd = o.std(dim=(2, 3), keepdim=True) + 1e-8
        out = (o - mu) / sd
    else:
        raise ValueError(f"Unknown normalize: {normalize}")

    return out[0] if squeeze else out

def recon_from_bucket_numpy(b: np.ndarray, Pdiff_np: np.ndarray, hw=(64, 64), normalize="minmax"):
    """
    b: (K,) or (B,K)
    Pdiff_np: (K, N)
    """
    if b.ndim == 1:
        b2 = b[None, :]
        squeeze = True
    else:
        b2 = b
        squeeze = False

    K = Pdiff_np.shape[0]
    o_flat = (b2 @ Pdiff_np) / float(K)  # (B,N)
    H, W = hw
    o = o_flat.reshape(-1, 1, H, W)

    if normalize is None:
        out = o
    elif normalize == "minmax":
        mn = o.min(axis=(2, 3), keepdims=True)
        mx = o.max(axis=(2, 3), keepdims=True)
        out = (o - mn) / (mx - mn + 1e-8)
    elif normalize == "zscore":
        mu = o.mean(axis=(2, 3), keepdims=True)
        sd = o.std(axis=(2, 3), keepdims=True) + 1e-8
        out = (o - mu) / sd
    else:
        raise ValueError(f"Unknown normalize: {normalize}")

    return out[0] if squeeze else out
