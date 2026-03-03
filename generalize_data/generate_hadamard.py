import numpy as np
import os
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x: x

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None


# ============================================================
# 1) Sylvester Hadamard matrix generator (power of 2 only)
# ============================================================
def hadamard_sylvester(n: int) -> np.ndarray:
    """
    Generate Hadamard matrix H_n using Sylvester construction.
    n must be power of 2.
    Return: (n, n) with entries in {+1, -1}
    """
    if (n & (n - 1)) != 0:
        raise ValueError("n must be power of 2 (e.g., 4096).")

    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < n:
        H = np.block([[H, H],
                      [H, -H]])
    return H


# ============================================================
# 2) Convert ±1 pattern to positive/negative binary pair
# ============================================================
def hadamard_to_diff_pair(pattern_pm1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    pattern_pm1: 2D array in {+1, -1}
    Return:
        pattern_plus  in {0,1}, where +1 -> 1 else 0
        pattern_minus in {0,1}, where -1 -> 1 else 0
    """
    p_plus = (pattern_pm1 == 1).astype(np.uint8)
    p_minus = (pattern_pm1 == -1).astype(np.uint8)
    return p_plus, p_minus


# ============================================================
# 3) Main generator for 64x64 Hadamard patterns
# ============================================================
def generate_hadamard_diff_patterns(
        Nx: int = 64,
        Ny: int = 64,
        save_dir: str = "./hadamard64_diff",
        save_png: bool = True,
        save_npz: bool = True,
        include_dc_pattern: bool = False,
        dtype_storage=np.uint8
):
    """
    Generate Hadamard differential (positive/negative) binary patterns for Nx*Ny pixels.
    Output patterns are in {0,1}, and optionally saved as PNG {0,255} for DMD/projector.

    include_dc_pattern:
        If True, include the all-ones Hadamard row (first row). (Usually you may discard it.)
        If False, skip k=0 (DC row) to avoid strong DC bias and reduce frames by 2.
    """
    Npix = Nx * Ny
    assert (Npix & (Npix - 1)) == 0, "Nx*Ny must be power of 2, e.g. 4096."

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- generate Hadamard basis
    print(f"[INFO] Generating Hadamard matrix H_{Npix} (this may take some seconds)...")
    H = hadamard_sylvester(Npix)  # shape (4096, 4096), ±1

    # Decide which rows to use
    start_idx = 0 if include_dc_pattern else 1
    row_indices = np.arange(start_idx, Npix)

    # Save metadata order file
    # Each row corresponds to one Hadamard row (k), and maps to two frames (+ and -)
    order_lines = []
    order_lines.append("k,frame_plus,frame_minus\n")

    # Optionally store patterns in memory for fast simulation
    # patterns_plus/minus: (K, Nx, Ny)
    K = len(row_indices)
    patterns_plus = np.zeros((K, Nx, Ny), dtype=dtype_storage)
    patterns_minus = np.zeros((K, Nx, Ny), dtype=dtype_storage)

    print(f"[INFO] Generating {K} Hadamard rows -> {2 * K} binary frames (plus/minus).")
    frame_id = 0

    for idx_in_list, k in enumerate(tqdm(row_indices)):
        # reshape kth row to 2D pattern
        pk = H[k, :].reshape(Nx, Ny)  # ±1

        # convert to binary pair
        p_plus, p_minus = hadamard_to_diff_pair(pk)

        patterns_plus[idx_in_list] = p_plus
        patterns_minus[idx_in_list] = p_minus

        # ---- save as PNG for experiment (0/255)
        if save_png and imageio is not None:
            plus_name = f"frame_{frame_id:05d}_k{k:04d}_plus.png"
            minus_name = f"frame_{frame_id + 1:05d}_k{k:04d}_minus.png"
            imageio.imwrite(out_dir / plus_name, (p_plus * 255).astype(np.uint8))
            imageio.imwrite(out_dir / minus_name, (p_minus * 255).astype(np.uint8))

        # update order file
        order_lines.append(f"{k},{frame_id},{frame_id + 1}\n")
        frame_id += 2

    # save order csv
    with open(out_dir / "projection_order.csv", "w", encoding="utf-8") as f:
        f.writelines(order_lines)

    # save as NPZ for simulation
    if save_npz:
        np.savez_compressed(
            out_dir / "hadamard64_diff_patterns.npz",
            patterns_plus=patterns_plus,
            patterns_minus=patterns_minus,
            Nx=Nx, Ny=Ny,
            include_dc_pattern=include_dc_pattern,
            used_k_indices=row_indices
        )

    print("[DONE] Patterns saved to:", str(out_dir.resolve()))
    print("       projection_order.csv : mapping k -> (plus_frame, minus_frame)")
    if save_npz:
        print("       hadamard64_diff_patterns.npz : patterns stored for fast simulation")
    if save_png and imageio is None:
        print("[WARN] imageio not installed, PNG not saved. pip install imageio")


# ============================================================
# 4) Run (example)
# ============================================================
if __name__ == "__main__":
    generate_hadamard_diff_patterns(
        Nx=64,
        Ny=64,
        save_dir="./hadamard64_diff",
        save_png=True,  # for DMD / projector
        save_npz=True,  # for simulation
        include_dc_pattern=False  # skip the DC all-ones row by default
    )
