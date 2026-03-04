"""
一键生成散射库并整理为单一大 manifest，供 bucket_denoise_OOD 使用。

步骤：
  1) 运行 generate_scatter_bank.py，在 out_root 下生成 train/*.npz、test/*.npz 及 meta_train.csv、meta_test.csv
  2) 将 meta_train + meta_test 合并为 scatter/manifest.csv（列：psf_id, path, ksize, sigma_c, mu, sigma2, seed）

data_simulation.yaml 中的 scatter_manifest 指向该 manifest.csv，由 data.py 按 psf_id hash 划分 train/val/test。
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    base = Path(__file__).resolve().parent
    default_hadamard = base / "hadamard64_diff" / "hadamard64_diff_patterns.npz"
    default_out_root = base / "scatter_bank"
    default_manifest = base / "scatter" / "manifest.csv"

    ap = argparse.ArgumentParser(description="Generate scatter bank + merge to manifest.csv")
    ap.add_argument("--hadamard_npz", type=str, default=str(default_hadamard),
                    help=f"Hadamard npz (default: {default_hadamard})")
    ap.add_argument("--out_root", type=str, default=str(default_out_root),
                    help=f"Scatter bank output root, will create train/ test/ and meta CSVs (default: {default_out_root})")
    ap.add_argument("--manifest", type=str, default=str(default_manifest),
                    help=f"Output manifest path (default: {default_manifest})")
    ap.add_argument("--n_train", type=int, default=20, help="Number of train PSF domains")
    ap.add_argument("--n_test", type=int, default=4, help="Number of test PSF domains")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_patterns", type=int, default=4095, help="Hadamard rows (4095 for full)")
    ap.add_argument("--no-generate", action="store_true",
                    help="Skip generate_scatter_bank; only merge existing meta_train.csv + meta_test.csv to manifest")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if not args.no_generate:
        hadamard = Path(args.hadamard_npz)
        if not hadamard.exists():
            print(f"[ERROR] Hadamard not found: {hadamard}")
            print("  Run: cd generalize_data && python generate_hadamard.py")
            sys.exit(1)
        out_root.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(base / "generate_scatter_bank.py"),
            "--hadamard_npz", str(hadamard),
            "--out_root", str(out_root),
            "--n_train", str(args.n_train),
            "--n_test", str(args.n_test),
            "--seed", str(args.seed),
            "--max_patterns", str(args.max_patterns),
        ]
        print("[1/2] Running generate_scatter_bank.py ...")
        ret = subprocess.run(cmd, cwd=str(base))
        if ret.returncode != 0:
            sys.exit(ret.returncode)
    else:
        if not (out_root / "meta_train.csv").exists() and not (out_root / "meta_test.csv").exists():
            print(f"[ERROR] No meta files in {out_root}. Run without --no-generate first.")
            sys.exit(1)

    print("[2/2] Merging meta_train + meta_test -> manifest.csv ...")
    from merge_meta_to_manifest import merge_meta_to_manifest
    merge_meta_to_manifest(out_root, Path(args.manifest))

    print("\n[DONE] Next: point data_simulation.yaml scatter_manifest to:", Path(args.manifest))


if __name__ == "__main__":
    main()
