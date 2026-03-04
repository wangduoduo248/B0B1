"""
将 generate_scatter_bank.py 输出的 meta_train.csv 与 meta_test.csv 合并为
单一大 manifest（CSV），供 bucket_denoise_OOD 的 data_simulation.yaml 使用。
manifest 列：psf_id, path, ksize, sigma_c, mu, sigma2, seed
"""
import argparse
import csv
from pathlib import Path


def merge_meta_to_manifest(meta_dir: Path, out_manifest: Path) -> Path:
    """合并 meta_train.csv + meta_test.csv 为 manifest.csv。返回 out_manifest。"""
    manifest_rows = []
    for csv_name, set_name in [("meta_train.csv", "train"), ("meta_test.csv", "test")]:
        meta_path = meta_dir / csv_name
        if not meta_path.exists():
            print(f"[Skip] {meta_path} not found")
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                # generate_scatter_bank 列: file, set, domain_id, tier, psf_seed, ksize, sigma_c, mu, sigma2, ...
                path = r.get("file", r.get("path", ""))
                if not path:
                    continue
                domain_id = int(r.get("domain_id", 0))
                psf_id = f"{set_name}_{domain_id:03d}"
                manifest_rows.append({
                    "psf_id": psf_id,
                    "path": path.strip(),
                    "ksize": int(r.get("ksize", 0) or 0),
                    "sigma_c": float(r.get("sigma_c", 0.0) or 0.0),
                    "mu": float(r.get("mu", 0.0) or 0.0),
                    "sigma2": float(r.get("sigma2", 0.0) or 0.0),
                    "seed": int(r.get("psf_seed", r.get("seed", 0)) or 0),
                })

    if not manifest_rows:
        raise RuntimeError("No rows to write. Check meta_train.csv and meta_test.csv in " + str(meta_dir))

    fieldnames = ["psf_id", "path", "ksize", "sigma_c", "mu", "sigma2", "seed"]
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"[OK] Wrote {len(manifest_rows)} rows to {out_manifest}")
    return out_manifest


def main():
    ap = argparse.ArgumentParser(description="Merge meta_train.csv + meta_test.csv -> manifest.csv")
    ap.add_argument("--meta_dir", type=str, default=None,
                    help="Directory containing meta_train.csv and meta_test.csv (default: --out_root)")
    ap.add_argument("--out_root", type=str, default=None,
                    help="Scatter bank output root (if meta_dir not set, used as meta_dir)")
    ap.add_argument("--out_manifest", type=str, default=None,
                    help="Output manifest path (default: <repo>/scatter/manifest.csv)")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    meta_dir = Path(args.meta_dir) if args.meta_dir else (Path(args.out_root) if args.out_root else None)
    if meta_dir is None or not meta_dir.is_dir():
        meta_dir = base / "scatter_bank"
    if not meta_dir.is_dir():
        raise FileNotFoundError(
            f"Meta directory not found: {meta_dir}. "
            "Run generate_scatter_bank.py first with --out_root, or set --meta_dir."
        )

    out_manifest = Path(args.out_manifest) if args.out_manifest else (base / "scatter" / "manifest.csv")
    merge_meta_to_manifest(meta_dir, out_manifest)


if __name__ == "__main__":
    main()
