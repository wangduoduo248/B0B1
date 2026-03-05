"""
验证 OOD 划分：加载 manifest，用与 data.py 相同的 _split_domains_hash 划分 train/val/test，
打印各集合的 psf_id 并确认三者两两无交。
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import sys
from pathlib import Path

# 保证能 import src.data
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml

from src.data import _read_scatter_manifest_csv, _split_domains_hash


def main():
    ap = argparse.ArgumentParser(description="Verify OOD split: train/val/test disjoint by psf_id")
    ap.add_argument("--config", type=str, default="configs/data_simulation.yaml",
                    help="Path to yaml (used for scatter_manifest, scatter_split_ratio, scatter_split_seed)")
    ap.add_argument("--manifest", type=str, default=None,
                    help="Override: manifest CSV path (if set, ignores config)")
    ap.add_argument("--ratios", type=float, nargs=3, default=None,
                    help="Override: e.g. 0.8 0.1 0.1")
    ap.add_argument("--seed", type=int, default=None, help="Override: scatter_split_seed")
    args = ap.parse_args()

    if args.manifest:
        manifest_path = args.manifest
        ratios = args.ratios or [0.8, 0.1, 0.1]
        seed = args.seed if args.seed is not None else 2026
    else:
        config_path = Path(__file__).resolve().parent / args.config
        if not config_path.exists():
            print(f"[ERROR] Config not found: {config_path}")
            sys.exit(1)
        with open(config_path, "r", encoding="utf-8-sig") as f:
            cfg = yaml.safe_load(f)
        data_cfg = cfg.get("data", {})
        manifest_path = data_cfg.get("scatter_manifest", "")
        if not manifest_path or not Path(manifest_path).exists():
            print(f"[ERROR] scatter_manifest not set or file missing: {manifest_path}")
            sys.exit(1)
        ratios = args.ratios or data_cfg.get("scatter_split_ratio", [0.8, 0.1, 0.1])
        seed = args.seed if args.seed is not None else int(data_cfg.get("scatter_split_seed", cfg.get("seed", 2026)))

    meta = _read_scatter_manifest_csv(manifest_path)
    psf_ids = [m["psf_id"] for m in meta]
    if not psf_ids:
        print("[ERROR] No rows in manifest.")
        sys.exit(1)

    split_map = _split_domains_hash(psf_ids, ratios, seed)
    train_ids = sorted(k for k, v in split_map.items() if v == "train")
    val_ids = sorted(k for k, v in split_map.items() if v == "val")
    test_ids = sorted(k for k, v in split_map.items() if v == "test")

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    print("=" * 60)
    print("OOD 划分验证（与 data.py 使用相同 hash 逻辑）")
    print("=" * 60)
    print(f"  manifest: {manifest_path}")
    print(f"  ratios:   {ratios} (train/val/test)")
    print(f"  seed:     {seed}")
    print(f"  total:    {len(psf_ids)} domains")
    print()
    print(f"  train:   n={len(train_ids)}  {train_ids[:5]}{'...' if len(train_ids) > 5 else ''}")
    print(f"  val:     n={len(val_ids)}  {val_ids[:5]}{'...' if len(val_ids) > 5 else ''}")
    print(f"  test:    n={len(test_ids)}  {test_ids[:5]}{'...' if len(test_ids) > 5 else ''}")
    print()

    ok = True
    if train_set & val_set:
        print("[FAIL] train ∩ val 非空:", train_set & val_set)
        ok = False
    if train_set & test_set:
        print("[FAIL] train ∩ test 非空:", train_set & test_set)
        ok = False
    if val_set & test_set:
        print("[FAIL] val ∩ test 非空:", val_set & test_set)
        ok = False
    if train_set | val_set | test_set != set(psf_ids):
        print("[FAIL] train ∪ val ∪ test 与 manifest 不一致")
        ok = False

    if ok:
        print("[OK] train / val / test 两两无交，且并集为全部 psf_id。")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
