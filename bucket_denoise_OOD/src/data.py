# # src/data.py
# import numpy as np
# import torch
# from torch.utils.data import Dataset
#
# class BucketDataset(Dataset):
#     def __init__(self, cfg, split="train"):
#         self.cfg = cfg
#         self.split = split
#         self.mode = cfg["data"]["mode"]
#         self.M = cfg["data"]["M"]
#
#         if self.mode == "npy":
#             # TODO: load npy paths from cfg
#             pass
#         else:
#             self.size = cfg["data"]["train_size"] if split == "train" else cfg["data"]["val_size"]
#
#     def __len__(self):
#         return self.size
#
#     def __getitem__(self, idx):
#         if self.mode == "simulate":
#             # TODO: replace with your simulation
#             M = self.M
#             mu = np.random.uniform(*self.cfg["data"]["mu_range"])
#             sigma = np.random.uniform(*self.cfg["data"]["sigma_range"])
#             logvar = np.log(sigma**2 + 1e-12)
#
#             # placeholder demo
#             b_clean = np.random.randn(M).astype(np.float32)
#             noise = (mu + sigma * np.random.randn(M)).astype(np.float32)
#             b_real = b_clean + noise
#
#             return {
#                 "b_real": torch.from_numpy(b_real),
#                 "b_clean": torch.from_numpy(b_clean),
#                 "mu": torch.tensor([mu], dtype=torch.float32),
#                 "logvar": torch.tensor([logvar], dtype=torch.float32),
#             }
#         else:
#             # TODO: read from npy
#             raise NotImplementedError

from collections import OrderedDict
import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

import csv
import hashlib

def _read_scatter_manifest_csv(manifest_path: str):
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            # 规范化字段
            rows.append({
                "psf_id": str(r["psf_id"]),
                "path": str(r["path"]),
                "ksize": int(r.get("ksize", 0) or 0),
                "sigma_c": float(r.get("sigma_c", 0.0) or 0.0),
                "mu": float(r.get("mu", 0.0) or 0.0),
                "sigma2": float(r.get("sigma2", 0.0) or 0.0),
                "seed": int(r.get("seed", 0) or 0),
            })
    return rows

def _split_domains_hash(psf_ids, ratios, seed: int):
    """
    Deterministic split by hashing (psf_id + seed).
    ratios: [train, val, test] sum to 1
    return: dict psf_id -> split_name
    """
    r_train, r_val, r_test = ratios
    assert abs((r_train + r_val + r_test) - 1.0) < 1e-6

    mapping = {}
    for pid in psf_ids:
        key = f"{pid}|{seed}".encode("utf-8")
        h = hashlib.md5(key).hexdigest()
        u = int(h[:8], 16) / float(16**8)  # [0,1)
        if u < r_train:
            mapping[pid] = "train"
        elif u < r_train + r_val:
            mapping[pid] = "val"
        else:
            mapping[pid] = "test"
    return mapping


# --- Path Setup to locate datasets_loader ---
# 定位 datasets_loader.py
# 假设结构:
# B0B1/
#   data/
#     datasets/
#       datasets_loader.py
#   bucket_denoise/
#     src/
#       data.py (当前文件)
CURRENT_FILE = Path(__file__).resolve()
# 向上回溯找到 B0B1 根目录
# src -> bucket_denoise -> B0B1 (回溯3级: parent.parent.parent ? 视具体层级而定)
# 更稳妥的方式是直接添加 config 中的 data_root，因为我们知道那里有 datasets_loader.py
def setup_import_path(cfg_data_root):
    data_root_path = Path(cfg_data_root)
    if str(data_root_path) not in sys.path:
        sys.path.append(str(data_root_path))

# 注意：BucketDataset 初始化是在 Dataset 实例化时，
# 但 import 通常需要在类定义之前。
# 如果你无法在文件顶层确定 data_root，建议在运行脚本 (e.g. train.py) 的入口处
# 将 B0B1/data/datasets 添加到 sys.path。


class BucketDataset(Dataset):
    """
    基于物理模型的在线仿真 Dataset。

    功能:
    1. 加载 Ground Truth 图像数据集 (MNIST/CIFAR 等)。
    2. 加载光场照明模式 (Hadamard/Scattering)。
    3. 在 __getitem__ 中实时执行:
       O -> (Matrix Mult) -> b_scat -> (Physics Noise) -> b_real
    """
    """
    def __init__(self, cfg, split="train"):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.dataset_name = cfg["data"]["dataset_name"]  # e.g. 'mnist'
        self.root_dir = cfg["data"]["data_root"]  # e.g. '/path/to/datasets'

        # 1. 加载基础图像数据集 (Ground Truth)
        # 我们只需要 Dataset 对象，不需要 DataLoader
        splits_ds, _ = get_dataset_and_loaders(
            self.dataset_name,
            root=self.root_dir,
            batch_size=1,
            seed=cfg["data"].get("seed", 42)
        )

        if split == "train":
            self.source_dataset = splits_ds.train
        elif split == "val":
            self.source_dataset = splits_ds.val
        else:
            self.source_dataset = splits_ds.test

        # 2. 加载光场矩阵 (Illumination Patterns)
        self.K = cfg["data"]["M"]  # 测量数 M (或 K)
        self._load_illumination_matrices(cfg)

        # 3. 噪声参数范围预加载
        # 假设 cfg['data']['noise_params'] 包含范围，例如 [min, max]
        self.noise_cfg = cfg["data"].get("noise_params", {})
        self.rng = np.random.default_rng(cfg["data"].get("seed", 42))

        print(f"[BucketDataset] Initialized {split} set. "
              f"Size: {len(self.source_dataset)}, K: {self.K}, "
              f"Physics Mode: On-the-fly Simulation")
    """

    def __init__(self, cfg, split="train"):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.dataset_name = cfg["data"]["dataset_name"]
        self.root_dir = cfg["data"]["data_root"]

        # 让 Python 能找到 datasets_loader.py
        setup_import_path(self.root_dir)

        # 延迟导入（确保 sys.path 已更新）
        from datasets_loader import get_dataset_and_loaders

        # 1) 加载基础图像数据集
        splits_ds, _ = get_dataset_and_loaders(
            self.dataset_name,
            root=self.root_dir,
            batch_size=1,
            seed=cfg["data"].get("seed", 42)
        )

        if split == "train":
            self.source_dataset = splits_ds.train
        elif split == "val":
            self.source_dataset = splits_ds.val
        else:
            self.source_dataset = splits_ds.test

        # 2) 加载照明矩阵
        self.K = cfg["data"]["M"]
        self._load_illumination_matrices(cfg)

        # ---- strict OOD: split PSFs by manifest (train/val/test are disjoint) ----
        data_cfg = cfg["data"]
        if data_cfg.get("scatter_manifest", ""):
            ratios = data_cfg.get("scatter_split_ratio", [0.8, 0.1, 0.1])
            seed = int(data_cfg.get("scatter_split_seed", cfg.get("seed", 2026)))
            method = str(data_cfg.get("scatter_split_method", "hash"))

            psf_ids = [m["psf_id"] for m in self.scatter_meta]
            if method == "hash":
                split_map = _split_domains_hash(psf_ids, ratios, seed)
            else:
                # 简单 shuffle 划分（可选）
                rng = np.random.default_rng(seed)
                order = np.array(psf_ids, dtype=object)
                rng.shuffle(order)
                n = len(order)
                n_tr = int(n * ratios[0])
                n_va = int(n * ratios[1])
                tr_set = set(order[:n_tr])
                va_set = set(order[n_tr:n_tr + n_va])
                te_set = set(order[n_tr + n_va:])
                split_map = {pid: ("train" if pid in tr_set else "val" if pid in va_set else "test") for pid in psf_ids}

            keep = []
            keep_meta = []
            for m in self.scatter_meta:
                if split_map[m["psf_id"]] == self.split:
                    keep.append(m["path"])
                    keep_meta.append(m)

            # 可选：限制 domain 数量（调试用）
            max_dom = int(data_cfg.get("scatter_max_domains", 0))
            if max_dom > 0:
                keep = keep[:max_dom]
                keep_meta = keep_meta[:max_dom]

            self.scatter_paths = keep
            self.scatter_meta = keep_meta

            if len(self.scatter_paths) == 0:
                raise RuntimeError(f"No scatter domains left for split='{self.split}'. Check ratios/manifest.")

            print(
                f"[ScatterSplit] split={self.split}, n_domains={len(self.scatter_paths)} (method={method}, seed={seed}, ratios={ratios})")

        # 3) 噪声参数与 RNG
        self.noise_cfg = cfg["data"].get("noise_params", {})

        # # ⚠️ 这里后续建议按 worker_id 变 seed（否则多 worker 会重复噪声）
        # self.rng = np.random.default_rng(cfg["data"].get("seed", 42))
        self.rng = np.random.default_rng()  # 不固定 seed

        print(f"[BucketDataset] Initialized {split} set. "
              f"Size: {len(self.source_dataset)}, K: {self.K}, "
              f"Physics Mode: On-the-fly Simulation")

        print("[ScatterSplit] example psf_ids:", [m["psf_id"] for m in self.scatter_meta[:3]])

    # def _load_illumination_matrices(self, cfg):
    #     """
    #     加载并预处理照明矩阵。
    #     为了物理准确性，我们需要:
    #     - P_diff: 用于快速计算 b_clean (P^+ - P^-)
    #     - S_plus, S_minus: 用于计算 b_scat 的正负分量，以便正确施加泊松噪声
    #     """
    #     # 路径配置
    #     hadamard_path = cfg["data"]["hadamard_npz"]
    #     scatter_path = cfg["data"]["scatter_illumination_symm_npz"]
    #
    #     # 加载 Hadamard (P)
    #     try:
    #         h_data = np.load(hadamard_path)
    #
    #         # 兼容不同命名
    #         cand_pairs = [
    #             ("P_plus", "P_minus"),
    #             ("H_plus", "H_minus"),
    #             ("patterns_plus", "patterns_minus"),  # ✅ 你的文件
    #             ("plus", "minus"),
    #             ("Hp", "Hm"),
    #         ]
    #
    #         P_plus = P_minus = None
    #         for kp, km in cand_pairs:
    #             if kp in h_data.files and km in h_data.files:
    #                 P_plus, P_minus = h_data[kp], h_data[km]
    #                 print(f"[Hadamard] Using keys: {kp}, {km}")
    #                 break
    #
    #         if P_plus is None:
    #             raise KeyError(f"Hadamard keys not found. Available keys: {h_data.files}")
    #
    #     except Exception as e:
    #         raise RuntimeError(f"Failed to load Hadamard patterns from {hadamard_path}: {e}")
    #
    #     # 加载 Scattering (S)
    #     try:
    #         s_data = np.load(scatter_path)
    #         S_plus, S_minus = s_data['S_plus'], s_data['S_minus']
    #     except Exception as e:
    #         raise RuntimeError(f"Failed to load Scattering patterns from {scatter_path}: {e}")
    #
    #     # 截断到 K 个测量值 & 展平 (Flatten)
    #     # 形状变换: (K, 64, 64) -> (K, 4096)
    #     K = self.K
    #
    #     # --- Clean Pattern (P) ---
    #     # 对于 Clean 信号，我们只需要最终的差分结果，所以预计算 P_diff 以节省计算
    #     P_p = P_plus[:K].reshape(K, -1).astype(np.float32)
    #     P_m = P_minus[:K].reshape(K, -1).astype(np.float32)
    #     self.P_diff = torch.from_numpy(P_p - P_m)  # (K, 4096)
    #
    #     # --- Scattering Pattern (S) ---
    #     # 对于 Scat 信号，我们需要应用泊松噪声，必须保留正负分量
    #     # 形状: (K, 4096)
    #     self.S_plus = torch.from_numpy(S_plus[:K].reshape(K, -1).astype(np.float32))
    #     self.S_minus = torch.from_numpy(S_minus[:K].reshape(K, -1).astype(np.float32))
    #
    #     # 归一化系数 (Global Illumination Scale)
    #     self.eta = cfg["data"].get("eta", 1.0)
    #     self.S_plus *= self.eta
    #     self.S_minus *= self.eta
    def _load_illumination_matrices(self, cfg):
        data_cfg = cfg["data"]
        self.K = int(data_cfg["M"])  # 目标采样数：1024/2048/4095

        # 采样策略
        self.sampling_mode = data_cfg.get("sampling_mode", "first")
        self.sampling_seed = int(data_cfg.get("sampling_seed", 2026))

        hadamard_path = data_cfg["hadamard_npz"]

        # scatter paths
        # ---- scatter paths source priority: manifest > list > single ----
        self.scatter_meta = None  # list of dict, aligned with scatter_paths
        if "scatter_manifest" in data_cfg and data_cfg["scatter_manifest"]:
            manifest = data_cfg["scatter_manifest"]
            meta_all = _read_scatter_manifest_csv(manifest)
            # 先按 psf_id 排序保证稳定（hash split 不依赖顺序，但日志更一致）
            meta_all = sorted(meta_all, key=lambda x: x["psf_id"])
            self.scatter_meta = meta_all
            self.scatter_paths = [m["path"] for m in meta_all]

        elif "scatter_npz_list" in data_cfg and data_cfg["scatter_npz_list"]:
            self.scatter_paths = list(data_cfg["scatter_npz_list"])
            # 没有 meta，就用占位
            self.scatter_meta = [
                {"psf_id": str(i), "path": p, "ksize": 0, "sigma_c": 0.0, "mu": 0.0, "sigma2": 0.0, "seed": 0}
                for i, p in enumerate(self.scatter_paths)]

        elif "scatter_illumination_symm_npz" in data_cfg:
            p = data_cfg["scatter_illumination_symm_npz"]
            self.scatter_paths = [p]
            self.scatter_meta = [
                {"psf_id": "0", "path": p, "ksize": 0, "sigma_c": 0.0, "mu": 0.0, "sigma2": 0.0, "seed": 0}]
        else:
            raise KeyError("Missing scatter paths in yaml (need scatter_manifest or scatter_npz_list).")

        # ---- load hadamard ----
        h_data = np.load(hadamard_path)
        cand_pairs = [
            ("patterns_plus", "patterns_minus"),
            ("P_plus", "P_minus"),
            ("H_plus", "H_minus"),
            ("plus", "minus"),
            ("Hp", "Hm"),
        ]
        P_plus = P_minus = None
        for kp, km in cand_pairs:
            if kp in h_data.files and km in h_data.files:
                P_plus, P_minus = h_data[kp], h_data[km]
                print(f"[Hadamard] Using keys: {kp}, {km}")
                break
        if P_plus is None:
            raise KeyError(f"Hadamard keys not found. Available keys: {h_data.files}")

        # 你已经验证过：这里 Npat = 4095（去 DC）
        self.Npat = int(P_plus.shape[0])
        if self.K > self.Npat:
            raise ValueError(f"Requested K={self.K} but hadamard has only Npat={self.Npat} rows.")

        # 预计算全量 Pdiff_full: (Npat,4096)
        Pp = P_plus.reshape(self.Npat, -1).astype(np.float32)
        Pm = P_minus.reshape(self.Npat, -1).astype(np.float32)
        self.P_diff_full = torch.from_numpy(Pp - Pm)  # CPU tensor

        # ---- fixed_per_run：预先固定一组 idxs（整个实验一致）----
        if self.sampling_mode == "fixed_per_run":
            rng = np.random.default_rng(self.sampling_seed)
            self.fixed_idxs = rng.choice(self.Npat, size=self.K, replace=False).astype(np.int64)
        else:
            self.fixed_idxs = None

        # 全局光照强度（Poisson SNR 等）
        self.eta = float(data_cfg.get("eta", 1.0))
        # scatter cache
        self._scatter_cache = OrderedDict()
        self._scatter_cache_max = int(data_cfg.get("scatter_cache_max", 0))

        print(f"[Init] K={self.K}, Npat={self.Npat}, sampling_mode={self.sampling_mode}, eta={self.eta}")

    def _get_scatter(self, domain_id: int):
        # ---- LRU cache hit ----
        if domain_id in self._scatter_cache:
            S_plus, S_minus = self._scatter_cache.pop(domain_id)
            self._scatter_cache[domain_id] = (S_plus, S_minus)  # move to end (most recently used)
            return S_plus, S_minus

        # ---- load from disk ----
        scatter_path = self.scatter_paths[domain_id]
        s_data = np.load(scatter_path)

        S_plus_np = s_data["S_plus"].astype(np.float32)
        S_minus_np = s_data["S_minus"].astype(np.float32)

        if S_plus_np.ndim == 3:
            S_plus_np = S_plus_np.reshape(S_plus_np.shape[0], -1)
            S_minus_np = S_minus_np.reshape(S_minus_np.shape[0], -1)

        Nscat = int(S_plus_np.shape[0])
        if Nscat != self.Npat:
            raise ValueError(
                f"Scatter rows Nscat={Nscat} != Hadamard rows Npat={self.Npat}. "
                f"Please ensure scatter file generated from same hadamard patterns."
            )

        S_plus = torch.from_numpy(S_plus_np) * self.eta
        S_minus = torch.from_numpy(S_minus_np) * self.eta

        # ---- LRU insert + eviction ----
        if self._scatter_cache_max > 0:
            self._scatter_cache[domain_id] = (S_plus, S_minus)
            while len(self._scatter_cache) > self._scatter_cache_max:
                self._scatter_cache.popitem(last=False)  # pop least recently used
        return S_plus, S_minus

    # def _sample_noise_params(self):
    #     """
    #     从配置的范围中随机采样噪声参数。
    #     返回字典: {sigma_g, b0, b_drift, alpha, sigma_r, ...}
    #     """
    #     # 默认值 (clean)
    #     params = {
    #         "sigma_g": 0.0, "b0": 0.0, "b_drift_std": 0.0,
    #         "alpha": 0.0, "sigma_r": 0.0, "quant_bits": 0
    #     }
    #
    #     nc = self.noise_cfg
    #
    #     # 辅助函数: 如果是 list/tuple 则视为 [min, max] 进行均匀采样，否则视为固定值
    #     def get_val(key, default=0.0):
    #         val = nc.get(key, default)
    #         if isinstance(val, (list, tuple)):
    #             return float(self.rng.uniform(val[0], val[1]))
    #         return float(val)
    #
    #     # 采样各个物理参数
    #     # Read Noise (Gaussian)
    #     params["sigma_r"] = get_val("sigma_read_range", 0.0)
    #     # Shot Noise (Poisson scaling factor, alpha = 1/scale in some papers, or photon count level)
    #     # 这里沿用 generate_bucket_pipeline.py 的定义: alpha 越大光子数越多，噪声相对越小?
    #     # 检查参考代码: lam = Bp * alpha -> Poisson(lam) -> / alpha.
    #     # 此时 SNR 正比于 sqrt(alpha). alpha=0 意味着无泊松噪声(代码逻辑跳过).
    #     params["alpha"] = get_val("poisson_alpha_range", 0.0)
    #
    #     # Gain Drift
    #     params["sigma_g"] = get_val("gain_sigma_range", 0.0)
    #
    #     # Background
    #     params["b0"] = get_val("bg_c_range", 0.0)
    #
    #     return params
    def _sample_noise_params(self):
        params = {"sigma_g": 0.0, "b0": 0.0, "b_drift_std": 0.0,
                  "alpha": 0.0, "sigma_r": 0.0, "quant_bits": 0}
        nc = self.noise_cfg

        def get_val(key, default=0.0):
            val = nc.get(key, default)
            if isinstance(val, (list, tuple)):
                return float(self.rng.uniform(val[0], val[1]))
            return float(val)

        # --- Read noise ---
        if "sigma_read_log10_range" in nc:
            lo, hi = nc["sigma_read_log10_range"]
            log10_sigma = float(self.rng.uniform(lo, hi))
            params["sigma_r"] = 10.0 ** log10_sigma
        else:
            params["sigma_r"] = get_val("sigma_read_range", 0.0)

        # --- Poisson alpha ---
        if "poisson_log10_alpha_range" in nc:
            lo, hi = nc["poisson_log10_alpha_range"]
            log10_alpha = float(self.rng.uniform(lo, hi))
            params["alpha"] = 10.0 ** log10_alpha
        else:
            params["alpha"] = get_val("poisson_alpha_range", 0.0)

        # --- Gain / Background ---
        params["sigma_g"] = get_val("gain_sigma_range", 0.0)
        params["b0"] = get_val("bg_c_range", 0.0)

        return params

    def _apply_physics_noise(self, Bp, Bm, params):
        """
        基于 generate_bucket_pipeline.py 的逻辑复现物理噪声。
        输入 Bp, Bm 为 Tensor (K,)
        """
        # 转为 numpy 进行随机生成 (numpy 的随机生成器在某些分布上比 torch 方便，且参考代码是 numpy)
        # 为了性能，如果 Tensor 在 GPU，这里会有来回拷贝。建议 Dataset 保持在 CPU。
        Bp_np = Bp.numpy()
        Bm_np = Bm.numpy()
        K = Bp_np.shape[0]

        sigma_g = params["sigma_g"]
        b0 = params["b0"]
        b_drift = params["b_drift_std"]
        alpha = params["alpha"]
        sigma_r = params["sigma_r"]

        # 1. Gain Drift (Frame level or Line level? Reference assumes per-bucket independent if size=(K,))
        if sigma_g > 0:
            g_plus = self.rng.normal(1.0, sigma_g, size=(K,)).astype(np.float32)
            g_minus = self.rng.normal(1.0, sigma_g, size=(K,)).astype(np.float32)
            Bp_np *= g_plus
            Bm_np *= g_minus

        # 2. Background + Drift
        if b0 != 0 or b_drift != 0:
            drift_p = self.rng.normal(0.0, b_drift, size=(K,)).astype(np.float32) if b_drift > 0 else 0.0
            drift_m = self.rng.normal(0.0, b_drift, size=(K,)).astype(np.float32) if b_drift > 0 else 0.0
            Bp_np += (b0 + drift_p)
            Bm_np += (b0 + drift_m)

        # 3. Shot Noise (Poisson)
        # logical check: alpha > 0 enables poisson
        if alpha > 0:
            lam_p = np.clip(Bp_np * alpha, 0.0, None)
            lam_m = np.clip(Bm_np * alpha, 0.0, None)
            # numpy poisson does not support float lambda directly in older versions?
            # new generator rng.poisson does.
            Cp = self.rng.poisson(lam=lam_p).astype(np.float32)
            Cm = self.rng.poisson(lam=lam_m).astype(np.float32)
            Bp_np = Cp / alpha
            Bm_np = Cm / alpha

        # 4. Read Noise (Gaussian)
        if sigma_r > 0:
            Bp_np += self.rng.normal(0.0, sigma_r, size=(K,)).astype(np.float32)
            Bm_np += self.rng.normal(0.0, sigma_r, size=(K,)).astype(np.float32)

        return torch.from_numpy(Bp_np), torch.from_numpy(Bm_np)

    # 训练时的__len__
    def __len__(self):
        return len(self.source_dataset)

    def __getitem__(self, idx):
        gt_image, _ = self.source_dataset[idx]
        O_flat = gt_image.view(-1)

        # 选散射域（对应一个 PSF / 一个 scatter npz）
        domain_id = int(self.rng.integers(0, len(self.scatter_paths)))
        S_plus_full, S_minus_full = self._get_scatter(domain_id)

        # ===== 新增：取出该 domain 对应的 PSF 元信息（用于 test 分组分析）=====
        # 要求：self.scatter_meta 与 self.scatter_paths 对齐（同一个 domain_id）
        if hasattr(self, "scatter_meta") and self.scatter_meta is not None:
            meta = self.scatter_meta[domain_id]
            psf_id = meta.get("psf_id", str(domain_id))
            psf_params = torch.tensor([
                float(meta.get("ksize", 0)),
                float(meta.get("sigma_c", 0.0)),
                float(meta.get("mu", 0.0)),
                float(np.log10(float(meta.get("sigma2", 0.0)) + 1e-12)),
            ], dtype=torch.float32)  # (4,)
        else:
            psf_id = str(domain_id)
            psf_params = torch.zeros((4,), dtype=torch.float32)

        # ---- 关键：为该样本选择行索引 idxs ----
        if self.sampling_mode == "first":
            idxs = np.arange(self.K, dtype=np.int64)
        elif self.sampling_mode == "random_per_sample":
            idxs = self.rng.choice(self.Npat, size=self.K, replace=False).astype(np.int64)
        elif self.sampling_mode == "fixed_per_run":
            idxs = self.fixed_idxs
        else:
            raise ValueError(f"Unknown sampling_mode: {self.sampling_mode}")

        idxs_t = torch.from_numpy(np.array(idxs, dtype=np.int64))

        # 取子矩阵（Hadamard 与 Scatter 必须用同一 idxs）
        P_diff = self.P_diff_full.index_select(0, idxs_t)  # (K,4096)
        S_plus = S_plus_full.index_select(0, idxs_t)  # (K,4096)
        S_minus = S_minus_full.index_select(0, idxs_t)  # (K,4096)

        # clean bucket
        b_clean = torch.mv(P_diff, O_flat)  # (K,)

        # scatter buckets
        b_scat_p = torch.mv(S_plus, O_flat)  # (K,)
        b_scat_m = torch.mv(S_minus, O_flat)  # (K,)

        # noise
        noise_params = self._sample_noise_params()
        b_real_p, b_real_m = self._apply_physics_noise(b_scat_p, b_scat_m, noise_params)
        b_real = b_real_p - b_real_m  # (K,)

        stats_vec = torch.tensor([
            noise_params["sigma_r"],
            np.log10(noise_params["alpha"] + 1e-8)
        ], dtype=torch.float32)  # (2,)

        return {
            "b_real": b_real,
            "b_clean": b_clean,
            "gt_image": gt_image,
            "scatter_domain": torch.tensor(domain_id, dtype=torch.int64),
            "noise_stats": stats_vec,
            "hadamard_idx": torch.from_numpy(np.array(idxs, dtype=np.int64)),  # (K,)
            # ===== 新增字段 =====
            "psf_id": psf_id,  # str（DataLoader 会组成 list[str]）
            "psf_params": psf_params,  # (4,) float32：ksize, sigma_c, mu, log10(sigma2)
        }
