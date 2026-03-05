# B0B1：桶测量去噪与 OOD 泛化

本项目实现 **单像素/桶测量（Bucket Measurement）** 的物理仿真、去噪网络训练与 **分布外（OOD）散射泛化** 评估。核心流程：Hadamard 照明 + 散射（CGRF-PSF）→ 带噪声桶信号 → 1D 去噪网络 → 干净桶信号 → Hadamard 反投影重建图像。

---

## 目录结构概览

```
B0B1/
├── bucket_denoise_OOD/     # 去噪模型训练与测试（OOD 按 PSF 划分）
│   ├── configs/            # YAML 配置
│   ├── src/                # 数据、模型、训练、测试、损失、工具
│   ├── recon_hadamard.py   # Hadamard 反投影重建
│   ├── recon_from_saved_curves.py  # 从保存的曲线重建图像
│   └── requirements.txt
│
├── generalize_data/        # 数据与照明生成（Hadamard、散射库、离线桶）
│   ├── generate_hadamard.py       # 生成 64×64 Hadamard 差分模式
│   ├── generate_scatter_bank.py   # 批量生成多 PSF 散射照明库
│   ├── build_scatter_manifest.py  # 一键：散射库 + 合并为 manifest.csv
│   ├── merge_meta_to_manifest.py  # 将 meta_train/test.csv 合并为 manifest.csv
│   ├── scatter_illumination_symm.py  # 单 PSF 散射照明
│   ├── cgrf_psf.py         # CGRF 点扩散函数生成
│   ├── generate_bucket_pipeline.py   # 离线桶信号生成（固定照明）
│   ├── datasets/          # 数据集加载（MNIST/CIFAR/Tiny-ImageNet）
│   ├── scatter/            # scatter manifest：manifest.csv（CSV 格式，供 OOD 划分）
│   ├── scatter_bank/       # build_scatter_manifest 默认输出（train/*.npz, test/*.npz, meta_*.csv）
│   └── hadamard64_diff/    # Hadamard npz + projection_order.csv
│
└── README.md              # 本文件
```

---

## 一、generalize_data：数据与照明生成

### 1.1 Hadamard 模式（64×64，去 DC 共 4095 行）

```bash
cd generalize_data
python generate_hadamard.py
# 输出：hadamard64_diff/hadamard64_diff_patterns.npz, projection_order.csv
# npz 含 patterns_plus, patterns_minus (K,64,64)，K=4095
```

### 1.2 CGRF-PSF 与散射照明

- **单 PSF 散射**：`scatter_illumination_symm.py`  
  读入 Hadamard npz + 一个 PSF npz，计算 S_plus/S_minus（对称边界卷积），写出 `scattered_illumination_symm.npz`。

- **散射库（多 PSF，供 OOD）**：`generate_scatter_bank.py`  
  - 按 weak/medium/strong 三档采样 (ksize, sigma_c, mu, sigma2)，用 `cgrf_psf.py` 生成 PSF；  
  - 对每个 PSF 用 Hadamard 算 S_plus/S_minus，保存到 `train/`、`test/`；  
  - 输出 `meta_train.csv`、`meta_test.csv`（可据此整理为 scatter manifest）。

```bash
python generate_scatter_bank.py --hadamard_npz path/to/hadamard64_diff_patterns.npz \
  --out_root path/to/scatter_bank --n_train 20 --n_test 4 --seed 2026
```

### 1.3 散射库 + 单一大 Manifest（OOD 用）

训练/测试按 **PSF 域** 严格划分，互不重叠。推荐用 **一键脚本** 生成散射库并得到 manifest：

```bash
cd generalize_data
# 需先有 Hadamard：python generate_hadamard.py
python build_scatter_manifest.py --n_train 20 --n_test 4
# 会在 scatter_bank/ 下生成 train/*.npz、test/*.npz 及 meta_train.csv、meta_test.csv，
# 并合并为 scatter/manifest.csv
```

- **仅合并已有 meta**（已跑过 generate_scatter_bank）：  
  `python build_scatter_manifest.py --no-generate --out_root scatter_bank --manifest scatter/manifest.csv`  
  或直接：`python merge_meta_to_manifest.py --meta_dir scatter_bank --out_manifest scatter/manifest.csv`

Manifest 使用 **CSV 格式**，文件名为 `generalize_data/scatter/manifest.csv`，列：`psf_id,path,ksize,sigma_c,mu,sigma2,seed`。  
`bucket_denoise_OOD` 的 `data_simulation.yaml` 中通过 `scatter_manifest` 指向该 CSV。**train/val/test 三份由 `data.py` 在运行时对 manifest 内所有 psf_id 做 hash 划分**（`scatter_split_ratio` 如 [0.8, 0.1, 0.1]），无需在生成阶段单独建 val 目录或 npz。

### 1.4 离线桶信号（可选）

`generate_bucket_pipeline.py`：指定数据集、照明 npz、K、散射档位、噪声预设，批量生成 B_diff（及可选 B_plus/B_minus）分片，用于固定照明实验。  
`run_bucket_pipeline.ps1` 为 PowerShell 批量脚本（注意其中路径需与当前环境一致）。

---

## 二、bucket_denoise_OOD：去噪训练与测试

### 2.1 数据流（在线仿真）

- **BucketDataset**（`src/data.py`）：  
  - 读 GT 图像（MNIST/CIFAR 等，来自 `generalize_data/datasets`）；  
  - 读 Hadamard 全量 P_diff 与 scatter manifest；  
  - 按 `scatter_split_*` 将 PSF 划分为 train/val/test（OOD）；  
  - 每个样本随机选一个 domain（一个 scatter npz），取 S_plus/S_minus，与 Hadamard 同行索引子集 P_diff；  
  - 物理：`b_clean = P_diff @ O`，`b_scat = S_plus @ O - S_minus @ O`，再施加增益漂移、本底、泊松、读出噪声 → `b_real`；  
  - 返回 `b_real`、`b_clean`、`hadamard_idx`、`psf_id`、`noise_stats` 等。

### 2.2 模型与训练

- **NAFUNet1D_Cond**（`src/model.py`）：1D 条件 U-Net（NAFBlock + FiLM），输入 (B,1,M)，输出残差去噪；条件来自 StatsEncoder1D 的嵌入。  
- **训练**（`src/train.py`）：Charbonnier + Pearson 相关 + STFT 损失；可选 MADNorm、EMA；序列 pad 到 `M_target`。  
- **配置**：`configs/data_simulation.yaml`（data_root、dataset_name、M/M_target、hadamard_npz、scatter_manifest、noise_params、model/train/loss/log）。

```bash
cd bucket_denoise_OOD
pip install -r requirements.txt
python -m src.train --config configs/data_simulation.yaml
```

### 2.3 测试与重建

- **测试**（`src/test.py`）：加载 ckpt，在 test 集上算 MSE/SNR/PSNR/corr，按 `scatter_domain`、`psf_id`、sigma_r/log10_alpha 分箱统计，保存 top-k 最差曲线为 `.npy`（含 b_real/pred/b_clean、meta、hadamard_idx）。

```bash
python -m src.test --ckpt runs/sim_m1024_psfOOD/best.pt --out_dir test_outputs
```

- **从曲线重建图像**：`recon_from_saved_curves.py` 读 test 输出的 `.npy`，用 `recon_hadamard.py` 的 `load_hadamard_pdiff_full` + `recon_from_bucket_torch` 得到 real/pred/clean 图像并保存 PNG。

---

## 三、关键文件说明

| 路径 | 作用 |
|------|------|
| `bucket_denoise_OOD/recon_hadamard.py` | 加载 Hadamard npz（兼容多种 key 名），P_diff 反投影；minmax/zscore 归一化 |
| `bucket_denoise_OOD/src/data.py` | BucketDataset：manifest 读 CSV、按 psf_id hash 划分、在线散射+噪声 |
| `bucket_denoise_OOD/configs/data_simulation.yaml` | 数据/模型/训练/损失/日志；scatter_manifest 指向 CSV |
| `generalize_data/datasets/datasets_loader.py` | get_dataset_and_loaders(mnist/cifar10/cifar100/tiny)，灰度 64×64 |
| `generalize_data/generate_scatter_bank.py` | 多 PSF 散射库 + meta csv，便于生成 manifest |

---

## 四、依赖与运行注意

- **Python**：建议 3.9+；`bucket_denoise_OOD/requirements.txt`：torch, numpy, pyyaml, tqdm, tensorboard。  
- **路径**：YAML 中 `data_root`、`hadamard_npz`、`scatter_manifest` 需与当前机器一致；manifest 中 path 为绝对路径更稳妥。  
- **Scatter manifest**：配置使用 `generalize_data/scatter/manifest.csv`（CSV 格式，列：psf_id, path, ksize, sigma_c, mu, sigma2, seed）。若曾用 `manifest.JSON`，可删除旧文件，统一使用 `manifest.csv`。

---

## 五、下一步建议（1234568已完成）

### 5.1 配置与数据

1. **统一 manifest 与配置**  
   - 将 `scatter/manifest.JSON` 改为 `manifest.csv`（或保留扩展名但在 README 中说明格式为 CSV），并在 `data_simulation.yaml` 中指向正确路径。  
   - 确认 manifest 中每一行的 path 指向的 npz 存在，且含 `S_plus`、`S_minus`，行数与 Hadamard 一致（如 4095）。

2. **补全 scatter 库与 manifest**（已提供脚本）  
   - 运行 `generalize_data/build_scatter_manifest.py`：会先执行 `generate_scatter_bank.py` 在 `scatter_bank/` 下生成 **两池** npz（`train/*.npz` 与 `test/*.npz`）及 meta_train.csv、meta_test.csv，再合并为**单一大** `scatter/manifest.csv`（列：psf_id, path, ksize, sigma_c, mu, sigma2, seed）。  
   - **不需要单独生成 val**：`data.py` 读取该 manifest 后，对其中**所有** psf_id 按 hash + `scatter_split_ratio`（如 [0.8, 0.1, 0.1]）在运行时划分为 train/val/test，即 val、test 共用同一批 npz 路径的子集。  
   - `data_simulation.yaml` 中 `scatter_manifest` 指向该 manifest 即可。  
   - 若已有 meta 仅需合并：`python merge_meta_to_manifest.py --meta_dir scatter_bank --out_manifest scatter/manifest.csv`。

### 5.2 训练与评估

3. **验证 OOD 划分**  
   - 在 `test.py` 或单独脚本中：加载 manifest，用与 `data.py` 相同的 `_split_domains_hash(psf_ids, ratios, seed)`，打印 train/val/test 的 psf_id 集合，确认三者无交。

4. **EMA 与验证集**  
   - `train.py` 中已建 EMA，但验证时未使用 EMA 权重；建议在验证/保存 best 时用 EMA 权重（例如 `ema.apply_to(model)` 再跑 val，再恢复），或保存 checkpoint 时同时写 `ema` 供 test 用 `--use_ema`。

5. **测试脚本支持 --config 与 --use_ema**  
   - 若希望通过外部 yaml 覆盖部分配置（如 data_root），可在 `test.py` 的 `parse_args` 中增加 `--config`，加载 yaml 并与 ckpt["cfg"] 做浅层 merge。  
   - 在 `test.py` 中若 ckpt 含 `ema`，则支持 `--use_ema` 加载 EMA 权重（你已有注释思路，可补全实现）。

### 5.3 重建与可视化

6. **recon_from_saved_curves 路径与数量**  
   - 当前 `recon_from_saved_curves.py` 里 hadamard_npz、in_dir、out_dir 为写死路径，且只处理前 50 个 npy；建议改为命令行参数（--hadamard_npz, --curves_dir, --out_dir, --max_n），便于不同实验复用。

7. **图像质量指标**  (已完成)
   - 若需在重建图像空间评估：在 `recon_from_saved_curves.py` 或单独脚本中，对 real/pred/clean 重建图与 GT 算 PSNR/SSIM（需从 test 的 npy 或 dataset 拿到 GT），便于写论文/报告。
cd e:\B0B1\bucket_denoise_OOD
python recon_from_saved_curves.py ^
  --hadamard_npz E:/B0B1/generalize_data/hadamard64_diff/hadamard64_diff_patterns.npz ^
  --curves_dir  test_outputs/curves ^
  --out_dir     test_outputs/recon_imgs ^
  --max_n       100
### 5.4 代码与可复现性

8. **data.py 中 eta 从 cfg 读取**（已修复）  
   - `eta` 是全局光照强度缩放因子，在 `_get_scatter` 里会对 S_plus/S_minus 做 `* self.eta`。已在 `_load_illumination_matrices` 中增加 `self.eta = float(data_cfg.get("eta", 1.0))`，与 yaml 中 `eta: 1.0` 一致。

9. **固定种子与多 worker**  （未完成）
   - 训练时若需完全可复现，注意 DataLoader 的 `generator=g` 与 `worker_init_fn=seed_worker` 已存在；Dataset 内 `self.rng = np.random.default_rng()` 不固定种子，以便多 worker 时每个样本噪声不同；若希望单 worker 可复现，可改为基于 `cfg["data"]["seed"]` 和 `worker_id` 的种子。

10. **文档与引用**  （未完成）
    - 在 README 中补充：如何从零生成 Hadamard → scatter 库 → manifest → 训练 → 测试 → 重建的**完整命令示例**（含当前目录与路径假设）。  
    - 若论文/报告中使用 CGRF、Hadamard 或 NAF 结构，可在 README 或代码注释中注明引用与超参来源。

按上述顺序做 1、2、8 即可快速跑通一版 OOD 训练与测试；3、4、5 提升评估与复现；6、7 增强分析与可视化；9、10 提升可维护性与可复现性。