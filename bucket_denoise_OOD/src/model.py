import os
import random
import numpy as np
import torch
import torch.nn as nn

# 下面以 M_max=4096 为统一实现基准；训练时按 batch 内不同 M 做 pad/crop（更简单是每个 DataLoader 固定一个 M）。

# C1. 复现配置与随机种子
def set_global_seed(seed: int = 2026, deterministic: bool = True):
    # 保持原有逻辑，虽然全局已导入，这里保留以确保函数独立性或重置
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

# DataLoader worker 也要种子：
def seed_worker(worker_id):
    base_seed = torch.initial_seed() % 2**32
    np.random.seed(base_seed)
    random.seed(base_seed)

# C2. 序列归一化（median/MAD）
class MADNorm(torch.nn.Module):
    # x: (B, 1, M)
    # return x_norm, median, mad
    def forward(self, x, eps=1e-6):
        median = x.median(dim=-1, keepdim=True).values
        mad = (x - median).abs().median(dim=-1, keepdim=True).values
        x_norm = (x - median) / (mad + eps)
        return x_norm, median, mad

def inv_madnorm(x_norm, median, mad):
    return x_norm * (mad + 1e-6) + median

# C3. StatsEncoder：自条件（可选预测 mu/logvar）
class StatsEncoder1D(torch.nn.Module):
    def __init__(self, emb_dim=128, predict_stats=True):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(1, 32, kernel_size=9, stride=2, padding=4),
            torch.nn.GELU(),
            torch.nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            torch.nn.GELU(),
            torch.nn.Conv1d(64, 128, kernel_size=9, stride=2, padding=4),
            torch.nn.GELU(),
        )
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(128, emb_dim),
            torch.nn.GELU(),
            torch.nn.Linear(emb_dim, emb_dim),
        )
        self.predict_stats = predict_stats
        if predict_stats:
            self.head = torch.nn.Linear(emb_dim, 2)  # mu_hat, logvar_hat

    def forward(self, x):  # x: (B,1,M)
        h = self.conv(x)                     # (B,128,M/8)
        h = h.mean(dim=-1)                   # GlobalAvgPool -> (B,128)
        z = self.mlp(h)                      # (B,emb_dim)
        if self.predict_stats:
            mu_logvar = self.head(z)         # (B,2)
            return z, mu_logvar[:,0:1], mu_logvar[:,1:2]
        return z, None, None

# C4. FiLM：按 stage 生成 gamma/beta
class FiLM(torch.nn.Module):
    def __init__(self, emb_dim, channels_per_stage):
        super().__init__()
        self.to_gb = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(emb_dim, ch * 2),
            ) for ch in channels_per_stage
        ])

    def forward(self, z):
        # returns list of (gamma,beta), each: (B, C, 1)
        out = []
        for layer in self.to_gb:
            gb = layer(z)                 # (B, 2C)
            gamma, beta = gb.chunk(2, dim=-1)
            out.append((gamma.unsqueeze(-1), beta.unsqueeze(-1)))
        return out

# C5. NAFBlock-1D（核心）
#
# 简化版：Norm → 1x1 → depthwise k=9 → SimpleGate → 1x1 → residual + FFN residual
# 用 FiLM 调制 Norm 后特征。
class LayerNorm1D(torch.nn.Module):
    # x: (B,C,M), norm over channel C
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, c, 1))
        self.bias   = torch.nn.Parameter(torch.zeros(1, c, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias

class SimpleGate(torch.nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class NAFBlock1D(torch.nn.Module):
    def __init__(self, c, dw_kernel=9, expand=2):
        super().__init__()
        self.norm1 = LayerNorm1D(c)
        self.pw1   = torch.nn.Conv1d(c, c * expand, 1)
        self.dw    = torch.nn.Conv1d(c * expand, c * expand, dw_kernel,
                                     padding=dw_kernel//2, groups=c*expand)
        self.sg    = SimpleGate()
        self.pw2   = torch.nn.Conv1d((c * expand)//2, c, 1)

        self.norm2 = LayerNorm1D(c)
        self.ffn1  = torch.nn.Conv1d(c, c * expand, 1)
        self.ffn2  = torch.nn.Conv1d((c * expand)//2, c, 1)

        # learnable residual scales (NAFNet trick)
        self.beta  = torch.nn.Parameter(torch.zeros(1, c, 1))
        self.gamma = torch.nn.Parameter(torch.zeros(1, c, 1))

    def forward(self, x, film_gb=None):
        # film_gb: (gamma, beta) each (B,C,1) applied after norm1/norm2
        y = self.norm1(x)
        if film_gb is not None:
            g, b = film_gb
            y = y * (1 + g) + b

        y = self.pw1(y)
        y = self.dw(y)
        y = self.sg(y)
        y = self.pw2(y)
        x = x + y * self.beta

        y2 = self.norm2(x)
        if film_gb is not None:
            g, b = film_gb
            y2 = y2 * (1 + g) + b

        y2 = self.ffn1(y2)
        y2 = self.sg(y2)
        y2 = self.ffn2(y2)
        x = x + y2 * self.gamma
        return x

# C6. Down/Up sample
class Downsample1D(torch.nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = torch.nn.Conv1d(c_in, c_out, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)

class Upsample1D(torch.nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.deconv = torch.nn.ConvTranspose1d(c_in, c_out, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.deconv(x)

# C7. 主干：条件 NAF-UNet-1D（残差输出）
class NAFUNet1D_Cond(torch.nn.Module):
    def __init__(self, M, base_ch=32, depth=5, emb_dim=128, blocks_per_stage=None):
        super().__init__()
        self.M = M
        self.depth = depth  # [Fix] 保存 depth 供 forward 使用

        if blocks_per_stage is None:
            blocks_per_stage = [2]*(depth+1)  # includes bottleneck

        # channel schedule
        chs = [base_ch * (2**i) for i in range(depth+1)]  # [C0, C1, ..., Cdepth]
        self.in_proj = torch.nn.Conv1d(1, chs[0], 1)

        # stats encoder + film
        self.stats = StatsEncoder1D(emb_dim=emb_dim, predict_stats=True)
        self.film  = FiLM(emb_dim, channels_per_stage=chs)  # one (g,b) per stage

        # encoder
        self.enc_blocks = torch.nn.ModuleList()
        self.downs = torch.nn.ModuleList()
        for i in range(depth):
            self.enc_blocks.append(torch.nn.ModuleList([NAFBlock1D(chs[i]) for _ in range(blocks_per_stage[i])]))
            self.downs.append(Downsample1D(chs[i], chs[i+1]))

        # bottleneck
        self.mid_blocks = torch.nn.ModuleList([NAFBlock1D(chs[depth]) for _ in range(blocks_per_stage[depth])])

        # decoder
        self.ups = torch.nn.ModuleList()
        self.dec_blocks = torch.nn.ModuleList()
        for i in reversed(range(depth)):
            self.ups.append(Upsample1D(chs[i+1], chs[i]))
            self.dec_blocks.append(torch.nn.ModuleList([NAFBlock1D(chs[i]) for _ in range(blocks_per_stage[i])]))

        self.out_proj = torch.nn.Conv1d(chs[0], 1, 1)

    def forward(self, x):  # x: (B,1,M)
        z, mu_hat, logvar_hat = self.stats(x)
        film_list = self.film(z)  # len = depth+1, each (g,b)

        x0 = x
        h = self.in_proj(x)

        skips = []
        # encoder
        for stage, (blocks, down) in enumerate(zip(self.enc_blocks, self.downs)):
            gb = film_list[stage]
            for blk in blocks:
                h = blk(h, gb)
            skips.append(h)
            h = down(h)

        # bottleneck
        gb = film_list[-1]
        for blk in self.mid_blocks:
            h = blk(h, gb)

        # decoder
        for i, (up, blocks) in enumerate(zip(self.ups, self.dec_blocks)):
            h = up(h)
            skip = skips[-(i+1)]
            # if length mismatch due to odd M, crop to min
            L = min(h.shape[-1], skip.shape[-1])
            h = h[..., :L] + skip[..., :L]
            # stage index in encoder order: self.depth-1-i
            # [Fix] 使用 self.depth
            gb = film_list[self.depth-1-i]
            for blk in blocks:
                h = blk(h, gb)

        delta = self.out_proj(h)
        # residual learning
        y = x0[..., :delta.shape[-1]] + delta
        return y, (mu_hat, logvar_hat, z)

def build_model(cfg):
    """
    Build NAFUNet1D_Cond from yaml config.
    Required:
      cfg["data"]["M_target"]
      cfg["model"]["emb_dim"], ["depth"], ["base_ch"], ["blocks_per_stage"]
    """
    M_target = int(cfg["data"]["M_target"])
    emb_dim = int(cfg["model"]["emb_dim"])
    depth = int(cfg["model"]["depth"])
    base_ch = int(cfg["model"]["base_ch"])
    blocks = cfg["model"].get("blocks_per_stage", None)

    return NAFUNet1D_Cond(
        M=M_target,
        base_ch=base_ch,
        depth=depth,
        emb_dim=emb_dim,
        blocks_per_stage=blocks
    )









# # 下面以 M_max=4096 为统一实现基准；训练时按 batch 内不同 M 做 pad/crop（更简单是每个 DataLoader 固定一个 M）。
#
# # C1. 复现配置与随机种子
# def set_global_seed(seed: int = 2026, deterministic: bool = True):
#     import os, random
#     import numpy as np
#     import torch
#
#     os.environ["PYTHONHASHSEED"] = str(seed)
#     random.seed(seed)
#     np.random.seed(seed)
#
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#
#     if deterministic:
#         torch.backends.cudnn.deterministic = True
#         torch.backends.cudnn.benchmark = False
#         torch.use_deterministic_algorithms(True)
# # DataLoader worker 也要种子：
# def seed_worker(worker_id):
#     import random, numpy as np, torch
#     base_seed = torch.initial_seed() % 2**32
#     np.random.seed(base_seed)
#     random.seed(base_seed)
# # C2. 序列归一化（median/MAD）
# class MADNorm(torch.nn.Module):
#     # x: (B, 1, M)
#     # return x_norm, median, mad
#     def forward(self, x, eps=1e-6):
#         median = x.median(dim=-1, keepdim=True).values
#         mad = (x - median).abs().median(dim=-1, keepdim=True).values
#         x_norm = (x - median) / (mad + eps)
#         return x_norm, median, mad
#
# def inv_madnorm(x_norm, median, mad):
#     return x_norm * (mad + 1e-6) + median
#
# # C3. StatsEncoder：自条件（可选预测 mu/logvar）
# class StatsEncoder1D(torch.nn.Module):
#     def __init__(self, emb_dim=128, predict_stats=True):
#         super().__init__()
#         self.conv = torch.nn.Sequential(
#             torch.nn.Conv1d(1, 32, kernel_size=9, stride=2, padding=4),
#             torch.nn.GELU(),
#             torch.nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
#             torch.nn.GELU(),
#             torch.nn.Conv1d(64, 128, kernel_size=9, stride=2, padding=4),
#             torch.nn.GELU(),
#         )
#         self.mlp = torch.nn.Sequential(
#             torch.nn.Linear(128, emb_dim),
#             torch.nn.GELU(),
#             torch.nn.Linear(emb_dim, emb_dim),
#         )
#         self.predict_stats = predict_stats
#         if predict_stats:
#             self.head = torch.nn.Linear(emb_dim, 2)  # mu_hat, logvar_hat
#
#     def forward(self, x):  # x: (B,1,M)
#         h = self.conv(x)                     # (B,128,M/8)
#         h = h.mean(dim=-1)                   # GlobalAvgPool -> (B,128)
#         z = self.mlp(h)                      # (B,emb_dim)
#         if self.predict_stats:
#             mu_logvar = self.head(z)         # (B,2)
#             return z, mu_logvar[:,0:1], mu_logvar[:,1:2]
#         return z, None, None
#
# # C4. FiLM：按 stage 生成 gamma/beta
# class FiLM(torch.nn.Module):
#     def __init__(self, emb_dim, channels_per_stage):
#         super().__init__()
#         self.to_gb = torch.nn.ModuleList([
#             torch.nn.Sequential(
#                 torch.nn.Linear(emb_dim, ch * 2),
#             ) for ch in channels_per_stage
#         ])
#
#     def forward(self, z):
#         # returns list of (gamma,beta), each: (B, C, 1)
#         out = []
#         for layer in self.to_gb:
#             gb = layer(z)                 # (B, 2C)
#             gamma, beta = gb.chunk(2, dim=-1)
#             out.append((gamma.unsqueeze(-1), beta.unsqueeze(-1)))
#         return out
# # C5. NAFBlock-1D（核心）
# #
# # 简化版：Norm → 1x1 → depthwise k=9 → SimpleGate → 1x1 → residual + FFN residual
# # 用 FiLM 调制 Norm 后特征。
# class LayerNorm1D(torch.nn.Module):
#     # x: (B,C,M), norm over channel C
#     def __init__(self, c, eps=1e-6):
#         super().__init__()
#         self.weight = torch.nn.Parameter(torch.ones(1, c, 1))
#         self.bias   = torch.nn.Parameter(torch.zeros(1, c, 1))
#         self.eps = eps
#
#     def forward(self, x):
#         mu = x.mean(dim=1, keepdim=True)
#         var = (x - mu).pow(2).mean(dim=1, keepdim=True)
#         x = (x - mu) / torch.sqrt(var + self.eps)
#         return x * self.weight + self.bias
#
# class SimpleGate(torch.nn.Module):
#     def forward(self, x):
#         x1, x2 = x.chunk(2, dim=1)
#         return x1 * x2
#
# class NAFBlock1D(torch.nn.Module):
#     def __init__(self, c, dw_kernel=9, expand=2):
#         super().__init__()
#         self.norm1 = LayerNorm1D(c)
#         self.pw1   = torch.nn.Conv1d(c, c * expand, 1)
#         self.dw    = torch.nn.Conv1d(c * expand, c * expand, dw_kernel,
#                                      padding=dw_kernel//2, groups=c*expand)
#         self.sg    = SimpleGate()
#         self.pw2   = torch.nn.Conv1d((c * expand)//2, c, 1)
#
#         self.norm2 = LayerNorm1D(c)
#         self.ffn1  = torch.nn.Conv1d(c, c * expand, 1)
#         self.ffn2  = torch.nn.Conv1d((c * expand)//2, c, 1)
#
#         # learnable residual scales (NAFNet trick)
#         self.beta  = torch.nn.Parameter(torch.zeros(1, c, 1))
#         self.gamma = torch.nn.Parameter(torch.zeros(1, c, 1))
#
#     def forward(self, x, film_gb=None):
#         # film_gb: (gamma, beta) each (B,C,1) applied after norm1/norm2
#         y = self.norm1(x)
#         if film_gb is not None:
#             g, b = film_gb
#             y = y * (1 + g) + b
#
#         y = self.pw1(y)
#         y = self.dw(y)
#         y = self.sg(y)
#         y = self.pw2(y)
#         x = x + y * self.beta
#
#         y2 = self.norm2(x)
#         if film_gb is not None:
#             g, b = film_gb
#             y2 = y2 * (1 + g) + b
#
#         y2 = self.ffn1(y2)
#         y2 = self.sg(y2)
#         y2 = self.ffn2(y2)
#         x = x + y2 * self.gamma
#         return x
#
# # C6. Down/Up sample
# class Downsample1D(torch.nn.Module):
#     def __init__(self, c_in, c_out):
#         super().__init__()
#         self.conv = torch.nn.Conv1d(c_in, c_out, kernel_size=4, stride=2, padding=1)
#
#     def forward(self, x):
#         return self.conv(x)
#
# class Upsample1D(torch.nn.Module):
#     def __init__(self, c_in, c_out):
#         super().__init__()
#         self.deconv = torch.nn.ConvTranspose1d(c_in, c_out, kernel_size=4, stride=2, padding=1)
#
#     def forward(self, x):
#         return self.deconv(x)
#
# # C7. 主干：条件 NAF-UNet-1D（残差输出）
# class NAFUNet1D_Cond(torch.nn.Module):
#     def __init__(self, M, base_ch=32, depth=5, emb_dim=128, blocks_per_stage=None):
#         super().__init__()
#         self.M = M
#
#         if blocks_per_stage is None:
#             blocks_per_stage = [2]*(depth+1)  # includes bottleneck
#
#         # channel schedule
#         chs = [base_ch * (2**i) for i in range(depth+1)]  # [C0, C1, ..., Cdepth]
#         self.in_proj = torch.nn.Conv1d(1, chs[0], 1)
#
#         # stats encoder + film
#         self.stats = StatsEncoder1D(emb_dim=emb_dim, predict_stats=True)
#         self.film  = FiLM(emb_dim, channels_per_stage=chs)  # one (g,b) per stage
#
#         # encoder
#         self.enc_blocks = torch.nn.ModuleList()
#         self.downs = torch.nn.ModuleList()
#         for i in range(depth):
#             self.enc_blocks.append(torch.nn.ModuleList([NAFBlock1D(chs[i]) for _ in range(blocks_per_stage[i])]))
#             self.downs.append(Downsample1D(chs[i], chs[i+1]))
#
#         # bottleneck
#         self.mid_blocks = torch.nn.ModuleList([NAFBlock1D(chs[depth]) for _ in range(blocks_per_stage[depth])])
#
#         # decoder
#         self.ups = torch.nn.ModuleList()
#         self.dec_blocks = torch.nn.ModuleList()
#         for i in reversed(range(depth)):
#             self.ups.append(Upsample1D(chs[i+1], chs[i]))
#             self.dec_blocks.append(torch.nn.ModuleList([NAFBlock1D(chs[i]) for _ in range(blocks_per_stage[i])]))
#
#         self.out_proj = torch.nn.Conv1d(chs[0], 1, 1)
#
#     def forward(self, x):  # x: (B,1,M)
#         z, mu_hat, logvar_hat = self.stats(x)
#         film_list = self.film(z)  # len = depth+1, each (g,b)
#
#         x0 = x
#         h = self.in_proj(x)
#
#         skips = []
#         # encoder
#         for stage, (blocks, down) in enumerate(zip(self.enc_blocks, self.downs)):
#             gb = film_list[stage]
#             for blk in blocks:
#                 h = blk(h, gb)
#             skips.append(h)
#             h = down(h)
#
#         # bottleneck
#         gb = film_list[-1]
#         for blk in self.mid_blocks:
#             h = blk(h, gb)
#
#         # decoder
#         for i, (up, blocks) in enumerate(zip(self.ups, self.dec_blocks)):
#             h = up(h)
#             skip = skips[-(i+1)]
#             # if length mismatch due to odd M, crop to min
#             L = min(h.shape[-1], skip.shape[-1])
#             h = h[..., :L] + skip[..., :L]
#             # stage index in encoder order: depth-1-i
#             gb = film_list[depth-1-i]
#             for blk in blocks:
#                 h = blk(h, gb)
#
#         delta = self.out_proj(h)
#         # residual learning
#         y = x0[..., :delta.shape[-1]] + delta
#         return y, (mu_hat, logvar_hat, z)
