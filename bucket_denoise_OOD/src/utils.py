# src/utils.py
import os, random
import numpy as np
import torch

def set_global_seed(seed=2026, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

def pad_to_length(x, M_target):
    # x: (B,1,M)
    M = x.shape[-1]
    if M == M_target:
        return x, M
    if M < M_target:
        return torch.nn.functional.pad(x, (0, M_target - M)), M
    return x[..., :M_target], M_target

def crop_to_length(x, M_orig):
    return x[..., :M_orig]

# class MADNorm(torch.nn.Module):
#     def forward(self, x, eps=1e-6):
#         med = x.median(dim=-1, keepdim=True).values
#         mad = (x - med).abs().median(dim=-1, keepdim=True).values
#         return (x - med) / (mad + eps), med, mad
class MADNorm(torch.nn.Module):
    def forward(self, x, eps=1e-6):
        # x: (B,1,M)
        # deterministic median via sort
        x_sorted, _ = torch.sort(x, dim=-1)
        M = x_sorted.shape[-1]
        if M % 2 == 1:
            med = x_sorted[..., M // 2 : M // 2 + 1]
        else:
            med = 0.5 * (x_sorted[..., M // 2 - 1 : M // 2] + x_sorted[..., M // 2 : M // 2 + 1])

        dev = (x - med).abs()
        dev_sorted, _ = torch.sort(dev, dim=-1)
        if M % 2 == 1:
            mad = dev_sorted[..., M // 2 : M // 2 + 1]
        else:
            mad = 0.5 * (dev_sorted[..., M // 2 - 1 : M // 2] + dev_sorted[..., M // 2 : M // 2 + 1])

        x_norm = (x - med) / (mad + eps)
        return x_norm, med, mad

def inv_madnorm(xn, med, mad):
    return xn * (mad + 1e-6) + med

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def apply_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load_checkpoint(path, model, opt=None, ema=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if opt is not None and "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])
    if ema is not None and "ema" in ckpt:
        ema.shadow = ckpt["ema"]
    return ckpt
