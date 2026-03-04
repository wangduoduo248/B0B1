# src/train.py
import argparse, yaml, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from .utils import set_global_seed, pad_to_length, crop_to_length, MADNorm, EMA, save_checkpoint
from .data import BucketDataset
from .model import build_model
from .losses import CharbonnierLoss, PearsonCorrLoss, STFTLoss1D

def seed_worker(worker_id):
    import random, numpy as np, torch
    # torch 会为每个 worker 派生不同的 initial_seed（在你提供 generator 后可复现）
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--mode", type=str, default="train", choices=["train", "test"])
    ap.add_argument("--resume", type=str, default="")
    return ap.parse_args()

def main():
    args = parse_args()
    # cfg = yaml.safe_load(open(args.config, "r"))
    with open(args.config, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    set_global_seed(cfg["seed"], cfg["deterministic"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

# 在main里，创建一个generator:
    g = torch.Generator()
    g.manual_seed(cfg["seed"])

    # data
    train_ds = BucketDataset(cfg, "train")
    val_ds   = BucketDataset(cfg, "val")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=(cfg["data"]["num_workers"] > 0),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=(cfg["data"]["num_workers"] > 0),
    )

    # val_loader = DataLoader(val_ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
    #                         num_workers=cfg["data"]["num_workers"], pin_memory=True)

    #训练前做一次“快速自检”
    batch = next(iter(train_loader))
    print(batch["b_real"].shape, batch["b_clean"].shape, batch.get("noise_stats", None).shape)

    # model
    model = build_model(cfg).to(device)

    # losses
    charbonnier = CharbonnierLoss()
    corr = PearsonCorrLoss()
    stft = STFTLoss1D(tuple(cfg["loss"]["stft_windows"]))

    # opt
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    ema = EMA(model, decay=cfg["train"]["ema_decay"]) if cfg["train"]["use_ema"] else None
    madnorm = MADNorm().to(device)

    # log
    out_dir = os.path.join(cfg["log"]["out_dir"], cfg["log"]["exp_name"])
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(out_dir)

    best_val = 1e9
    M_target = cfg["data"]["M_target"]
    use_mad = cfg["train"]["use_madnorm"]

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            b_real = batch["b_real"].to(device).unsqueeze(1)    # (B,1,M)
            b_clean = batch["b_clean"].to(device).unsqueeze(1)

            b_real, M_orig = pad_to_length(b_real, M_target)
            b_clean, _ = pad_to_length(b_clean, M_target)

            if use_mad:
                x, med, mad = madnorm(b_real)  # x = norm(b_real)
                y = (b_clean - med) / (mad + 1e-6)  # y 用同一 med/mad
            else:
                x, y = b_real, b_clean

            pred, (mu_hat, logvar_hat, z) = model(x)

            # main loss
            L = cfg["loss"]["w_char"] * charbonnier(pred, y) \
              + cfg["loss"]["w_corr"] * corr(pred, y) \
              + cfg["loss"]["w_stft"] * stft(pred, y)

            # optional stats supervision
            if "mu" in batch and mu_hat is not None:
                mu = batch["mu"].to(device)
                logvar = batch["logvar"].to(device)
                L = L + cfg["loss"]["w_stats"] * (
                    torch.nn.functional.l1_loss(mu_hat, mu) + torch.nn.functional.l1_loss(logvar_hat, logvar)
                )

            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            if ema is not None:
                ema.update(model)

            pbar.set_postfix(loss=float(L.item()))

        # validate：使用 EMA 权重计算 val_loss，用于选 best；验证后恢复训练权重
        val_loss = 0.0
        if ema is not None:
            # 备份到 CPU 可避免验证阶段在 GPU 上同时保留两份参数（训练权+EMA），省显存；显存充足可改为 .clone() 留 GPU
            model_state_before_val = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                b_real = batch["b_real"].to(device).unsqueeze(1)
                b_clean = batch["b_clean"].to(device).unsqueeze(1)
                b_real, _ = pad_to_length(b_real, M_target)
                b_clean, _ = pad_to_length(b_clean, M_target)
                if use_mad:
                    x, med, mad = madnorm(b_real)  # x = norm(b_real)
                    y = (b_clean - med) / (mad + 1e-6)  # y 用同一 med/mad
                else:
                    x, y = b_real, b_clean

                pred, _ = model(x)
                L = cfg["loss"]["w_char"] * charbonnier(pred, y) \
                  + cfg["loss"]["w_corr"] * corr(pred, y) \
                  + cfg["loss"]["w_stft"] * stft(pred, y)
                val_loss += float(L.item())
        val_loss /= len(val_loader)
        if ema is not None:
            model.load_state_dict(model_state_before_val, strict=True)

        writer.add_scalar("val/loss", val_loss, epoch)

        # save best
        if val_loss < best_val:
            best_val = val_loss
            ckpt_path = os.path.join(out_dir, "best.pt")
            save_checkpoint({
                "cfg": cfg,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "ema": (ema.shadow if ema is not None else None),
                "epoch": epoch,
                "best_val": best_val,
            }, ckpt_path)

    writer.close()

if __name__ == "__main__":
    main()
