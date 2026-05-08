"""
Training script for the Music VAE.
"""

import os
import time
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


#training loop for the variational autoencoder
def train_vae(
    model,
    train_loader:    DataLoader,
    val_loader:      DataLoader,
    epochs:          int,
    lr:              float,
    device:          torch.device,
    ckpt_path:       str,
    plot_path:       str,
    beta_start:      float = 0.0,
    beta_end:        float = 1.0,
    beta_warmup:     int = 30,
    grad_accum:      int = 4,
    clip_grad:       float = 1.0,
) -> dict:
    """
    Train the VAE with KL-annealing and FP16.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = GradScaler('cuda')

    history    = {"total": [], "recon": [], "kl": [], "val": []}
    start_epoch = 0

    if os.path.exists(ckpt_path):
        print(f"  Resuming from checkpoint: {ckpt_path}")
        ckpt        = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        history     = ckpt.get("history", history)

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        
#gradually increases the kl weight to stabilize training
        if epoch < beta_warmup:
            beta = beta_start + (beta_end - beta_start) * (epoch / beta_warmup)
        else:
            beta = beta_end

        tr_total, tr_recon, tr_kl = 0.0, 0.0, 0.0
        optimizer.zero_grad()

#looping through piano rolls and genre labels
        for step, (x, genre) in enumerate(train_loader):
            # Explicitly cast to float for LSTM compatibility
            x     = x.to(device, non_blocking=True).float()
            genre = genre.to(device, non_blocking=True)

            with autocast('cuda'):
                x_hat, mu, log_var = model(x, genre)
                loss, recon, kl = model.compute_loss(x, x_hat, mu, log_var, beta=beta)
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            tr_total += loss.item() * grad_accum
            tr_recon += recon.item()
            tr_kl    += kl.item()

        tr_total /= len(train_loader)
        tr_recon /= len(train_loader)
        tr_kl    /= len(train_loader)

        model.eval()
        vl_total = 0.0
        with torch.no_grad():
            for x, genre in val_loader:
                x     = x.to(device, non_blocking=True).float()
                genre = genre.to(device, non_blocking=True)
                with autocast('cuda'):
                    x_hat, mu, log_var = model(x, genre)
                    v_loss, i, i = model.compute_loss(x, x_hat, mu, log_var, beta=beta)
                    vl_total += v_loss.item()
        vl_total /= len(val_loader)

        scheduler.step()
        history["total"].append(tr_total)
        history["recon"].append(tr_recon)
        history["kl"].append(tr_kl)
        history["val"].append(vl_total)

        print(f"  Epoch {epoch+1:3d}/{epochs} | "
              f"Total: {tr_total:.4f} [R: {tr_recon:.4f} KL: {tr_kl:.4f}] | "
              f"Val: {vl_total:.4f} | β: {beta:.2f} | "
              f"Time: {time.time()-t0:.1f}s")

        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict(),
            "history":   history,
        }, ckpt_path)

    _plot_vae_loss(history, plot_path)
    return history


#shows total loss and kl divergence curves
def _plot_vae_loss(history: dict, save_path: str | None = None) -> plt.Figure:
    epochs = range(1, len(history["total"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(epochs, history["total"], label="Total Train Loss")
    ax1.plot(epochs, history["val"],   label="Val Loss")
    ax1.set_title("VAE Overall Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["recon"], label="Reconstruction")
    ax2.plot(epochs, history["kl"],    label="KL Divergence")
    ax2.set_title("Loss Components")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
