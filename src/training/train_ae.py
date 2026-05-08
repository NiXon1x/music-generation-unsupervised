"""
Training utilities for the LSTM Autoencoder.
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


#training loop for the autoencoder model
def train_autoencoder(
    model,
    train_loader:    DataLoader,
    val_loader:      DataLoader,
    epochs:          int,
    lr:              float,
    device:          torch.device,
    ckpt_path:       str,
    plot_path:       str,
    grad_accum:      int = 4,
    clip_grad:       float = 1.0,
) -> dict:
    """
    Train the LSTM Autoencoder with FP16 and checkpointing.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = GradScaler('cuda')

    history    = {"train_loss": [], "val_loss": []}
    start_epoch = 0

#checks for saved weights to resume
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
        train_loss = 0.0
        optimizer.zero_grad()

#processing every batch of piano rolls
        for step, (x,) in enumerate(train_loader):
            # Explicitly cast to float for LSTM compatibility
            x = x.to(device, non_blocking=True).float()

            with autocast('cuda'):
                x_hat, i = model(x)
                loss = model.reconstruction_loss(x, x_hat) / grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * grad_accum

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (x,) in val_loader:
                x = x.to(device, non_blocking=True).float()
                with autocast('cuda'):
                    x_hat, i = model(x)
                    val_loss += model.reconstruction_loss(x, x_hat).item()
        val_loss /= len(val_loader)

        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        elapsed = time.time() - t0

        print(f"  Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.5f} | "
              f"Val Loss: {val_loss:.5f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e} | "
              f"Time: {elapsed:.1f}s")

        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict(),
            "history":   history,
        }, ckpt_path)

    _plot_loss(history["train_loss"], history["val_loss"],
               title="Autoencoder Training Loss", save_path=plot_path)
    return history


#generates the final loss chart
def _plot_loss(
    train_losses: list,
    val_losses:   list,
    title:        str = "Training Loss",
    save_path:    str | None = None,
) -> plt.Figure:
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_losses, "b-o", markersize=3, label="Train Loss")
    ax.plot(epochs, val_losses,   "r-o", markersize=3, label="Val Loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
