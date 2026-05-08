"""
Training script for the Music Transformer.
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


#main training loop for the transformer model
def train_transformer(
    model,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    epochs:       int,
    lr:           float,
    device:       torch.device,
    ckpt_path:    str,
    plot_path:    str,
    pad_id:       int   = 0,
    grad_accum:   int   = 4,
    clip_grad:    float = 1.0,
    warmup_steps: int   = 500,
) -> dict:
    """
    Train MusicTransformer with warmup and cosine decay.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98),
        eps=1e-9, weight_decay=1e-2
    )

    total_batches = epochs * len(train_loader)
    total_steps   = total_batches // grad_accum

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler    = GradScaler('cuda')

    history = {"train_loss": [], "val_loss": [],
               "train_ppl":  [], "val_ppl":  []}
    start_epoch = 0
    global_step = 0

#checks if a saved model exists to continue training
    if os.path.exists(ckpt_path):
        print(f"  Resuming from checkpoint: {ckpt_path}")
        ckpt        = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        history     = ckpt.get("history", history)

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()

#looping through the training data
        for step, batch in enumerate(train_loader):
            if len(batch) == 2:
                tokens, genre = batch
                tokens = tokens.to(device, non_blocking=True)
                if genre is not None: genre = genre.to(device, non_blocking=True)
            else:
                tokens = batch[0].to(device, non_blocking=True)
                genre  = None

            with autocast('cuda'):
                logits = model(tokens, genre)
                loss   = model.autoregressive_loss(logits, tokens, pad_id) / grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            tr_loss += loss.item() * grad_accum

        tr_loss /= len(train_loader)
        tr_ppl   = math.exp(min(tr_loss, 20))

        model.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 2:
                    tokens, genre = batch
                    tokens = tokens.to(device, non_blocking=True)
                    if genre is not None: genre = genre.to(device, non_blocking=True)
                else:
                    tokens = batch[0].to(device, non_blocking=True)
                    genre  = None
                with autocast('cuda'):
                    logits = model(tokens, genre)
                    vl_loss += model.autoregressive_loss(logits, tokens, pad_id).item()
        vl_loss /= len(val_loader)
        vl_ppl   = math.exp(min(vl_loss, 20))

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_ppl"].append(tr_ppl)
        history["val_ppl"].append(vl_ppl)

        cur_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else lr
        print(f"  Epoch {epoch+1:3d}/{epochs} | "
              f"Loss: {tr_loss:.4f} PPL: {tr_ppl:.2f} | "
              f"Val: {vl_loss:.4f} PPL: {vl_ppl:.2f} | "
              f"LR: {cur_lr:.2e} | {time.time()-t0:.1f}s")

        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "epoch":       epoch,
            "global_step": global_step,
            "model":       model.state_dict(),
            "optimizer":   optimizer.state_dict(),
            "scheduler":   scheduler.state_dict(),
            "scaler":      scaler.state_dict(),
            "history":     history,
        }, ckpt_path)

    _plot_transformer_curves(history, plot_path)
    return history


#plotting the loss and perplexity curves
def _plot_transformer_curves(history: dict, save_path: str | None = None) -> plt.Figure:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss")
    ax1.set_title("Transformer Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_ppl"], label="Train PPL")
    ax2.plot(epochs, history["val_ppl"],   label="Val PPL")
    ax2.set_title("Transformer Perplexity")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
