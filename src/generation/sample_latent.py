"""
Latent space sampling utilities for AE and VAE (Task 1 & 2).
"""

import torch
import numpy as np


def sample_ae_latent(
    model,
    n_samples:  int = 5,
    device:     torch.device = None,
    seed:       int | None = 42,
) -> torch.Tensor:
    """
    Sample z ~ N(0, I) and return decoded piano-rolls.

    Args:
        model    : LSTMAutoencoder
        n_samples: number of sequences to generate
        device   : torch device
    Returns:
        Tensor of shape (n_samples, T, 128) on CPU.
    """
    if device is None:
        device = next(model.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    with torch.no_grad():
        z     = torch.randn(n_samples, model.latent_dim, device=device)
        rolls = model.decode(z)        # (n, T, 128)
    return rolls.cpu()


def sample_vae_latent(
    model,
    genre:       int | None = None,
    n_samples:   int = 8,
    device:      torch.device = None,
    temperature: float = 1.0,
    seed:        int | None = 42,
) -> torch.Tensor:
    """
    Sample z ~ N(0, I) with optional temperature scaling and genre conditioning.

    Args:
        model       : MusicVAE
        genre       : int 0–3, or None for unconditional
        n_samples   : number of samples per genre (if genre is None, n_samples total)
        temperature : scale std dev of prior (>1 = more diverse, <1 = more conservative)
    Returns:
        Tensor (n_samples, T, 128) on CPU.
    """
    if device is None:
        device = next(model.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim, device=device) * temperature
        if genre is not None:
            g = torch.full((n_samples,), genre, dtype=torch.long, device=device)
        else:
            g = None
        rolls = model.decoder(z, g)    # (n, T, 128)
    return rolls.cpu()


def sample_all_genres(
    model,
    samples_per_genre: int = 2,
    device:            torch.device = None,
    temperature:       float = 1.0,
) -> dict[int, torch.Tensor]:
    """
    Generate samples for all 4 genres.

    Returns:
        dict {genre_id: Tensor(samples_per_genre, T, 128)}
    """
    results = {}
    for genre_id in range(4):
        results[genre_id] = sample_vae_latent(
            model, genre=genre_id, n_samples=samples_per_genre,
            device=device, temperature=temperature,
        )
    return results
