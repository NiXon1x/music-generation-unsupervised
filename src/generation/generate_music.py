"""
Generation utilities for music models.
"""

import torch
import numpy as np


#picks random vectors to create music using the ae
def generate_from_ae(
    model,
    n_samples:   int = 5,
    device:      torch.device = None,
    seed:        int = 42,
) -> list[np.ndarray]:
    if device is None:
        device = next(model.parameters()).device
    torch.manual_seed(seed)
    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim, device=device)
        logits = model.decoder(z)
        probs = torch.sigmoid(logits)
    return [p.cpu().numpy() for p in probs]


#creates music conditioned on a specific genre
def generate_from_vae(
    model,
    genre:       int | None = None,
    n_samples:   int = 8,
    device:      torch.device = None,
    seed:        int = 42,
) -> list[np.ndarray]:
    if device is None:
        device = next(model.parameters()).device
    torch.manual_seed(seed)
    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim, device=device)
        if genre is None:
            g = torch.randint(0, 4, (n_samples,), device=device)
        else:
            g = torch.full((n_samples,), genre, dtype=torch.long, device=device)
        logits = model.decoder(z, g)
        probs = torch.sigmoid(logits)
    return [p.cpu().numpy() for p in probs]


#uses the trained transformer to predict new notes
def generate_from_transformer(
    model,
    n_samples:      int = 10,
    max_new_tokens: int = 512,
    temperature:    float = 1.0,
    top_k:          int = 50,
    genre:          int | None = None,
    device:         torch.device = None,
    seed:           int = 42,
    bos_id:         int | None = None,
    eos_id:         int | None = None,
) -> list[list[int]]:
    if device is None:
        device = next(model.parameters()).device
    torch.manual_seed(seed)
    model.eval()

    genre_tensor = None
    if genre is not None:
        genre_tensor = torch.tensor([genre], dtype=torch.long, device=device).repeat(n_samples)

    sequences = []
    for i in range(n_samples):
        g = genre_tensor[i].unsqueeze(0) if genre_tensor is not None else None
        tokens = model.generate(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            genre=g,
            device=device,
            bos_id=bos_id,
            eos_id=eos_id
        )
        sequences.append(tokens[0].tolist())
    return sequences


#creates random noise as a baseline
def generate_baseline_random(
    n_samples: int = 5,
    seq_len:   int = 128,
    n_pitches: int = 88,
    density:   float = 0.05,
    seed:      int = 42,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        (rng.random((seq_len, n_pitches)) < density).astype(np.float32)
        for i in range(n_samples)
    ]


#uses a markov chain probability matrix to generate music
def generate_baseline_markov(
    transition_matrix: np.ndarray,
    n_samples: int = 5,
    seq_len:   int = 128,
    seed:      int = 42,
) -> list[np.ndarray]:
    rng    = np.random.default_rng(seed)
    rolls  = []
    for i in range(n_samples):
        roll  = np.zeros((seq_len, 88), dtype=np.float32)
        pitch = rng.integers(0, 88)
        for t in range(seq_len):
            roll[t, pitch] = 1.0
            probs = transition_matrix[pitch]
            if probs.sum() > 0:
                probs = probs / probs.sum()
                pitch = rng.choice(88, p=probs)
            else:
                pitch = rng.integers(0, 88)
        rolls.append(roll)
    return rolls
