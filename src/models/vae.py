"""
Variational Autoencoder for Music Generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


#encodes music into a probability distribution
class VAEEncoder(nn.Module):
    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int,
        n_genres:   int = 4,
    ):
        super().__init__()
        # Genre embedding to condition the encoder
        self.genre_emb = nn.Embedding(n_genres, input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc_mu  = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_var = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, x: torch.Tensor, genre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Condition on genre
        g_emb = self.genre_emb(genre).unsqueeze(1)
        x = x + g_emb
        
        i, (h, i) = self.lstm(x)
        h_cat = torch.cat([h[-2], h[-1]], dim=-1)
        
        mu = self.fc_mu(h_cat)
        log_var = self.fc_var(h_cat)
        return mu, log_var


#samples from the distribution to create new music
class VAEDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,
        seq_len:    int,
        num_layers: int,
        n_genres:   int = 4,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.genre_emb = nn.Embedding(n_genres, latent_dim)
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor, genre: torch.Tensor) -> torch.Tensor:
        # Condition on genre
        g_emb = self.genre_emb(genre)
        z = z + g_emb
        
        z_seq = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, i = self.lstm(z_seq)
        return self.fc_out(out)


#variational model that uses kl divergence for better sampling
class MusicVAE(nn.Module):
    def __init__(
        self,
        input_dim:  int = 88,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        seq_len:    int = 128,
        num_layers: int = 2,
        n_genres:   int = 4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = VAEEncoder(input_dim, hidden_dim, latent_dim, num_layers, n_genres)
        self.decoder = VAEDecoder(latent_dim, hidden_dim, input_dim, seq_len, num_layers, n_genres)

#helper to pick a point in the latent space
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, genre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x, genre)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z, genre)
        return x_hat, mu, log_var

    def compute_loss(self, x, x_hat, mu, log_var, beta=1.0):
        pos_weight = torch.tensor(20.0).to(x.device)
        recon_loss = F.binary_cross_entropy_with_logits(
            x_hat, x, pos_weight=pos_weight, reduction="mean"
        )
        # KL Divergence
        kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss / x.size(0) # Normalize by batch
        
        return recon_loss + beta * kl_loss, recon_loss, kl_loss
