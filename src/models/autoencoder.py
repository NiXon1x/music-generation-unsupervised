"""
LSTM Autoencoder for music generation.
"""

import torch
import torch.nn as nn


#compresses the music input into a small latent vector
class LSTMEncoder(nn.Module):
    def __init__(
        self,
        input_dim:  int = 88,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        num_layers: int = 2,
        dropout:    float = 0.20,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.fc_z = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        i, (h, i) = self.lstm(x)
        h_cat = torch.cat([h[-2], h[-1]], dim=-1)
        return self.fc_z(h_cat)


#turns the small vector back into a music sequence
class LSTMDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        output_dim: int = 88,
        seq_len:    int = 128,
        num_layers: int = 2,
        dropout:    float = 0.20,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Repeat z for each step
        z_seq = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, i = self.lstm(z_seq)
        return self.fc_out(out)


#combines encoder and decoder to reconstruct music
class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim:  int = 88,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        seq_len:    int = 128,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = LSTMEncoder(input_dim, hidden_dim, latent_dim, num_layers)
        self.decoder = LSTMDecoder(latent_dim, hidden_dim, input_dim, seq_len, num_layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def reconstruction_loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        pos_weight = torch.tensor(20.0).to(x.device)
        return torch.nn.functional.binary_cross_entropy_with_logits(
            x_hat, x, pos_weight=pos_weight, reduction="mean"
        )
