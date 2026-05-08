"""
Transformer decoder for autoregressive music generation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


#positional encoding to keep track of note order
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


#one layer of the transformer with attention and feed forward
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, i = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


#main model that combines everything for music generation
class MusicTransformer(nn.Module):
    def __init__(
        self,
        vocab_size:  int,
        d_model:     int = 256,
        n_heads:     int = 8,
        n_layers:    int = 6,
        d_ff:        int = 1024,
        max_seq_len: int = 512,
        dropout:     float = 0.10,
        n_genres:    int = 4,
        pad_id:      int = 0,
    ):
        super().__init__()
        self.d_model     = d_model
        self.max_seq_len = max_seq_len
        self.vocab_size  = vocab_size
        self.pad_id      = pad_id

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.genre_embed = nn.Embedding(n_genres, d_model)
        self.pos_enc     = SinusoidalPositionalEncoding(d_model, max_seq_len, dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for i in range(n_layers)
        ])
        self.ln_f   = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size, bias=False)

        self.fc_out.weight = self.token_embed.weight
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.Embedding, nn.LayerNorm)):
                if hasattr(module, "weight") and module.weight is not None:
                    nn.init.normal_(module.weight, std=0.02)

#hides future tokens so the model learns to predict
    @staticmethod
    def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def forward(
        self,
        tokens: torch.Tensor,
        genre:  torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = tokens.shape
        device = tokens.device

        x = self.token_embed(tokens) * math.sqrt(self.d_model)
        if genre is not None:
            g = self.genre_embed(genre).unsqueeze(1)
            x = x + g

        x = self.pos_enc(x)
        mask = self.make_causal_mask(T, device)
        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        return self.fc_out(x)

    @staticmethod
    def autoregressive_loss(
        logits:  torch.Tensor,
        targets: torch.Tensor,
        pad_id:  int = 0,
    ) -> torch.Tensor:
        B, T, V = logits.shape
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, V),
            targets[:, 1:].reshape(-1),
            ignore_index=pad_id,
            reduction="mean",
        )

    @staticmethod
    def perplexity(loss: torch.Tensor) -> torch.Tensor:
        return torch.exp(loss)

#predicts new notes one by one
    @torch.no_grad()
    def generate(
        self,
        prompt:        torch.Tensor | None = None,
        max_new_tokens: int = 512,
        temperature:   float = 1.0,
        top_k:         int = 50,
        genre:         torch.Tensor | None = None,
        device:        str | torch.device = "cuda",
        bos_id:        int | None = None,
        eos_id:        int | None = None,
    ) -> torch.Tensor:
        self.eval()
        if prompt is None:
            start_id = bos_id if bos_id is not None else 1
            prompt = torch.tensor([[start_id]], dtype=torch.long, device=device)
        else:
            prompt = prompt.to(device)

        generated = prompt.clone()
        for i in range(max_new_tokens):
            ctx = generated[:, -self.max_seq_len:]
            logits = self(ctx, genre)[:, -1, :]

            logits = logits / max(temperature, 1e-6)
            if top_k > 0:
                v, i = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_tok], dim=-1)
            if eos_id is not None and next_tok.item() == eos_id:
                break

        return generated.cpu()
