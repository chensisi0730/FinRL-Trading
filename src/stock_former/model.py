"""StockFormer: per-stock temporal Transformer (PatchTST-style) + cross-sectional Transformer.

Input  x    [B, L, N, F]  B dates, L lookback days, N stocks, F features
       mask [B, N]        True = stock eligible on that date
       mkt  [B, M]        market context
Output score [B, N]       cross-sectional attractiveness (higher = buy)
       aux   [B, N]       auxiliary short-horizon score

Why this architecture for an RTX 5090:
  * Every (date, stock) pair becomes a 16-token sequence, so one step processes
    B*N*16 ≈ 0.5M tokens -> large, dense bf16 GEMMs that saturate tensor cores.
  * Attention goes through ``F.scaled_dot_product_attention`` (Flash / mem-efficient kernels).
  * The cross-sectional stage lets each stock attend to all ~500 peers on the
    same day (relative value, sector co-movement) — something a per-asset RL
    policy cannot express cheaply.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .conditioning import ArchitecturalConditioner, VALID_CONDITIONING_MODES


class Block(nn.Module):
    """Pre-norm transformer block using SDPA (Flash attention when no mask)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x)))


class StockFormer(nn.Module):
    def __init__(self, n_features: int, n_market: int, lookback: int = 64, patch: int = 4,
                 d_model: int = 256, t_layers: int = 3, x_layers: int = 2, heads: int = 8,
                 dropout: float = 0.15, activation_checkpointing: bool = False,
                 conditioning_mode: str = "none", n_condition: int = 0,
                 condition_tokens: int = 4):
        super().__init__()
        assert lookback % patch == 0
        normalized_cond_mode = str(conditioning_mode or "none").strip().lower()
        if normalized_cond_mode not in VALID_CONDITIONING_MODES:
            raise ValueError(
                f"Unknown conditioning_mode={conditioning_mode!r}; expected one of {', '.join(VALID_CONDITIONING_MODES)}"
            )
        self.n_features = n_features
        self.n_market = n_market
        self.n_condition = int(n_condition) if normalized_cond_mode != "none" else 0
        self.conditioning_mode = normalized_cond_mode
        self.condition_tokens = int(condition_tokens)
        self.patch = patch
        self.n_tok = lookback // patch
        self.activation_checkpointing = activation_checkpointing
        self.embed = nn.Linear(n_features * patch, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_tok, d_model) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.t_blocks = nn.ModuleList([Block(d_model, heads, dropout) for _ in range(t_layers)])
        self.t_norm = nn.LayerNorm(d_model)
        self.mkt = nn.Sequential(nn.Linear(n_market, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        if self.conditioning_mode != "none":
            self.x_conditioners: Optional[nn.ModuleList] = nn.ModuleList([
                ArchitecturalConditioner(
                    mode=self.conditioning_mode,
                    hidden_dim=d_model,
                    market_dim=n_market,
                    event_dim=self.n_condition,
                    num_heads=heads,
                    num_event_tokens=self.condition_tokens,
                    dropout=dropout,
                )
                for _ in range(x_layers)
            ])
        else:
            self.x_conditioners = None
        self.x_blocks = nn.ModuleList([Block(d_model, heads, dropout) for _ in range(x_layers)])
        self.x_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)  # [main score, aux score]

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mkt: torch.Tensor,
                cond: Optional[torch.Tensor] = None):
        if x.shape[-1] > self.n_features:
            x = x[..., :self.n_features]
        if mkt.shape[-1] > self.n_market:
            mkt = mkt[..., :self.n_market]
        if self.n_condition > 0:
            if cond is None:
                raise ValueError(
                    f"StockFormer(conditioning_mode={self.conditioning_mode!r}, n_condition={self.n_condition}) "
                    "requires event condition tensor `cond`, but received None"
                )
            if cond.shape[-1] < self.n_condition:
                raise ValueError(
                    f"Condition tensor dim mismatch: model expects n_condition={self.n_condition}, "
                    f"but received cond.shape[-1]={cond.shape[-1]}"
                )
            if cond.shape[-1] > self.n_condition:
                cond = cond[..., :self.n_condition]
        B, L, N, Fe = x.shape
        # [B, L, N, F] -> [B*N, n_tok, patch*F]
        h = x.permute(0, 2, 1, 3).reshape(B * N, self.n_tok, self.patch * Fe)
        h = self.embed(h) + self.pos
        h = torch.cat([self.cls.expand(B * N, -1, -1), h], dim=1)
        use_ckpt = self.training and self.activation_checkpointing
        for blk in self.t_blocks:
            h = checkpoint(blk, h, None, use_reentrant=False) if use_ckpt else blk(h)
        h = self.t_norm(h[:, 0]).view(B, N, -1)          # per-stock embedding
        h = h + self.mkt(mkt).unsqueeze(1)
        # cross-sectional attention; ineligible stocks are hidden as keys
        am = mask[:, None, None, :]                       # [B,1,1,N] bool, True = attend
        for layer_idx, blk in enumerate(self.x_blocks):
            if self.x_conditioners is not None:
                cond_layer = self.x_conditioners[layer_idx]
                h = (
                    checkpoint(cond_layer, h, mkt, cond, use_reentrant=False)
                    if use_ckpt
                    else cond_layer(h, mkt, cond)
                )
            h = checkpoint(blk, h, am, use_reentrant=False) if use_ckpt else blk(h, attn_mask=am)
        out = self.head(self.x_norm(h)).float()
        return out[..., 0], out[..., 1]
