"""Temporal-conv + cross-asset attention policy producing long-only weights."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, C, T]
        h = self.drop(F.gelu(self.norm1(self.conv1(x))))
        h = self.drop(self.norm2(self.conv2(h)))
        return F.gelu(x + h)


class PortfolioNet(nn.Module):
    """Input x [B, T, N, K] + market [B, M] -> weights [B, N + 1] (last = cash).

    Structure:
      1) per-asset temporal conv encoder (shared across assets)
      2) cross-asset transformer (relative allocation)
      3) linear "trend skip" straight from momentum/trend features
      4) market-state gate that scales total equity exposure (cash when risk-off)
    """

    TREND_IDX = (3, 4, 9, 10, 11, 16)  # ret63, ret126, ma20, ma63, dd63, un-clipped 12M momentum

    def __init__(self, n_assets: int, n_features: int, hidden: int = 128,
                 layers: int = 2, heads: int = 4, dropout: float = 0.15, temp: float = 1.0,
                 n_market: int = 6, top_k: int = 3, gate_trend_weight: float = 4.0,
                 use_learned_gate: bool = False):
        super().__init__()
        self.n_assets = n_assets
        self.temp = temp
        self.top_k = top_k
        self.gate_trend_weight = gate_trend_weight
        self.use_learned_gate = use_learned_gate
        self.inp = nn.Conv1d(n_features, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden, kernel=3, dilation=2 ** i, dropout=dropout) for i in range(layers)]
        )
        self.pool = nn.Linear(hidden * 2, hidden)
        self.asset_emb = nn.Parameter(torch.zeros(1, n_assets, hidden))
        nn.init.trunc_normal_(self.asset_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cross = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

        # momentum/trend skip: a frozen prior anchor (prevents collapse to low-vol defensives)
        self.trend_skip = nn.Linear(len(self.TREND_IDX), 1, bias=False)
        with torch.no_grad():
            self.trend_skip.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))  # pure 12M momentum
        self.trend_skip.weight.requires_grad_(False)
        # residual disabled by default: policy = trend gate x 12M momentum top-k
        self.residual_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)

        # market gate: scales total equity exposure in [0, 1]
        self.gate = nn.Sequential(
            nn.Linear(n_market, 32), nn.GELU(), nn.Linear(32, 1)
        )
        with torch.no_grad():
            self.gate[-1].weight.mul_(0.1)   # start close to the trend rule
            self.gate[-1].bias.fill_(1.0)

    def forward(self, x: torch.Tensor, market: torch.Tensor,
                eligible: Optional[torch.Tensor] = None):
        b, t, n, k = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b * n, k, t)   # [B*N, K, T]
        h = self.inp(h)
        for blk in self.blocks:
            h = blk(h)
        h = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)  # [B*N, 2H]
        h = self.pool(h).view(b, n, -1) + self.asset_emb
        h = self.cross(h)                                     # [B, N, H]
        scores = self.head(h).squeeze(-1)                     # [B, N]

        trend = x[:, -1, :, :][:, :, self.TREND_IDX]          # [B, N, 5]
        scores = self.residual_scale * scores + self.trend_skip(trend).squeeze(-1)

        # anchor the learned gate to the trend rule (SPY AND QQQ above MA200)
        both_up = ((market[:, 0] > 0) & (market[:, 1] > 0)).float()
        trend_rule = 2.0 * both_up - 1.0                     # +1 risk-on / -1 risk-off
        gate_learned = torch.sigmoid(self.gate(market).squeeze(-1) * 0.3
                                     + self.gate_trend_weight * trend_rule)
        # robust blend: rule-based risk control with a learned overlay (rule off -> 0)
        if self.use_learned_gate:
            gate = (both_up * (0.9 + 0.1 * gate_learned)).unsqueeze(-1)   # [B, 1]
        else:
            gate = both_up.unsqueeze(-1)

        # sparse top-k allocation (momentum concentration), softmax over kept names
        masked = scores
        # exclude non-eligible names (not priced / too short history / not an index member)
        if eligible is not None:
            masked = torch.where(eligible.bool(), masked, torch.full_like(masked, -1e9))
        if self.top_k and 0 < self.top_k < n:
            kth = torch.topk(masked, self.top_k, dim=1).values[:, -1:]
            masked = torch.where(masked >= kth, masked, torch.full_like(masked, -1e9))
        w_assets = F.softmax(masked / max(self.temp, 1e-3), dim=1) * gate
        weights = torch.cat([w_assets, 1.0 - gate], dim=1)    # [B, N+1]
        return weights, scores


def portfolio_loss(weights, scores, next_ret, objective="log_growth",
                   aux_weight=0.02, conc_penalty=0.01, risk_aversion=2.0):
    """Portfolio objective on a batch of (weights, next-day returns).

    - log_growth: maximize annualized geometric growth (Kelly-like)
    - sharpe:     maximize annualized Sharpe
    - utility:    maximize mean - risk_aversion * variance (annualized)
    """
    n = next_ret.shape[1]
    port_r = (weights[:, :n] * next_ret).sum(dim=1)
    mu = port_r.mean()
    var = port_r.var(unbiased=False)
    sd = torch.sqrt(var + 1e-12)

    if objective == "sharpe":
        score = mu / (sd + 1e-8) * math.sqrt(252.0)
        loss = -score
    elif objective == "utility":
        score = (mu - risk_aversion * var) * 252.0
        loss = -score
    else:  # log_growth
        score = torch.log1p(port_r.clamp(min=-0.95)).mean() * 252.0
        loss = -score

    # auxiliary cross-sectional return prediction (helps representation learning)
    y = next_ret / (next_ret.std(unbiased=False) + 1e-8)
    p = scores / (scores.std(unbiased=False) + 1e-8)
    loss = loss + aux_weight * F.mse_loss(p, y)

    conc = (weights[:, :n] ** 2).sum(dim=1).mean()
    loss = loss + conc_penalty * conc
    return loss, score.detach(), port_r.detach()


# Backwards-compatible alias
sharpe_loss = portfolio_loss
