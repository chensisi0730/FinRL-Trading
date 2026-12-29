"""Intraday Patch-Temporal + Cross-Asset Transformer and directional loss for futures."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FuturesIntradayConfig


class CausalConvStem(nn.Module):
    """Multi-scale causal 1D convolution extracting 1-bar, 3-bar, and 6-bar volume-price motifs."""

    def __init__(self, num_features: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        branch_dim = hidden_dim // 2
        self.proj_pointwise = nn.Conv1d(num_features, hidden_dim - branch_dim, kernel_size=1)
        self.conv_short = nn.Conv1d(num_features, branch_dim // 2, kernel_size=3)
        self.conv_medium = nn.Conv1d(num_features, branch_dim - (branch_dim // 2), kernel_size=6)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence_tensor: torch.Tensor) -> torch.Tensor:
        # sequence_tensor: [BN, L, F] -> transpose to [BN, F, L]
        transposed = sequence_tensor.transpose(1, 2)
        out_p = self.proj_pointwise(transposed)
        out_s = self.conv_short(F.pad(transposed, (2, 0)))
        out_m = self.conv_medium(F.pad(transposed, (5, 0)))
        merged = torch.cat([out_p, out_s, out_m], dim=1).transpose(1, 2)
        return self.dropout(F.gelu(self.norm(merged)))


class IntradayFuturesTransformer(nn.Module):
    """Dual-axis Transformer: causal intraday temporal encoder + cross-asset attention."""

    def __init__(
        self,
        num_assets: int,
        num_features: int,
        config: FuturesIntradayConfig,
        num_timeframes: int = 1,
    ) -> None:
        super().__init__()
        self.num_assets = num_assets
        self.num_features = num_features
        self.lookback_bars = config.lookback_bars
        self.patch_size = config.patch_size
        self.d_model = config.d_model
        self.num_timeframes = max(1, int(num_timeframes))

        if self.lookback_bars % self.patch_size != 0:
            raise ValueError(
                f"lookback_bars ({self.lookback_bars}) must be divisible by patch_size ({self.patch_size})"
            )
        self.num_patches = self.lookback_bars // self.patch_size

        self.conv_stem = CausalConvStem(num_features=num_features, hidden_dim=config.d_model, dropout=config.dropout)
        self.patch_proj = nn.Linear(config.d_model * self.patch_size, config.d_model)
        self.temporal_pos = nn.Parameter(torch.randn(1, self.num_patches, config.d_model) * 0.02)
        self.asset_embed = nn.Parameter(torch.randn(1, num_assets, config.d_model) * 0.02)
        if self.num_timeframes > 1:
            self.timeframe_embed = nn.Parameter(torch.zeros(self.num_timeframes, 1, 1, config.d_model))
        else:
            self.register_parameter("timeframe_embed", None)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.d_model * 3,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=config.temporal_layers)

        # Learned recency-aware temporal attention pooling
        self.pool_query = nn.Linear(config.d_model, 1)

        cross_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.d_model * 3,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_asset_encoder = nn.TransformerEncoder(cross_layer, num_layers=config.cross_asset_layers)
        self.final_norm = nn.LayerNorm(config.d_model)

        self.main_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, 1),
        )
        self.aux_head = nn.Linear(config.d_model, 1)

    def forward(
        self,
        window_features: torch.Tensor,
        timeframe_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            window_features: [B, N, L, F]
            timeframe_id: Optional frequency index (e.g., 0=1d, 1=15m_eth, 2=5m_eth) when num_timeframes > 1
        Returns:
            main_scores: [B, N] predicted vol-scaled forward return
            aux_scores: [B, N] auxiliary short-horizon score
        """
        batch_size, num_assets, lookback, num_feats = window_features.shape
        flat_seq = window_features.reshape(batch_size * num_assets, lookback, num_feats)

        stem_out = self.conv_stem(flat_seq)  # [BN, L, D]
        patches = stem_out.reshape(batch_size * num_assets, self.num_patches, self.patch_size * self.d_model)
        tokens = self.patch_proj(patches) + self.temporal_pos
        if self.timeframe_embed is not None and timeframe_id is not None:
            tf_idx = int(timeframe_id)
            if tf_idx < 0 or tf_idx >= self.num_timeframes:
                raise ValueError(f"timeframe_id {tf_idx} out of range [0, {self.num_timeframes - 1}]")
            tokens = tokens + self.timeframe_embed[tf_idx].reshape(1, 1, self.d_model)

        encoded_time = self.temporal_encoder(tokens)  # [BN, P, D]
        pool_logits = self.pool_query(encoded_time).squeeze(-1)  # [BN, P]
        pool_weights = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        pooled_repr = (encoded_time * pool_weights).sum(dim=1) + encoded_time[:, -1, :]

        asset_tokens = pooled_repr.reshape(batch_size, num_assets, self.d_model) + self.asset_embed
        if self.timeframe_embed is not None and timeframe_id is not None:
            asset_tokens = asset_tokens + self.timeframe_embed[int(timeframe_id)].squeeze(0)
        cross_repr = self.final_norm(self.cross_asset_encoder(asset_tokens) + asset_tokens)

        main_scores = self.main_head(cross_repr).squeeze(-1)
        aux_scores = self.aux_head(cross_repr).squeeze(-1)
        return main_scores, aux_scores


def _masked_global_pearson(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Global directional Pearson correlation across all valid (time, asset) pairs in the batch."""
    mask_f = valid_mask.float()
    count = mask_f.sum().clamp(min=1.0)
    pred_mean = (predictions * mask_f).sum() / count
    targ_mean = (targets * mask_f).sum() / count
    pred_centered = (predictions - pred_mean) * mask_f
    targ_centered = (targets - targ_mean) * mask_f
    cov = (pred_centered * targ_centered).sum()
    denom = torch.sqrt((pred_centered.square().sum() + 1e-6) * (targ_centered.square().sum() + 1e-6))
    return cov / denom


def _masked_cross_sectional_ic(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean cross-sectional Pearson IC across timestamps with at least 3 valid futures."""
    mask_f = valid_mask.float()
    row_counts = mask_f.sum(dim=1, keepdim=True)
    valid_rows = (row_counts.squeeze(1) >= 3.0)
    if not torch.any(valid_rows):
        return torch.zeros((), device=predictions.device, dtype=predictions.dtype)

    safe_counts = row_counts.clamp(min=1.0)
    pred_mean = (predictions * mask_f).sum(dim=1, keepdim=True) / safe_counts
    targ_mean = (targets * mask_f).sum(dim=1, keepdim=True) / safe_counts
    pred_c = (predictions - pred_mean) * mask_f
    targ_c = (targets - targ_mean) * mask_f
    cov = (pred_c * targ_c).sum(dim=1)
    denom = torch.sqrt((pred_c.square().sum(dim=1) + 1e-6) * (targ_c.square().sum(dim=1) + 1e-6))
    row_ic = cov / denom
    return row_ic[valid_rows].mean()


def compute_intraday_futures_loss(
    main_scores: torch.Tensor,
    aux_scores: torch.Tensor,
    main_targets: torch.Tensor,
    aux_targets: torch.Tensor,
    main_mask: torch.Tensor,
    aux_mask: torch.Tensor,
) -> torch.Tensor:
    """Composite loss optimizing directional timing (global IC), cross-asset ranking, and Huber fit."""
    global_ic = _masked_global_pearson(main_scores, main_targets, main_mask)
    cross_ic = _masked_cross_sectional_ic(main_scores, main_targets, main_mask)
    aux_ic = _masked_global_pearson(aux_scores, aux_targets, aux_mask)

    mask_f = main_mask.float()
    huber_per_elem = F.smooth_l1_loss(main_scores, main_targets, reduction="none", beta=1.0)
    huber_loss = (huber_per_elem * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    # Encourage profitable directional exposure (tanh-weighted Sharpe proxy)
    pos_signal = torch.tanh(main_scores)
    pnl_proxy = (pos_signal * main_targets * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    return -0.55 * global_ic - 0.30 * cross_ic - 0.15 * aux_ic - 0.10 * pnl_proxy + 0.15 * huber_loss
