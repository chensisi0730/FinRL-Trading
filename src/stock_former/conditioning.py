"""Architectural conditioning modules (FiLM & Cross-Attention) for StockFormer.

Enables StockFormer to dynamically adapt its per-stock and cross-sectional hidden
representations based on both macro market regime (``market_context [B, M]``) and
stock-specific event/news context (``event_context [B, N, C]``, such as the 8 causal
SEC EDGAR 8-K/6-K channels and optional LLM news sentiment channels).

Supported conditioning modes:
    - ``none``       : Disabled (exact original StockFormer architecture & state_dict).
    - ``film``       : AdaLN-Zero style Feature-wise Linear Modulation (dynamic scale,
                       shift, and zero-initialized residual gate per stock).
    - ``cross_attn`` : Multi-head Cross-Attention from each stock embedding to structured
                       market-regime + event-memory tokens with zero-initialized gating.
    - ``hybrid``     : Combines Cross-Attention retrieval followed by FiLM channel gating.

All modulation outputs are zero-initialized so training starts from an exact identity
mapping of the base Transformer, preserving convergence stability across single-GPU
(RTX 5090 / PRO 5000), DataParallel, and 4xH100 FSDP runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .earnings_surprise_features import EARNINGS_SURPRISE_FEATURES
from .news_features import LLM_NEWS_FEATURES
from .sec_event_features import SEC_EVENT_FEATURES

VALID_CONDITIONING_MODES = ("none", "film", "cross_attn", "hybrid")


def _normalize_ticker_symbol(ticker_symbol: str) -> str:
    return str(ticker_symbol).upper().replace("-", ".").replace("/", ".")


def build_condition_context_tensor(
    panel: Dict[str, np.ndarray],
    sec_cache_path: Path,
    auto_build_sec_fn: Optional[Callable[[], Path]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Construct aligned ``[T, N, C]`` float16 stock-level event/news conditioning tensor.

    Priority & decoupling:
    1. Always attempts to include the 8 causal SEC EDGAR event channels (reusing panel
       columns if already present, otherwise loading/building ``sec_event_features*.npz``).
    2. Also includes any LLM news sentiment channels already attached to ``panel['feats']``.
    3. If no stock-level event/news source is available, returns an empty ``[T, N, 0]``
       tensor so conditioning degrades gracefully to pure macro market-regime modulation.
    """
    num_timestamps = len(panel["dates"])
    num_stocks = len(panel["tickers"])
    existing_names = [str(name) for name in panel["feature_names"]]

    collected_slices: List[np.ndarray] = []
    collected_names: List[str] = []

    # (1) Dedicated SEC EDGAR 8-K/6-K channels
    if all(channel in existing_names for channel in SEC_EVENT_FEATURES):
        sec_indices = [existing_names.index(channel) for channel in SEC_EVENT_FEATURES]
        collected_slices.append(panel["feats"][:, :, sec_indices].astype(np.float16, copy=False))
        collected_names.extend(SEC_EVENT_FEATURES)
    else:
        if not sec_cache_path.exists() and auto_build_sec_fn is not None:
            auto_build_sec_fn()
        if sec_cache_path.exists():
            cache_archive = np.load(sec_cache_path, allow_pickle=False)
            cached_feats = cache_archive["feats"]
            cached_dates = [str(item) for item in cache_archive["dates"]]
            cached_tickers = [_normalize_ticker_symbol(item) for item in cache_archive["tickers"]]
            cached_names = [str(item) for item in cache_archive["feature_names"]]

            panel_dates = [str(item) for item in panel["dates"]]
            panel_tickers = [_normalize_ticker_symbol(item) for item in panel["tickers"]]

            if (
                len(cached_dates) == len(panel_dates)
                and cached_dates == panel_dates
                and cached_tickers == panel_tickers
                and cached_names == SEC_EVENT_FEATURES
            ):
                sec_tensor = cached_feats.astype(np.float16, copy=False)
            else:
                date_to_index = {date_str: idx for idx, date_str in enumerate(cached_dates)}
                ticker_to_index = {ticker_str: idx for idx, ticker_str in enumerate(cached_tickers)}
                panel_date_indices = [idx for idx, date_str in enumerate(panel_dates) if date_str in date_to_index]
                cache_date_indices = [date_to_index[panel_dates[idx]] for idx in panel_date_indices]
                panel_ticker_indices = [idx for idx, ticker_str in enumerate(panel_tickers) if ticker_str in ticker_to_index]
                cache_ticker_indices = [ticker_to_index[panel_tickers[idx]] for idx in panel_ticker_indices]

                sec_tensor = np.zeros((num_timestamps, num_stocks, len(SEC_EVENT_FEATURES)), dtype=np.float16)
                if panel_date_indices and panel_ticker_indices:
                    sec_tensor[np.ix_(panel_date_indices, panel_ticker_indices)] = cached_feats[
                        np.ix_(cache_date_indices, cache_ticker_indices)
                    ].astype(np.float16, copy=False)

            collected_slices.append(sec_tensor)
            collected_names.extend(SEC_EVENT_FEATURES)

    # (2) Optional structured Earnings Surprise channels if attached to panel
    present_earnings = [channel for channel in EARNINGS_SURPRISE_FEATURES if channel in existing_names]
    if present_earnings:
        earnings_indices = [existing_names.index(channel) for channel in present_earnings]
        collected_slices.append(panel["feats"][:, :, earnings_indices].astype(np.float16, copy=False))
        collected_names.extend(present_earnings)

    # (3) Optional LLM news channels if already present in panel
    present_news = [channel for channel in LLM_NEWS_FEATURES if channel in existing_names]
    if present_news:
        news_indices = [existing_names.index(channel) for channel in present_news]
        collected_slices.append(panel["feats"][:, :, news_indices].astype(np.float16, copy=False))
        collected_names.extend(present_news)

    if not collected_slices:
        return np.zeros((num_timestamps, num_stocks, 0), dtype=np.float16), []

    condition_tensor = np.concatenate(collected_slices, axis=2).astype(np.float16, copy=False)
    condition_tensor = np.nan_to_num(condition_tensor, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float16)
    return condition_tensor, collected_names


class EventFiLMModulator(nn.Module):
    """AdaLN-Zero style Feature-wise Linear Modulation (FiLM) conditioned on market + event context.

    Computes ``hidden + alpha * ((1 + tanh(gamma)) * LayerNorm(hidden) + beta)`` where
    ``(gamma, beta, alpha)`` are produced from concatenated ``[market_context, event_context]``
    and zero-initialized so step 0 is an exact identity transform.
    """

    def __init__(self, hidden_dim: int, context_dim: int, dropout: float = 0.10):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        # Zero-init final projection -> exact identity at initialization (AdaLN-Zero)
        final_linear = self.context_encoder[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def forward(self, hidden_states: torch.Tensor, joint_context: torch.Tensor) -> torch.Tensor:
        modulation = self.context_encoder(joint_context)
        gamma_raw, beta_shift, residual_gate = modulation.chunk(3, dim=-1)
        scale_factor = 1.0 + torch.tanh(gamma_raw)
        modulated = scale_factor * self.hidden_norm(hidden_states) + beta_shift
        return hidden_states + torch.tanh(residual_gate) * modulated


class ConditionCrossAttentionBlock(nn.Module):
    """Per-stock multi-head Cross-Attention over structured market-regime and event memory tokens.

    Each stock embedding ``[B, N, D]`` acts as a query attending to ``1 + num_event_tokens``
    dedicated conditioning tokens (1 macro market-regime token + K multi-aspect stock-event
    memory tokens). Uses a zero-initialized residual gate for stable optimization.
    """

    def __init__(
        self,
        hidden_dim: int,
        market_dim: int,
        event_dim: int,
        num_heads: int = 8,
        num_event_tokens: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.event_dim = int(event_dim)
        self.num_event_tokens = max(1, int(num_event_tokens)) if self.event_dim > 0 else 0
        self.dropout_rate = float(dropout)

        # Macro market-regime memory token: [B, M] -> [B, 1, D]
        self.market_token_proj = nn.Sequential(
            nn.Linear(market_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Stock-specific multi-aspect event memory tokens: [B, N, C] -> [B, N, K, D]
        if self.event_dim > 0:
            self.event_token_proj = nn.Sequential(
                nn.Linear(self.event_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.num_event_tokens * hidden_dim),
            )
            self.event_slot_embeddings = nn.Parameter(
                torch.randn(1, 1, self.num_event_tokens, hidden_dim) * 0.02
            )
        else:
            self.event_token_proj = None
            self.event_slot_embeddings = None

        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_value_proj = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # Zero-init output gate -> identity at initialization
        self.residual_gate = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        market_context: torch.Tensor,
        event_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_stocks, hidden_dim = hidden_states.shape

        # Macro token broadcast across stocks: [B, N, 1, D]
        market_token = self.market_token_proj(market_context)[:, None, None, :].expand(
            batch_size, num_stocks, 1, hidden_dim
        )

        if self.event_token_proj is not None and event_context is not None and event_context.shape[-1] > 0:
            trimmed_event = event_context[..., : self.event_dim]
            event_tokens = self.event_token_proj(trimmed_event).view(
                batch_size, num_stocks, self.num_event_tokens, hidden_dim
            )
            event_tokens = event_tokens + self.event_slot_embeddings
            memory_tokens = torch.cat([market_token, event_tokens], dim=2)  # [B, N, 1 + K, D]
        else:
            memory_tokens = market_token  # [B, N, 1, D]

        num_slots = memory_tokens.shape[2]
        flat_batch = batch_size * num_stocks

        query_input = self.query_norm(hidden_states).reshape(flat_batch, 1, hidden_dim)
        memory_input = self.memory_norm(memory_tokens).reshape(flat_batch, num_slots, hidden_dim)

        query = self.query_proj(query_input).view(flat_batch, 1, self.num_heads, self.head_dim).transpose(1, 2)
        key_value = self.key_value_proj(memory_input).view(
            flat_batch, num_slots, 2, self.num_heads, self.head_dim
        )
        key = key_value[:, :, 0].transpose(1, 2)
        value = key_value[:, :, 1].transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout_rate if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, num_stocks, hidden_dim)
        projected = self.dropout(self.output_proj(attended))
        return hidden_states + torch.tanh(self.residual_gate) * projected


class ArchitecturalConditioner(nn.Module):
    """Composable conditioning wrapper applied before/within cross-sectional StockFormer stages."""

    def __init__(
        self,
        mode: str,
        hidden_dim: int,
        market_dim: int,
        event_dim: int = 0,
        num_heads: int = 8,
        num_event_tokens: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        normalized_mode = str(mode or "none").strip().lower()
        if normalized_mode not in VALID_CONDITIONING_MODES:
            raise ValueError(
                f"Invalid conditioning_mode={mode!r}; expected one of {', '.join(VALID_CONDITIONING_MODES)}"
            )
        self.mode = normalized_mode
        self.market_dim = int(market_dim)
        self.event_dim = int(event_dim)
        joint_context_dim = self.market_dim + self.event_dim

        self.cross_attention: Optional[ConditionCrossAttentionBlock] = None
        self.film_modulator: Optional[EventFiLMModulator] = None

        if normalized_mode in {"cross_attn", "hybrid"}:
            self.cross_attention = ConditionCrossAttentionBlock(
                hidden_dim=hidden_dim,
                market_dim=market_dim,
                event_dim=event_dim,
                num_heads=num_heads,
                num_event_tokens=num_event_tokens,
                dropout=dropout,
            )
        if normalized_mode in {"film", "hybrid"}:
            self.film_modulator = EventFiLMModulator(
                hidden_dim=hidden_dim,
                context_dim=joint_context_dim,
                dropout=dropout,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        market_context: torch.Tensor,
        event_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode == "none":
            return hidden_states

        output_states = hidden_states
        if self.cross_attention is not None:
            output_states = self.cross_attention(output_states, market_context, event_context)

        if self.film_modulator is not None:
            batch_size, num_stocks, _ = output_states.shape
            broadcast_market = market_context[:, None, :].expand(batch_size, num_stocks, self.market_dim)
            if self.event_dim > 0:
                if event_context is not None and event_context.shape[-1] > 0:
                    trimmed_event = event_context[..., : self.event_dim]
                else:
                    trimmed_event = torch.zeros(
                        (batch_size, num_stocks, self.event_dim),
                        dtype=output_states.dtype,
                        device=output_states.device,
                    )
                joint_context = torch.cat([broadcast_market, trimmed_event], dim=-1)
            else:
                joint_context = broadcast_market
            output_states = self.film_modulator(output_states, joint_context)

        return output_states


__all__ = [
    "VALID_CONDITIONING_MODES",
    "build_condition_context_tensor",
    "EventFiLMModulator",
    "ConditionCrossAttentionBlock",
    "ArchitecturalConditioner",
]
