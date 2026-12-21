"""Configuration for the cross-sectional StockFormer (GPU stock-selection model)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


HARDWARE_PROFILES: Dict[str, Dict[str, Any]] = {
    # 1) RTX 5090 (32 GB, single GPU): ~0.54M tokens/step, peak ~30.8 GiB
    "5090": {
        "lookback": 64,
        "patch": 4,
        "d_model": 256,
        "t_layers": 3,
        "x_layers": 2,
        "heads": 8,
        "dropout": 0.15,
        "batch_dates": 64,
        "epochs": 16,
        "lr": 2e-4,
        "ensemble": 3,
        "multi_gpu": False,
        "compile": True,
    },
    # 2) RTX PRO 5000 (72 GB, single GPU): deeper & wider model, 80-day lookback, 5-seed ensemble
    "pro5000": {
        "lookback": 80,
        "patch": 4,
        "d_model": 384,
        "t_layers": 4,
        "x_layers": 3,
        "heads": 8,
        "dropout": 0.15,
        "batch_dates": 80,
        "epochs": 20,
        "lr": 1.8e-4,
        "ensemble": 5,
        "multi_gpu": False,
        "compile": True,
    },
    # 3) 4x H100 (80 GB x 4 = 320 GB, multi-GPU DataParallel): large Transformer + 96-day lookback
    "h100x4": {
        "lookback": 96,
        "patch": 4,
        "d_model": 512,
        "t_layers": 6,
        "x_layers": 4,
        "heads": 16,
        "dropout": 0.18,
        "batch_dates": 128,
        "epochs": 24,
        "lr": 1.5e-4,
        "ensemble": 5,
        "multi_gpu": True,
        "use_fsdp": False,
        "activation_checkpointing": False,
        "grad_accum": 1,
        "compile": False,
    },
    # 4) 4x H100 FSDP 1.2B (~12.1亿参数, launch via torchrun --nproc_per_node=4)
    "h100x4_1b": {
        "lookback": 96,
        "patch": 4,
        "d_model": 2048,
        "t_layers": 20,
        "x_layers": 4,
        "heads": 16,
        "dropout": 0.18,
        "batch_dates": 16,
        "grad_accum": 2,
        "epochs": 16,
        "lr": 8e-5,
        "ensemble": 1,
        "multi_gpu": False,
        "use_fsdp": True,
        "activation_checkpointing": True,
        "compile": False,
    },
    # 5) 4x H100 FSDP 10.1B (~100.7亿参数 >10B, 320G HBM3e FULL_SHARD + Activation Checkpointing)
    "h100x4_10b": {
        "lookback": 96,
        "patch": 4,
        "d_model": 4096,
        "t_layers": 44,
        "x_layers": 6,
        "heads": 32,
        "dropout": 0.20,
        "batch_dates": 2,
        "grad_accum": 8,
        "epochs": 10,
        "lr": 5e-5,
        "ensemble": 1,
        "multi_gpu": False,
        "use_fsdp": True,
        "activation_checkpointing": True,
        "compile": False,
    },
}


# Dedicated profiles for 1-hour (1h) US RTH bars (7 bars/day, patch=7 = 1 full trading day per token)
HARDWARE_PROFILES_1H: Dict[str, Dict[str, Any]] = {
    "5090": {
        "lookback": 140,       # 20 trading days x 7 hourly bars -> 20 daily-trajectory tokens
        "patch": 7,
        "d_model": 384,
        "t_layers": 4,
        "x_layers": 3,
        "heads": 8,
        "dropout": 0.15,
        "batch_dates": 64,
        "grad_accum": 1,
        "epochs": 12,
        "lr": 2e-4,
        "ensemble": 3,
        "multi_gpu": False,
        "use_fsdp": False,
        "activation_checkpointing": False,
        "compile": True,
    },
    "pro5000": {
        "lookback": 224,       # 32 trading days x 7 hourly bars -> 32 tokens (~85.9M params)
        "patch": 7,
        "d_model": 768,
        "t_layers": 8,
        "x_layers": 4,
        "heads": 12,
        "dropout": 0.16,
        "batch_dates": 64,
        "grad_accum": 1,
        "epochs": 15,
        "lr": 1.5e-4,
        "ensemble": 3,
        "multi_gpu": False,
        "use_fsdp": False,
        "activation_checkpointing": False,
        "compile": True,
    },
    "h100x4": {
        "lookback": 224,       # 32 trading days x 7 hourly bars -> ~202.9M params DataParallel
        "patch": 7,
        "d_model": 1024,
        "t_layers": 12,
        "x_layers": 4,
        "heads": 16,
        "dropout": 0.18,
        "batch_dates": 128,
        "grad_accum": 1,
        "epochs": 18,
        "lr": 1.2e-4,
        "ensemble": 3,
        "multi_gpu": True,
        "use_fsdp": False,
        "activation_checkpointing": False,
        "compile": False,
    },
    "h100x4_1b": {
        "lookback": 224,       # ~1.21B params on 20y 1h panel via torchrun FSDP
        "patch": 7,
        "d_model": 2048,
        "t_layers": 20,
        "x_layers": 4,
        "heads": 16,
        "dropout": 0.18,
        "batch_dates": 16,
        "grad_accum": 2,
        "epochs": 40,          # 强制训满 40 轮，中途不早停
        "patience": 40,        # patience >= epochs -> 等价于关闭早停
        "lr": 8e-5,
        "ensemble": 1,
        "multi_gpu": False,
        "use_fsdp": True,
        "activation_checkpointing": True,
        "compile": False,
    },
    "h100x4_10b": {
        "lookback": 224,       # ~10.07B params (>10B) on 4x H100 80G via FSDP FULL_SHARD + checkpointing
        "patch": 7,
        "d_model": 4096,
        "t_layers": 44,
        "x_layers": 6,
        "heads": 32,
        "dropout": 0.20,
        "batch_dates": 2,
        "grad_accum": 8,
        "epochs": 10,
        "lr": 5e-5,
        "ensemble": 1,
        "multi_gpu": False,
        "use_fsdp": True,
        "activation_checkpointing": True,
        "compile": False,
    },
}


def detect_hw_profile() -> str:
    """Auto-detect best hardware profile from visible CUDA devices & VRAM."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "5090"
        n_gpus = torch.cuda.device_count()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (2**30)
        if n_gpus >= 2 and vram_gb >= 73:
            return "h100x4"
        if vram_gb >= 55:
            return "pro5000"
        return "5090"
    except Exception:  # noqa: BLE001
        return "5090"


@dataclass
class SFConfig:
    # ------------------------------------------------------------------ data
    timeframe: str = "1d"              # "1d" (daily) or "1h" (hourly US RTH 7 bars/day)
    raw_csv: str = "data/top500_20y_daily/top500_combined_20y_daily.csv"
    raw_1h_dir: str = "data/top500_20y_1h"
    membership_csv: str = "data/sp500_historical_constituents.csv"
    spy_parquet: str = "data/rl_portfolio/prices.parquet"   # SPY for benchmark / trend gate
    data_dir: str = "data/stock_former"
    out_dir: str = "src/strategies/output/stock_former"
    start: str = "2007-01-01"
    use_membership: bool = True        # only stocks that were in the S&P 500 on date t (reduces survivorship bias)
    min_history: int = 252             # bars of price history required before a stock is eligible
    # ------------------------------------------------- sentiment ablation switch
    use_sentiment_factors: bool = False  # master toggle: False = 20+6 baseline, True = include sentiment factors
    sentiment_mode: str = "dsa"          # "off" | "dsa" (7 full-history) | "news" (5 LLM news) | "all" (9 stock + 3 market)
    use_news_features: bool = False      # legacy alias: True implies sentiment_mode="all" when master toggle is unset
    use_dsa_screening_factors: bool = False  # toggle: True appends 18 DSA multi-strategy screening & quant factors
    use_sec_event_factors: bool = False      # toggle: True appends 8 dedicated SEC EDGAR 8-K/6-K event channels
    use_earnings_surprise_factors: bool = False  # toggle: True appends 8 structured Earnings Surprise (PEAD) channels
    use_us_macro_factors: bool = False           # toggle: True appends 13 causal US macro & VIX market-context channels
    us_macro_dir: str = "data/us_macro"
    vix_hourly_csv: str = "data/vix_20year_hourly/vix_20year_1h.csv"
    use_futures_macro_factors: bool = False      # toggle: True appends 16 causal cross-asset futures market-context channels
    futures_daily_csv: str = "data/futures_daily/futures_daily_combined.csv"

    # ----------------------------------------------------------------- model
    lookback: int = 64                 # trading days per sample
    patch: int = 4                     # PatchTST-style temporal patches (64/4 = 16 tokens)
    d_model: int = 256
    t_layers: int = 3                  # temporal transformer layers (per stock)
    x_layers: int = 2                  # cross-sectional transformer layers (across stocks)
    heads: int = 8
    dropout: float = 0.15
    conditioning_mode: str = "none"    # "none" | "film" | "cross_attn" | "hybrid" (AdaLN-Zero FiLM + Cross-Attention)
    condition_tokens: int = 4          # number of multi-aspect stock-event memory slots for cross_attn/hybrid

    # -------------------------------------------------------------- training
    horizon: int = 21                  # main label: forward bars return rank (21d for 1d; 35h=5d for 1h)
    aux_horizon: int = 5               # aux label: short-horizon return rank (5d for 1d; 7h=1d for 1h)
    batch_dates: int = 64              # timestamps per step (per-GPU micro-batch when use_fsdp=True)
    grad_accum: int = 1                # gradient accumulation steps for large FSDP models
    epochs: int = 16
    lr: float = 2e-4
    weight_decay: float = 0.05
    warmup_steps: int = 30
    grad_clip: float = 1.0
    patience: int = 5                  # <=0 或 >=epochs 时禁用早停（强制训满 epochs）
    resume: bool = False               # 从 out_dir/final_model.pt 断点续训
    stock_dropout: float = 0.2         # randomly hide stocks per sample (cross-section augmentation)
    feat_noise: float = 0.05
    listnet_weight: float = 0.5
    aux_weight: float = 0.3
    use_event_weighted_loss: bool = False       # toggle: weight IC/ListNet gradients by causal SEC events
    event_loss_strength: float = 1.0            # global multiplier for SEC event boost above baseline 1.0
    event_loss_max_weight: float = 4.0          # hard upper bound per sample to prevent gradient spikes
    event_loss_bottom_tail_ratio: float = 0.30  # bottom-tail ListNet share (aligns with 30% short cap)
    vix_feature_weight: float = 1.0             # input feature scaling for 6 VIX channels (1.0 = baseline)
    buffett_feature_weight: float = 1.0         # input feature scaling for 2 Buffett Indicator channels (1.0 = baseline)
    use_macro_regime_loss_weights: bool = False # toggle: boost date-level loss weight on high-VIX / extreme-Buffett regimes
    vix_loss_weight: float = 0.0                # date-level loss boost multiplier for VIX panic/spike stress
    buffett_loss_weight: float = 0.0            # date-level loss boost multiplier for Buffett Indicator extreme/inflection
    macro_loss_max_weight: float = 3.5          # hard upper cap on per-date macro regime loss weight
    ensemble: int = 3                  # seeds per fold, averaged at inference
    seed: int = 7
    device: str = "cuda"
    compile: bool = False
    deterministic: bool = False        # forced deterministic kernels (see determinism.py); recorded in run_manifest.json
    hw_profile: str = "5090"           # "auto" | "5090" | "pro5000" | "h100x4" | "h100x4_1b" | "h100x4_10b"
    multi_gpu: bool = False            # enable single-process nn.DataParallel across all visible GPUs
    use_fsdp: bool = False             # enable multi-process PyTorch FSDP FULL_SHARD (for 1B~10B+ models)
    activation_checkpointing: bool = False  # recompute Transformer block activations to save VRAM

    # -------------------------------------------------------------- portfolio
    top_k: int = 25
    hold_buffer: float = 2.0           # keep a holding while its rank <= top_k * hold_buffer (cuts turnover)
    rebalance_days: int = 5
    cost_bps: float = 10.0             # one-way, per unit turnover
    trend_gate: bool = False           # scale to cash when SPY < MA200
    gate_exposure: float = 0.0         # equity exposure when gate is off
    short_ratio: float = 0.0           # optional short book exposure (hard-capped at 0.30 = 30%)
    short_k: int = 10                  # number of short positions when short_ratio > 0
    use_long_short_gate: bool = False  # toggle: SEC severe-negative long veto + short resonance boost + anti-squeeze
    long_veto_severe_threshold: float = 0.55      # SEC severe-negative decay threshold to veto fresh hard landmines
    long_governance_penalty: float = 0.0          # optional long ranking penalty for governance distress (0 = off)
    short_boost_severe_negative: float = 1.00     # short score boost (in z-score units) on weak-score + SEC landmine
    short_boost_governance: float = 0.50          # short score boost on weak-score + governance distress
    short_resonance_max_zscore: float = 0.0       # only boost short candidates already below this model z-score
    short_block_catalyst_threshold: float = 1.50  # block shorting stocks with strong recent SEC positive catalyst
    test_years: List[int] = field(default_factory=lambda: list(range(2015, 2027)))

    def effective_sentiment_mode(self) -> str:
        """Return active sentiment ablation mode: 'off', 'dsa', 'news', or 'all'."""
        mode = str(self.sentiment_mode or "dsa").strip().lower()
        if mode == "off":
            return "off"
        if self.use_sentiment_factors:
            if mode not in {"dsa", "news", "all"}:
                raise ValueError(f"Invalid sentiment_mode={self.sentiment_mode!r}; expected off|dsa|news|all")
            return mode
        if self.use_news_features:
            return "all"
        return "off"

    def apply_hw_profile(self, profile: Optional[str] = None, timeframe: Optional[str] = None) -> "SFConfig":
        """Apply model & batch hyperparameters for 'auto'|'5090'|'pro5000'|'h100x4'|'h100x4_1b'|'h100x4_10b'."""
        tf = str(timeframe or self.timeframe or "1d").strip().lower()
        self.timeframe = tf
        table = HARDWARE_PROFILES_1H if tf == "1h" else HARDWARE_PROFILES
        raw = str(profile or self.hw_profile or "5090").strip().lower()
        resolved = detect_hw_profile() if raw == "auto" else raw
        if resolved not in table:
            raise ValueError(
                f"Unknown hw_profile={raw!r} for timeframe={tf!r}; expected one of auto, {', '.join(table)}"
            )
        for k, v in table[resolved].items():
            setattr(self, k, v)
        self.hw_profile = resolved
        self._scale_batch_for_gpu_count()
        return self

    def _scale_batch_for_gpu_count(self) -> "SFConfig":
        """把 DataParallel 档位（multi_gpu=True）的 batch_dates 缩放到安全的每卡样本数。

        分两种启动方式处理，因为两者的 ``batch_dates`` 语义不同：

        1. 单进程 DataParallel（``WORLD_SIZE=1``）：``batch_dates`` 是「总批」，nn.DataParallel 会
           把它均分到各卡。按可见卡数等比缩放，保证每卡样本数与 4 卡设计一致（4 卡->128、
           3 卡->96、2 卡->64，即每卡 32）。
        2. torchrun 多进程 FSDP（``WORLD_SIZE>1``）：``batch_dates`` 是「每卡 micro-batch」，每个
           rank 都吃满整份。若沿用 128 会直接 OOM（每 rank 都要存 128×N 股票的激活），因此缩到
           设计甜区 ``batch_dates // design_cards``（128 -> 32）。

        显式 ``--batch-dates`` 与 ``auto_fit_free_vram`` 仍可在其后覆盖。
        """
        import os

        if not self.multi_gpu or self.use_fsdp or self.device != "cuda":
            return self
        try:
            import torch

            if not torch.cuda.is_available():
                return self
            design_cards = 4
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if world_size > 1:
                # torchrun 多进程：batch_dates 是每卡 micro-batch，按设计甜区缩小避免 OOM
                per_gpu = max(2, self.batch_dates // design_cards)
                if per_gpu < self.batch_dates:
                    print(
                        f"[batch-guard] torchrun(world_size={world_size})：batch_dates "
                        f"{self.batch_dates} -> {per_gpu}（每卡 micro-batch，避免 OOM）",
                        flush=True,
                    )
                    self.batch_dates = per_gpu
                return self
            n = torch.cuda.device_count()
            if n < design_cards and self.batch_dates > 0:
                scaled = max(2, round(self.batch_dates * n / design_cards))
                if scaled < self.batch_dates:
                    print(
                        f"[batch-guard] {n} 卡可见（{design_cards} 卡设计档 h100x4），"
                        f"batch_dates {self.batch_dates} -> {scaled}（每卡样本数保持一致）",
                        flush=True,
                    )
                    self.batch_dates = scaled
        except Exception:  # noqa: BLE001
            pass
        return self

    @classmethod
    def from_hw(cls, profile: str = "auto", timeframe: str = "1d", **overrides: Any) -> "SFConfig":
        """Create an SFConfig initialized for a given hardware profile & timeframe with optional overrides."""
        cfg = cls(timeframe=timeframe)
        if timeframe == "1h":
            cfg.data_dir = "data/stock_former_1h"
            cfg.out_dir = "src/strategies/output/stock_former_1h"
            cfg.horizon = 35           # 5 trading days (35 RTH hours)
            cfg.aux_horizon = 7        # 1 trading day (7 RTH hours)
            cfg.rebalance_days = 7     # rebalance once per trading day (every 7 hourly bars)
            cfg.min_history = 350      # ~50 trading days of hourly history
        cfg.apply_hw_profile(profile, timeframe=timeframe)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def auto_fit_free_vram(self) -> "SFConfig":
        """Automatically split batch_dates into grad_accum + enable checkpointing when GPU shares VRAM (e.g. with qwen3.8)."""
        if self.device != "cuda" or self.use_fsdp:
            return self
        try:
            import torch

            if not torch.cuda.is_available():
                return self
            free_gb = torch.cuda.mem_get_info(0)[0] / (2**30)
            # Estimate comfortably available budget
            if free_gb < 18.0:
                orig_b = self.batch_dates
                target_b = 16 if free_gb >= 6.5 else (8 if free_gb >= 4.0 else 4)
                if orig_b > target_b:
                    factor = max(1, (orig_b + target_b - 1) // target_b)
                    self.batch_dates = max(2, orig_b // factor)
                    self.grad_accum = self.grad_accum * factor
                self.activation_checkpointing = True
                print(
                    f"[vram-guard] detected {free_gb:.1f} GiB free VRAM (shared GPU); "
                    f"auto-adjusted micro_batch={self.batch_dates} x grad_accum={self.grad_accum} + checkpointing=True",
                    flush=True,
                )
        except Exception:  # noqa: BLE001
            pass
        return self
