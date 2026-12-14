"""HyPIC engine for Qwen3.5-MoE (Gated DeltaNet + GQA + MoE hybrid architecture)."""

from __future__ import annotations

from ..qwen3_5.engine import Qwen3_5HyPIC
from .modeling_qwen_3_5_moe import Qwen3_5MoeDynamicCache, Qwen3_5MoeForConditionalGeneration


class Qwen3_5MoeHyPIC(Qwen3_5HyPIC):
    cache_cls = Qwen3_5MoeDynamicCache

    def __init__(
        self,
        model: Qwen3_5MoeForConditionalGeneration,
        anchor_window_k: int = 32,
        **kwargs,
    ):
        super().__init__(
            model=model,
            anchor_window_k=anchor_window_k,
            **kwargs,
        )
