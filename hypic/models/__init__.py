"""Model registry and unified loader for HyPIC-supported hybrid architectures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple, Type

import torch
import transformers
from packaging import version
from transformers import AutoTokenizer
from transformers.configuration_utils import PretrainedConfig

SUPPORTED_MODELS = ("kimi_linear", "nemotron_h", "qwen3_5", "qwen3_5_moe")

_MODEL_ALIASES = {
    "kimi": "kimi_linear",
    "kimilinear": "kimi_linear",
    "kimi_linear": "kimi_linear",
    "kimi-linear": "kimi_linear",
    "nemotron": "nemotron_h",
    "nemotron_h": "nemotron_h",
    "nemotron-h": "nemotron_h",
    "qwen": "qwen3_5",
    "qwen3_5": "qwen3_5",
    "qwen3.5": "qwen3_5",
    "qwen3-5": "qwen3_5",
    "qwen_moe": "qwen3_5_moe",
    "qwen3_5_moe": "qwen3_5_moe",
    "qwen3.5_moe": "qwen3_5_moe",
    "qwen3.5-moe": "qwen3_5_moe",
}


def normalize_model_type(model_type: str) -> str:
    key = model_type.strip().lower()
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    raise ValueError(
        f"Unsupported model_type '{model_type}'. Supported types: {', '.join(SUPPORTED_MODELS)}"
    )


def detect_model_type(model_or_id: Any) -> str:
    """Detect canonical HyPIC model_type from an instantiated model or a model path / Hub ID."""
    if isinstance(model_or_id, torch.nn.Module):
        cfg_type = getattr(getattr(model_or_id, "config", None), "model_type", None)
        if cfg_type in _MODEL_ALIASES:
            return _MODEL_ALIASES[cfg_type]
        cls_name = type(model_or_id).__name__.lower()
        if "kimilinear" in cls_name or "kimi" in cls_name:
            return "kimi_linear"
        if "nemotron" in cls_name:
            return "nemotron_h"
        if "qwen3_5moe" in cls_name:
            return "qwen3_5_moe"
        if "qwen3_5" in cls_name:
            return "qwen3_5"
        raise ValueError(f"Cannot infer HyPIC model_type from model instance {type(model_or_id).__name__}")

    model_id = str(model_or_id)
    local_cfg = Path(model_id) / "config.json"
    if local_cfg.is_file():
        with open(local_cfg, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        cfg_type = cfg_dict.get("model_type")
        if cfg_type in _MODEL_ALIASES:
            return _MODEL_ALIASES[cfg_type]

    try:
        cfg_dict, _ = PretrainedConfig.get_config_dict(model_id)
        cfg_type = cfg_dict.get("model_type")
        if cfg_type in _MODEL_ALIASES:
            return _MODEL_ALIASES[cfg_type]
    except Exception:
        pass

    lower_id = model_id.lower()
    if "kimi" in lower_id:
        return "kimi_linear"
    if "nemotron" in lower_id:
        return "nemotron_h"
    if "qwen" in lower_id and ("moe" in lower_id or "-a10b" in lower_id or "-a3b" in lower_id):
        return "qwen3_5_moe"
    if "qwen" in lower_id:
        return "qwen3_5"

    raise ValueError(
        f"Could not automatically detect model_type from '{model_id}'. "
        f"Please specify --model_type explicitly ({', '.join(SUPPORTED_MODELS)})."
    )


def get_model_classes(model_type: str) -> Tuple[Type[Any], Type[Any], Type[Any]]:
    """Return ``(ModelClass, CacheClass, HyPICEngineClass)`` for ``model_type``."""
    canonical = normalize_model_type(model_type)
    if canonical == "kimi_linear":
        from .kimi_linear import KimiDynamicCache, KimiLinearForCausalLM, KimiLinearHyPIC

        return KimiLinearForCausalLM, KimiDynamicCache, KimiLinearHyPIC
    if canonical == "nemotron_h":
        from .nemotron_h import NemotronHForCausalLM, NemotronHHybridDynamicCache, NemotronHHyPIC

        return NemotronHForCausalLM, NemotronHHybridDynamicCache, NemotronHHyPIC
    if canonical == "qwen3_5":
        from .qwen3_5 import Qwen3_5DynamicCache, Qwen3_5ForConditionalGeneration, Qwen3_5HyPIC

        return Qwen3_5ForConditionalGeneration, Qwen3_5DynamicCache, Qwen3_5HyPIC
    if canonical == "qwen3_5_moe":
        from .qwen3_5_moe import (
            Qwen3_5MoeDynamicCache,
            Qwen3_5MoeForConditionalGeneration,
            Qwen3_5MoeHyPIC,
        )

        return Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeDynamicCache, Qwen3_5MoeHyPIC
    raise ValueError(f"Unhandled model_type: {canonical}")


def get_hypic_engine_cls(model: Any) -> Type[Any]:
    model_type = detect_model_type(model)
    _, _, engine_cls = get_model_classes(model_type)
    return engine_cls


def create_dynamic_cache(model: Any, batch_size: int = 1) -> Any:
    """Create a fresh hybrid DynamicCache matching ``model``."""
    model_type = detect_model_type(model)
    _, cache_cls, _ = get_model_classes(model_type)
    if model_type == "kimi_linear":
        return cache_cls(model.model.config)
    if model_type == "nemotron_h":
        return cache_cls(model.config, batch_size=batch_size, dtype=model.dtype, device=model.device)
    return cache_cls(model.config.text_config)


def load_model_and_tokenizer(
    model_id: str,
    model_type: str = "auto",
    device_map: str = "auto",
    dtype: str | torch.dtype = "auto",
    trust_remote_code: bool = True,
) -> Tuple[Any, Any, str]:
    """Load tokenizer and HyPIC-instrumented hybrid model under a unified API.

    Returns ``(model, tokenizer, resolved_model_type)``.
    """
    resolved_type = detect_model_type(model_id) if model_type == "auto" else normalize_model_type(model_type)
    model_cls, _, _ = get_model_classes(resolved_type)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    dtype_kw = (
        {"dtype": dtype}
        if version.parse(transformers.__version__) >= version.parse("5.0.0")
        else {"torch_dtype": dtype}
    )
    model = model_cls.from_pretrained(
        model_id,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        **dtype_kw,
    )
    model.eval()
    return model, tokenizer, resolved_type
