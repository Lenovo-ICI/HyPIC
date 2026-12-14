"""HyPIC: Position-Independent Cache Reuse for Hybrid SSM-Attention Models."""

from .engine import HyPIC
from .models import (
    SUPPORTED_MODELS,
    create_dynamic_cache,
    detect_model_type,
    get_model_classes,
    load_model_and_tokenizer,
    normalize_model_type,
)

__version__ = "0.1.0"

__all__ = [
    "HyPIC",
    "SUPPORTED_MODELS",
    "normalize_model_type",
    "detect_model_type",
    "get_model_classes",
    "create_dynamic_cache",
    "load_model_and_tokenizer",
]
