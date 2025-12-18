"""Chatterbox model loading and caching."""

from typing import Optional

import torch

from .config import MODELS, Config
from .exceptions import ModelLoadError


def get_device(device: Optional[str] = None) -> str:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ModelLoadError("CUDA requested but not available")
        return "cuda"
    if device == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    config: Optional[Config] = None,
    verbose: bool = False,
) -> tuple[object, int]:
    """Load Chatterbox model.

    Args:
        model_name: Model to load (turbo, multilingual)
        device: Device to use (cuda, cpu, auto)
        config: Configuration object
        verbose: Print progress

    Returns:
        Tuple of (model, sample_rate)
    """
    from .chatterbox_infer import load_model as _load_model

    cfg = config or Config.load()
    name = model_name or cfg.default_model

    model = _load_model(
        model_name=name,
        device=device,
        verbose=verbose,
    )

    sample_rate = getattr(model, "sr", 24000)
    return model, sample_rate


def clear_cache() -> None:
    """Clear the model cache and free GPU memory."""
    from .chatterbox_infer import clear_cache as _clear_cache
    _clear_cache()
