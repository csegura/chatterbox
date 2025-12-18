"""Chatterbox inference wrapper for text-to-speech synthesis."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from .config import MODELS
from .exceptions import ModelLoadError, SynthesisError

_model_cache: dict[str, object] = {}


def get_device(device: Optional[str] = None) -> str:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ModelLoadError("CUDA requested but not available")
        return "cuda"
    if device == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(
    model_name: str = "turbo",
    device: Optional[str] = None,
    verbose: bool = False,
) -> object:
    """Load a Chatterbox TTS model.

    Args:
        model_name: Model to load (turbo, multilingual)
        device: Device to use (cuda, cpu, auto)
        verbose: Print progress

    Returns:
        Loaded Chatterbox model instance
    """
    if model_name not in MODELS:
        raise ModelLoadError(f"Unknown model: {model_name}. Available: {list(MODELS.keys())}")

    actual_device = get_device(device)
    cache_key = f"{model_name}:{actual_device}"

    if cache_key in _model_cache:
        if verbose:
            print(f"Using cached model: {model_name} on {actual_device}")
        return _model_cache[cache_key]

    model_info = MODELS[model_name]

    try:
        if verbose:
            print(f"Loading {model_name} model on {actual_device}...")

        if model_name == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            model = ChatterboxTurboTTS.from_pretrained(device=actual_device)
        elif model_name == "multilingual":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            model = ChatterboxMultilingualTTS.from_pretrained(device=actual_device)
        else:
            raise ModelLoadError(f"Unknown model: {model_name}")

        _model_cache[cache_key] = model

        if verbose:
            print(f"Model loaded successfully on {actual_device}")

        return model
    except Exception as e:
        raise ModelLoadError(f"Failed to load model {model_name}: {e}") from e


def generate_speech(
    text: str,
    model: object,
    model_name: str = "turbo",
    audio_prompt_path: Optional[Union[str, Path]] = None,
    cfg_weight: float = 0.5,
    exaggeration: float = 0.5,
    language_id: Optional[str] = None,
    verbose: bool = False,
) -> tuple[np.ndarray, int]:
    """Generate speech from text using Chatterbox.

    Args:
        text: Text to synthesize
        model: Loaded Chatterbox model
        model_name: Name of the model (turbo, multilingual)
        audio_prompt_path: Path to reference audio for voice cloning
        cfg_weight: CFG weight (0.3-0.5 recommended, lower for fast speakers)
        exaggeration: Expression exaggeration (0.5 default, higher for dramatic)
        language_id: Language code for multilingual model
        verbose: Print progress

    Returns:
        Tuple of (audio_samples as numpy array, sample_rate)
    """
    try:
        if verbose:
            print(f"Generating speech for {len(text)} characters...")

        kwargs = {}

        if audio_prompt_path:
            audio_prompt_path = Path(audio_prompt_path) if isinstance(audio_prompt_path, str) else audio_prompt_path
            if audio_prompt_path.exists():
                kwargs["audio_prompt_path"] = str(audio_prompt_path)
                if verbose:
                    print(f"Using voice reference: {audio_prompt_path}")

        if model_name == "turbo":
            kwargs["cfg_weight"] = cfg_weight
            kwargs["exaggeration"] = exaggeration
        elif model_name == "multilingual":
            if language_id:
                kwargs["language_id"] = language_id
            kwargs["cfg_weight"] = cfg_weight
            kwargs["exaggeration"] = exaggeration

        with torch.inference_mode():
            wav = model.generate(text, **kwargs)

        if isinstance(wav, torch.Tensor):
            audio = wav.cpu().numpy()
        else:
            audio = np.array(wav)

        if audio.ndim > 1:
            audio = audio.squeeze()

        sample_rate = getattr(model, "sr", 24000)

        if verbose:
            duration = len(audio) / sample_rate
            print(f"Generated {duration:.2f}s of audio")

        return audio, sample_rate

    except Exception as e:
        raise SynthesisError(f"Speech generation failed: {e}") from e


def text_to_speech(
    text: str,
    output_path: Path,
    model_name: str = "turbo",
    device: Optional[str] = None,
    audio_prompt_path: Optional[Path] = None,
    cfg_weight: float = 0.5,
    exaggeration: float = 0.5,
    language_id: Optional[str] = None,
    verbose: bool = False,
) -> Path:
    """Full text-to-speech pipeline.

    Args:
        text: Text to synthesize
        output_path: Path to save the output audio
        model_name: Model to use (turbo, multilingual)
        device: Device to use (cuda, cpu, or auto)
        audio_prompt_path: Path to reference audio for voice cloning
        cfg_weight: CFG weight for generation
        exaggeration: Expression exaggeration
        language_id: Language code for multilingual model
        verbose: Print progress

    Returns:
        Path to the generated audio file
    """
    import soundfile as sf

    model = load_model(model_name=model_name, device=device, verbose=verbose)

    audio, sample_rate = generate_speech(
        text=text,
        model=model,
        model_name=model_name,
        audio_prompt_path=audio_prompt_path,
        cfg_weight=cfg_weight,
        exaggeration=exaggeration,
        language_id=language_id,
        verbose=verbose,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sample_rate)

    if verbose:
        print(f"Saved audio to {output_path}")

    return output_path


def clear_cache() -> None:
    """Clear the model cache and free GPU memory."""
    _model_cache.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
