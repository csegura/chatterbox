"""Audio generation from text using Chatterbox."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from .config import Config
from .exceptions import SynthesisError
from .model import get_device

MAX_CHUNK_CHARS = 5000


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration: float


def split_text_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = re.split(r"\n\s*\n", text)

    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= max_chars:
            current_chunk += ("\n\n" if current_chunk else "") + para
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(para) <= max_chars:
                current_chunk = para
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 <= max_chars:
                        current_chunk += (" " if current_chunk else "") + sentence
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def synthesize_text(
    text: str,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    voice: Optional[str] = None,
    max_duration: int = 3600,
    config: Optional[Config] = None,
    cfg_weight: Optional[float] = None,
    exaggeration: Optional[float] = None,
    language_id: Optional[str] = None,
    verbose: bool = False,
) -> SynthesisResult:
    """Synthesize text to speech using Chatterbox.

    Args:
        text: Text to synthesize
        model_name: Model name to use (turbo, multilingual)
        device: Device to use (cpu, cuda, auto)
        voice: Voice preset name or path to reference audio
        max_duration: Maximum audio duration in seconds
        config: Configuration object
        cfg_weight: CFG weight (0.3-0.5 recommended)
        exaggeration: Expression exaggeration (higher = more dramatic)
        language_id: Language code for multilingual model
        verbose: Print progress
    """
    from .chatterbox_infer import generate_speech, load_model
    from .voices import get_voice_path

    cfg = config or Config.load()
    actual_device = get_device(device)
    name = model_name or cfg.default_model

    model = load_model(
        model_name=name,
        device=actual_device,
        verbose=verbose,
    )

    voice_path = None
    if voice:
        voice_path = get_voice_path(voice)
        if voice_path and verbose:
            print(f"Using voice: {voice}")

    chunks = split_text_into_chunks(text)
    audio_segments = []
    total_samples = 0
    actual_sample_rate = 24000  # Will be updated from first chunk

    if verbose:
        print(f"Processing {len(chunks)} text chunk(s)...")

    try:
        for i, chunk in enumerate(chunks):
            if verbose:
                print(f"  Generating chunk {i + 1}/{len(chunks)}...")

            audio, sample_rate = generate_speech(
                text=chunk,
                model=model,
                model_name=name,
                audio_prompt_path=voice_path,
                cfg_weight=cfg_weight or cfg.cfg_weight,
                exaggeration=exaggeration or cfg.exaggeration,
                language_id=language_id or cfg.default_language,
                verbose=verbose,
            )

            if i == 0:
                actual_sample_rate = sample_rate

            audio_segments.append(audio)
            total_samples += len(audio)

            max_samples = max_duration * actual_sample_rate
            if total_samples >= max_samples:
                if verbose:
                    print(f"  Reached max duration ({max_duration}s), stopping")
                break

        if not audio_segments:
            raise SynthesisError("No audio was generated")

        final_audio = np.concatenate(audio_segments)
        duration = len(final_audio) / actual_sample_rate

        if verbose:
            print(f"Generated {duration:.1f}s of audio")

        return SynthesisResult(
            audio=final_audio,
            sample_rate=actual_sample_rate,
            duration=duration,
        )
    except Exception as e:
        raise SynthesisError(f"Audio generation failed: {e}") from e


def save_audio(result: SynthesisResult, output_path: Path, verbose: bool = False) -> None:
    """Save synthesis result to a WAV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(str(output_path), result.audio, result.sample_rate)

    if verbose:
        print(f"Saved audio to {output_path}")
