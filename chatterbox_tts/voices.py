"""Voice preset management for Chatterbox TTS.

Voice presets are stored as .wav files. Chatterbox performs zero-shot voice
cloning from the reference audio (recommended ~10 seconds of clear speech).
"""

from pathlib import Path
from typing import Optional

from .config import get_voices_dir


def list_voices() -> list[dict]:
    """List all available voice presets.

    Returns:
        List of voice info dicts with 'name' and 'audio_path'
    """
    voices_dir = get_voices_dir()
    if not voices_dir.exists():
        return []

    voices = []
    for audio_file in voices_dir.glob("*.wav"):
        name = audio_file.stem
        voices.append({
            "name": name,
            "audio_path": audio_file,
        })

    return sorted(voices, key=lambda v: v["name"])


def get_voice_path(voice_name: str) -> Optional[Path]:
    """Get the path to a voice audio file.

    Args:
        voice_name: Voice name (without extension) or full path

    Returns:
        Path to the voice .wav file if it exists, None otherwise
    """
    if not voice_name:
        return None

    direct_path = Path(voice_name)
    if direct_path.exists() and direct_path.suffix.lower() in (".wav", ".mp3", ".flac"):
        return direct_path

    voices_dir = get_voices_dir()
    if not voices_dir.exists():
        return None

    if voice_name.endswith(".wav"):
        voice_path = voices_dir / voice_name
    else:
        voice_path = voices_dir / f"{voice_name}.wav"

    if voice_path.exists():
        return voice_path

    return None


def create_voice_preset(
    name: str,
    audio_path: Path,
    verbose: bool = False,
) -> Path:
    """Create a new voice preset from an audio file.

    Chatterbox works best with ~10 seconds of clear speech as reference.

    Args:
        name: Name for the voice preset
        audio_path: Path to the source audio file
        verbose: Print progress

    Returns:
        Path to the created voice preset
    """
    import soundfile as sf

    voices_dir = get_voices_dir()
    voices_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(str(audio_path))

    target_audio = voices_dir / f"{name}.wav"
    sf.write(str(target_audio), audio, sr)

    if verbose:
        duration = len(audio) / sr
        print(f"Created voice preset: {name}")
        print(f"  Audio: {target_audio}")
        print(f"  Duration: {duration:.1f}s")

    return target_audio


def delete_voice_preset(name: str, verbose: bool = False) -> bool:
    """Delete a voice preset.

    Args:
        name: Name of the voice preset to delete
        verbose: Print progress

    Returns:
        True if deleted, False if not found
    """
    voice_path = get_voice_path(name)
    if not voice_path:
        return False

    voice_path.unlink()

    if verbose:
        print(f"Deleted voice preset: {name}")

    return True
