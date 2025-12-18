"""Configuration loading and management for Chatterbox TTS."""

import os
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

MODELS = {
    "turbo": {
        "class": "ChatterboxTurboTTS",
        "module": "chatterbox.tts_turbo",
        "description": "350M params, English, fast generation",
    },
    "multilingual": {
        "class": "ChatterboxMultilingualTTS",
        "module": "chatterbox.mtl_tts",
        "description": "500M params, 23+ languages",
    },
}

SUPPORTED_LANGUAGES = [
    "ar", "zh", "da", "nl", "en", "fi", "fr", "de", "el", "he", "hi",
    "it", "ja", "ko", "ms", "no", "pl", "pt", "ru", "es", "sw", "sv", "tr"
]

DEFAULT_MODEL = "turbo"
DEFAULT_SAMPLE_RATE = 24000


def get_config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "chatterbox-tts"


def get_config_path() -> Path:
    return get_config_dir() / "config.toml"


def get_voices_dir() -> Path:
    return get_config_dir() / "voices"


class Config(BaseModel):
    default_model: str = Field(default=DEFAULT_MODEL)
    default_voice: Optional[str] = Field(default=None)
    default_output_dir: Path = Field(default_factory=Path.cwd)
    player_command: Optional[str] = Field(default=None)
    max_duration: int = Field(default=3600)

    cfg_weight: float = Field(default=0.5)
    exaggeration: float = Field(default=0.5)
    default_language: str = Field(default="en")

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        path = config_path or get_config_path()
        if not path.exists():
            return cls()

        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[import-not-found]

        with open(path, "rb") as f:
            data = tomllib.load(f)

        return cls(**data)

    def get_model_info(self, model_name: Optional[str] = None) -> dict:
        name = model_name or self.default_model
        if name in MODELS:
            return MODELS[name]
        raise ValueError(f"Unknown model: {name}. Available: {list(MODELS.keys())}")
