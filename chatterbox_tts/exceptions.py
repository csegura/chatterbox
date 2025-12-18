"""Custom exception types for chatterbox-tts."""


class ChatterboxTTSError(Exception):
    """Base exception for chatterbox-tts errors."""

    exit_code: int = 1


class InvalidArgumentError(ChatterboxTTSError):
    """Raised when CLI arguments are invalid."""

    exit_code = 1


class ModelLoadError(ChatterboxTTSError):
    """Raised when model initialization or loading fails."""

    exit_code = 2


class SynthesisError(ChatterboxTTSError):
    """Raised when audio generation fails."""

    exit_code = 3


class PlaybackError(ChatterboxTTSError):
    """Raised when audio playback fails."""

    exit_code = 4


class ServerError(ChatterboxTTSError):
    """Raised when server-related operations fail."""

    exit_code = 5
