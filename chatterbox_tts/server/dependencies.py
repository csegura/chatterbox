"""FastAPI dependency injection for chatterbox-tts server."""

from typing import Any

from fastapi import HTTPException, Request


def get_model(request: Request) -> Any:
    """Get the loaded model from app state.

    Returns:
        The loaded Chatterbox model

    Raises:
        HTTPException: If model is not loaded yet
    """
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return request.app.state.model


def get_config(request: Request) -> Any:
    """Get the configuration from app state."""
    return request.app.state.config
