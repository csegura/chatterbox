"""FastAPI application factory for chatterbox-tts server."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from .. import __version__
from ..chatterbox_infer import load_model
from ..config import Config
from ..model import get_device
from .middleware import setup_middleware
from .routes import router
from .websocket import websocket_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - pre-warm model at startup."""
    model_name = app.state.model_name

    print(f"Loading model: {model_name} on {app.state.actual_device}...")
    model = load_model(
        model_name=model_name,
        device=app.state.actual_device,
        verbose=True,
    )
    app.state.model = model
    app.state.sample_rate = getattr(model, "sr", 24000)
    app.state.model_loaded = True
    print("Model loaded successfully, server ready.")

    yield

    app.state.model_loaded = False
    print("Server shutting down.")


def create_app(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    config: Optional[Config] = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        model_name: Model to use (e.g., 'turbo', 'multilingual')
        device: Device to use ('auto', 'cpu', 'cuda')
        config: Configuration object

    Returns:
        Configured FastAPI application
    """
    cfg = config or Config.load()

    app = FastAPI(
        title="chatterbox-tts Server",
        description="Text-to-Speech API using Chatterbox by Resemble AI",
        version=__version__,
        lifespan=lifespan,
    )

    app.state.config = cfg
    app.state.model_name = model_name or cfg.default_model
    app.state.device = device if device != "auto" else None
    app.state.actual_device = get_device(app.state.device)
    app.state.model_loaded = False
    app.state.model = None
    app.state.sample_rate = 24000  # Default, will be updated when model loads

    setup_middleware(app)
    app.include_router(router)
    app.include_router(websocket_router)

    return app
