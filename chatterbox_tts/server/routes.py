"""HTTP route handlers for chatterbox-tts server."""

import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from .. import __version__
from ..config import MODELS
from ..exceptions import ChatterboxTTSError
from ..synthesis import synthesize_text
from .audio_utils import numpy_to_wav_bytes
from .schemas import HealthResponse, ServerInfoResponse, TTSRequest

router = APIRouter()


@router.post(
    "/audio/speech",
    response_class=Response,
    responses={
        200: {"content": {"audio/wav": {}}},
        400: {"description": "Invalid request"},
        500: {"description": "Synthesis error"},
        503: {"description": "Model not loaded"},
    },
)
async def synthesize(request: Request, body: TTSRequest) -> Response:
    """Synthesize text to speech and return WAV audio (OpenAI-compatible endpoint)."""
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        config = request.app.state.config
        device = request.app.state.actual_device

        result = synthesize_text(
            text=body.input,
            model_name=body.model,
            device=device,
            voice=body.voice,
            config=config,
            cfg_weight=body.cfg_weight,
            exaggeration=body.exaggeration,
            language_id=body.language_id,
            verbose=False,
        )

        wav_bytes = numpy_to_wav_bytes(result.audio, result.sample_rate)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Audio-Duration": str(result.duration),
                "X-Sample-Rate": str(result.sample_rate),
            },
        )
    except ChatterboxTTSError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/info", response_model=ServerInfoResponse)
async def info(request: Request) -> ServerInfoResponse:
    """Get server information."""
    model_name = request.app.state.model_name
    device = request.app.state.actual_device

    cuda_device = None
    if device == "cuda" and torch.cuda.is_available():
        cuda_device = torch.cuda.get_device_name(0)

    model_info = MODELS.get(model_name, {})
    description = model_info.get("description", model_name)
    sample_rate = request.app.state.sample_rate

    return ServerInfoResponse(
        version=__version__,
        model=model_name,
        description=description,
        device=device,
        cuda_available=torch.cuda.is_available(),
        cuda_device=cuda_device,
        sample_rate=sample_rate,
        status="ready" if request.app.state.model_loaded else "loading",
    )


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if request.app.state.model_loaded else "starting",
        model_loaded=request.app.state.model_loaded,
    )
