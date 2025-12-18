"""Pydantic request/response models for the server API."""

from typing import Optional

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    """Request model for text-to-speech synthesis (OpenAI-compatible)."""

    model: str = Field(default="turbo", description="Model to use (turbo, multilingual)")
    input: str = Field(..., min_length=1, max_length=100000, description="Text to synthesize")
    voice: Optional[str] = Field(default=None, description="Voice preset name or path")
    cfg_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="CFG weight")
    exaggeration: float = Field(default=0.5, ge=0.0, description="Expression exaggeration (higher = faster/more expressive)")
    language_id: Optional[str] = Field(default=None, description="Language code for multilingual model")


class ServerInfoResponse(BaseModel):
    """Response model for server info endpoint."""

    version: str
    model: str
    description: str
    device: str
    cuda_available: bool
    cuda_device: Optional[str]
    sample_rate: int
    status: str


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    """Response model for error responses."""

    error: str
    code: int
    detail: Optional[str] = None
