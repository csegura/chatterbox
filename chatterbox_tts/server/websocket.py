"""WebSocket handler for streaming synthesis."""

import asyncio
import json
import re
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..chatterbox_infer import generate_speech
from .audio_utils import numpy_to_pcm_bytes

websocket_router = APIRouter()

CHUNK_SIZE = 8192  # Larger chunks for smoother playback


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences for streaming."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


@websocket_router.websocket("/stream")
async def websocket_stream(websocket: WebSocket) -> None:
    """Handle WebSocket connections for streaming TTS."""
    await websocket.accept()

    config = websocket.app.state.config
    model = websocket.app.state.model
    model_name = websocket.app.state.model_name

    cancel_event = asyncio.Event()

    try:
        while True:
            data = await websocket.receive_text()
            message: dict[str, Any] = json.loads(data)
            msg_type = message.get("type")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type == "cancel":
                cancel_event.set()
                continue

            if msg_type == "synthesize":
                cancel_event.clear()
                text = message.get("text", "")
                voice = message.get("voice")
                cfg_weight = message.get("cfg_weight", 0.5)
                exaggeration = message.get("exaggeration", 0.5)
                language_id = message.get("language_id")

                if not text:
                    await websocket.send_json(
                        {"type": "error", "error": "Empty text", "code": 1}
                    )
                    continue

                if not websocket.app.state.model_loaded:
                    await websocket.send_json(
                        {"type": "error", "error": "Model not loaded", "code": 2}
                    )
                    continue

                sample_rate = websocket.app.state.sample_rate
                await websocket.send_json(
                    {"type": "start", "sample_rate": sample_rate, "format": "pcm_s16le"}
                )

                try:
                    # Get voice path if specified
                    voice_path = None
                    if voice:
                        from ..voices import get_voice_path
                        voice_path = get_voice_path(voice)

                    # Split into sentences for streaming
                    sentences = split_into_sentences(text)
                    if not sentences:
                        sentences = [text]

                    total_bytes = 0
                    total_samples = 0

                    for i, sentence in enumerate(sentences):
                        if cancel_event.is_set():
                            await websocket.send_json({"type": "cancelled"})
                            break

                        await websocket.send_json(
                            {
                                "type": "progress",
                                "chunk": i + 1,
                                "total_chunks": len(sentences),
                            }
                        )

                        # Generate audio using pre-loaded model
                        audio, sr = await asyncio.to_thread(
                            generate_speech,
                            text=sentence,
                            model=model,
                            model_name=model_name,
                            audio_prompt_path=voice_path,
                            cfg_weight=cfg_weight or config.cfg_weight,
                            exaggeration=exaggeration or config.exaggeration,
                            language_id=language_id or config.default_language,
                            verbose=False,
                        )

                        pcm_bytes = numpy_to_pcm_bytes(audio)
                        total_bytes += len(pcm_bytes)
                        total_samples += len(audio)

                        # Send audio in chunks
                        for j in range(0, len(pcm_bytes), CHUNK_SIZE):
                            if cancel_event.is_set():
                                break
                            audio_chunk = pcm_bytes[j : j + CHUNK_SIZE]
                            await websocket.send_bytes(audio_chunk)

                    if not cancel_event.is_set():
                        duration = total_samples / sample_rate
                        await websocket.send_json(
                            {
                                "type": "complete",
                                "duration": duration,
                                "total_bytes": total_bytes,
                            }
                        )

                except Exception as e:
                    await websocket.send_json(
                        {"type": "error", "error": str(e), "code": 3}
                    )

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "error": str(e), "code": 500})
        except Exception:
            pass
