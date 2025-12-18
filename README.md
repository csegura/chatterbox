# chatterbox-tts

A cross-platform command-line tool for text-to-speech using Chatterbox by Resemble AI.

## Features

- Convert text to natural-sounding speech using Chatterbox models
- **Two model options**: turbo (fast, English) and multilingual (23+ languages)
- **Paralinguistic tags**: Add `[laugh]`, `[cough]`, `[chuckle]` for natural speech
- **Zero-shot voice cloning**: Clone any voice with ~10 seconds of reference audio
- Multiple input methods: inline text, files, or stdin pipes
- **Server mode** with HTTP REST API and WebSocket streaming
- Cross-platform audio playback
- GPU acceleration with CUDA support
- Configurable via TOML config files

## Installation

### Prerequisites

- Python 3.11+
- PyTorch (CUDA optional for GPU acceleration)

### Install with uv (recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/chatterbox-tts-cli.git
cd chatterbox-tts-cli

# Install dependencies and package
uv sync

# Run the CLI
uv run chatterbox-tts --help
```

### Install with pip

```bash
# Clone the repository
git clone https://github.com/yourusername/chatterbox-tts-cli.git
cd chatterbox-tts-cli

# Install
pip install -e .
```

## Usage

### Basic Text-to-Speech

```bash
# From inline text
chatterbox-tts --text "Hello, this is Chatterbox." --output hello.wav

# From a text file
chatterbox-tts --file article.txt --output article.wav

# From stdin (pipe mode)
cat document.txt | chatterbox-tts --output document.wav

# With verbose output
chatterbox-tts --text "Hello world" --output hello.wav -v
```

### Paralinguistic Tags

Add natural speech elements with tags:

```bash
chatterbox-tts --text "Hi there [chuckle], have you got a minute?" --output greeting.wav
chatterbox-tts --text "I can't believe it [laugh]!" --output surprise.wav
```

Supported tags: `[laugh]`, `[cough]`, `[chuckle]`

### Play Audio Immediately

```bash
chatterbox-tts --text "Hello world" --output hello.wav --play
```

### Voice Cloning

Clone any voice with ~10 seconds of reference audio:

```bash
# Use a voice preset by name
chatterbox-tts --text "Hello world" --voice my-voice --output hello.wav

# Use a direct path to audio file
chatterbox-tts --text "Hello world" --voice /path/to/reference.wav --output hello.wav

# List all available voice presets
chatterbox-tts list-voices
```

**Voice presets location:**
- Linux: `~/.config/chatterbox-tts/voices/`
- Windows: `%APPDATA%\chatterbox-tts\voices\`

**Creating a voice preset:**
1. Record or obtain ~10 seconds of clear speech (WAV format)
2. Save to the voices directory with a descriptive name

```
~/.config/chatterbox-tts/voices/
  sarah.wav         # 10s of Sarah speaking
  narrator.wav      # 10s of narrator voice
```

**Tips for best results:**
- Use 10 seconds of clear speech (no background noise)
- Reference language should match synthesis language
- If languages differ, use `--cfg-weight 0` to avoid accent transfer

### Model Selection

Two models are available:

| Model | Best For | Languages | Size |
|-------|----------|-----------|------|
| `turbo` (default) | Fast generation | English | 350M |
| `multilingual` | Multiple languages | 23+ | 500M |

```bash
# Use the default turbo model
chatterbox-tts --text "Hello" --model turbo

# Use the multilingual model
chatterbox-tts --text "Bonjour" --model multilingual --language fr
```

### Supported Languages (multilingual model)

Arabic, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hindi, Italian, Japanese, Korean, Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swahili, Swedish, Turkish

```bash
# French
chatterbox-tts --text "Bonjour le monde" --model multilingual --language fr

# German
chatterbox-tts --text "Hallo Welt" --model multilingual --language de

# Japanese
chatterbox-tts --text "こんにちは" --model multilingual --language ja
```

### Device Selection

```bash
# Auto-detect (uses CUDA if available, otherwise CPU)
chatterbox-tts --text "Hello" --device auto

# Force CPU execution
chatterbox-tts --text "Hello" --device cpu

# Use GPU (CUDA)
chatterbox-tts --text "Hello" --device cuda
```

### Generation Parameters

| Parameter | Range | Default | Effect |
|-----------|-------|---------|--------|
| `cfg_weight` | 0.0-1.0 | 0.5 | Lower = slower/deliberate, Higher = faster |
| `exaggeration` | 0.0+ | 0.5 | Higher = more expressive/dramatic |

```bash
# Default balanced speech
chatterbox-tts --text "Hello" --output hello.wav

# Slower, more deliberate pacing (for fast speaker references)
chatterbox-tts --text "Hello" --cfg-weight 0.3 --output hello.wav

# More expressive/dramatic speech
chatterbox-tts --text "Wow, that's amazing!" --exaggeration 0.8 --output wow.wav

# Very expressive (compensate speed with lower cfg_weight)
chatterbox-tts --text "I can't believe it!" \
  --cfg-weight 0.3 \
  --exaggeration 1.0 \
  --output dramatic.wav
```

### Available Commands

```bash
# Show help
chatterbox-tts --help

# Show version
chatterbox-tts --version

# Show system info (PyTorch version, CUDA availability, etc.)
chatterbox-tts info

# List available voices
chatterbox-tts list-voices

# Start HTTP/WebSocket server
chatterbox-tts serve --port 8000
```

## Server Mode

Server mode keeps the model loaded in memory, eliminating model load time for each request.

### Start the Server

```bash
# Basic (localhost only)
chatterbox-tts serve

# Allow external connections
chatterbox-tts serve --host 0.0.0.0 --port 8000

# With specific model and device
chatterbox-tts serve --model turbo --device cuda

# Development mode with auto-reload
chatterbox-tts serve --reload
```

### Server Options

| Option | Short | Description |
|--------|-------|-------------|
| `--host` | `-h` | Host to bind to (default: `127.0.0.1`) |
| `--port` | `-p` | Port to bind to (default: `8000`) |
| `--model` | `-m` | Model to use (`turbo`, `multilingual`) |
| `--device` | `-d` | Device (`auto`, `cpu`, `cuda`) |
| `--reload` | | Enable auto-reload for development |
| `--workers` | `-w` | Number of workers (default: `1`) |

### HTTP API

#### Synthesize Text (OpenAI-compatible)

```bash
curl -X POST http://localhost:8000/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "turbo",
    "input": "Hello, world!",
    "voice": "my-voice",
    "cfg_weight": 0.5,
    "exaggeration": 0.5
  }' \
  --output hello.wav
```

#### Health Check

```bash
curl http://localhost:8000/health
# {"status":"healthy","model_loaded":true}
```

#### Server Info

```bash
curl http://localhost:8000/info
# {"version":"0.1.0","model":"turbo","device":"cuda",...}
```

### WebSocket Streaming

Connect to `ws://localhost:8000/stream` for streaming synthesis.

**Send a synthesis request:**
```json
{
  "type": "synthesize",
  "text": "Hello, world!",
  "voice": "my-voice",
  "cfg_weight": 0.5,
  "exaggeration": 0.5
}
```

**Receive messages:**
- `{"type": "start", "sample_rate": 24000, "format": "pcm_s16le"}` - Synthesis started
- Binary frames with raw PCM audio chunks
- `{"type": "progress", "chunk": 1, "total_chunks": 3}` - Progress updates
- `{"type": "complete", "duration": 2.5, "total_bytes": 120000}` - Done

**Cancel synthesis:**
```json
{"type": "cancel"}
```

### Example Clients

Lightweight Python clients are included in `examples/` (no dependencies, stdlib only):

```bash
# WebSocket client with playback
python examples/ws_client.py "Hello world" --output hello.wav

# Stream mode (plays audio as it arrives)
python examples/ws_client.py -s "This is streaming mode"

# With voice cloning
python examples/ws_client.py --voice sarah "Hello from Sarah"

# Pipe mode (outputs raw PCM to stdout)
python examples/ws_client_pipe.py "Hello" | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```

### Python HTTP Example

```python
import requests

response = requests.post(
    "http://localhost:8000/audio/speech",
    json={
        "input": "Hello from Python!",
        "model": "turbo",
        "cfg_weight": 0.5,
        "exaggeration": 0.5
    }
)
with open("output.wav", "wb") as f:
    f.write(response.content)
```

## CLI Options

| Option | Short | Description |
|--------|-------|-------------|
| `--text` | `-t` | Text to synthesize |
| `--file` | `-f` | Path to text file to read |
| `--output` | `-o` | Output WAV file path |
| `--model` | `-m` | Model to use (`turbo`, `multilingual`) |
| `--device` | `-d` | Device to use (`auto`, `cpu`, `cuda`) |
| `--voice` | | Voice preset name or path to .wav file |
| `--play` | `-p` | Play audio after generation |
| `--max-duration` | | Maximum audio duration in seconds |
| `--cfg-weight` | | CFG weight (0.3-0.5 recommended) |
| `--exaggeration` | | Expression exaggeration (higher = more dramatic) |
| `--language` | `-l` | Language code for multilingual model |
| `--config` | | Path to config file |
| `--verbose` | `-v` | Show detailed progress |
| `--quiet` | `-q` | Show only errors |

## Configuration

Create a config file at:
- **Linux/macOS**: `~/.config/chatterbox-tts/config.toml`
- **Windows**: `%APPDATA%\chatterbox-tts\config.toml`

```toml
default_model = "turbo"
default_voice = ""
cfg_weight = 0.5
exaggeration = 0.5
default_language = "en"
player_command = ""
```

CLI flags always override config file values.

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Invalid arguments/usage |
| 2 | Model initialization/load failure |
| 3 | Audio generation failure |
| 4 | Playback failure |
| 5 | Server error |

## Docker

Run the server in Docker:

```bash
# Build
docker build -t chatterbox-tts .

# Run with GPU
docker run --gpus all -p 8000:8000 -e HF_TOKEN=your_token chatterbox-tts

# Run with CPU only
docker run -p 8000:8000 -e HF_TOKEN=your_token -e CHATTERBOX_DEVICE=cpu chatterbox-tts
```

**Environment variables:**
- `HF_TOKEN` (required): HuggingFace token for model download
- `CHATTERBOX_DEVICE`: `auto`, `cpu`, or `cuda` (default: `auto`)
- `CHATTERBOX_MODEL`: `turbo` or `multilingual` (default: `turbo`)

**Docker Compose:**
```bash
export HF_TOKEN=your_token
docker-compose up
```

## Requirements

### Hardware

- **CPU**: Works on any modern CPU (slower generation)
- **GPU**: NVIDIA GPU with CUDA support recommended
- **VRAM**: ~4-6GB for turbo, ~6-8GB for multilingual

### Software

- Python 3.11+
- PyTorch 2.0+
- chatterbox-tts (automatically installed)

## License

MIT

## Acknowledgments

- [Chatterbox](https://github.com/resemble-ai/chatterbox) by Resemble AI - The underlying TTS models
