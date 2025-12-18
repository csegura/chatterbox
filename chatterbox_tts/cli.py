"""CLI entrypoint for chatterbox-tts."""

import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from . import __version__
from .config import MODELS, SUPPORTED_LANGUAGES, Config
from .exceptions import ChatterboxTTSError
from .playback import play_audio
from .synthesis import save_audio, synthesize_text

app = typer.Typer(
    name="chatterbox-tts",
    help="Text-to-speech CLI using Chatterbox by Resemble AI",
    add_completion=False,
    no_args_is_help=False,
)
console = Console()
err_console = Console(stderr=True)

DISCLAIMER = """
[yellow]Note:[/yellow] This tool uses AI-generated speech.
Do not use it to impersonate others or mislead people.
"""


def show_disclaimer() -> None:
    from .config import get_config_dir
    config_dir = get_config_dir()
    disclaimer_file = config_dir / ".chatterbox-tts-disclaimer-shown"
    if not disclaimer_file.exists():
        console.print(DISCLAIMER)
        config_dir.mkdir(parents=True, exist_ok=True)
        disclaimer_file.touch()


def get_default_output() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / f"tts-output-{timestamp}.wav"


def version_callback(value: bool) -> None:
    if value:
        console.print(f"chatterbox-tts version {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    text: Annotated[
        Optional[str],
        typer.Option("--text", "-t", help="Text to synthesize"),
    ] = None,
    file: Annotated[
        Optional[Path],
        typer.Option("--file", "-f", help="Path to text file to read"),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output WAV file path"),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model to use (turbo, multilingual)"),
    ] = "turbo",
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Device to use (auto, cpu, cuda)"),
    ] = "auto",
    voice: Annotated[
        Optional[str],
        typer.Option("--voice", help="Voice preset name or path to .wav file"),
    ] = None,
    play: Annotated[
        bool,
        typer.Option("--play", "-p", help="Play audio after generation"),
    ] = False,
    max_duration: Annotated[
        int,
        typer.Option("--max-duration", help="Maximum audio duration in seconds"),
    ] = 3600,
    cfg_weight: Annotated[
        Optional[float],
        typer.Option("--cfg-weight", help="CFG weight (0.3-0.5 recommended, lower for fast speakers)"),
    ] = None,
    exaggeration: Annotated[
        Optional[float],
        typer.Option("--exaggeration", help="Expression exaggeration (higher = more dramatic)"),
    ] = None,
    language: Annotated[
        Optional[str],
        typer.Option("--language", "-l", help="Language code for multilingual model (e.g., en, fr, de)"),
    ] = None,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", help="Path to config file"),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show detailed progress"),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Show only errors"),
    ] = False,
    version: Annotated[
        Optional[bool],
        typer.Option("--version", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """Convert text to speech using Chatterbox.

    Supports paralinguistic tags: [laugh], [cough], [chuckle] for natural speech.
    """
    if ctx.invoked_subcommand is not None:
        return

    try:
        if not quiet:
            show_disclaimer()

        config = Config.load(config_path)

        input_text: Optional[str] = None

        if text:
            input_text = text
        elif file:
            if not file.exists():
                err_console.print(f"[red]Error:[/red] File not found: {file}")
                raise typer.Exit(1)
            input_text = file.read_text(encoding="utf-8")
        elif not sys.stdin.isatty():
            input_text = sys.stdin.read()
        else:
            err_console.print(
                "[red]Error:[/red] No input provided. Use --text, --file, or pipe text."
            )
            raise typer.Exit(1)

        if not input_text:
            err_console.print("[red]Error:[/red] Empty input")
            raise typer.Exit(1)

        output_path = output or get_default_output()

        if verbose:
            model_info = MODELS.get(model, {})
            description = model_info.get("description", model)
            console.print(f"Model: {model} ({description})")
            console.print(f"Device: {device}")
            console.print(f"Output: {output_path}")

        result = synthesize_text(
            text=input_text,
            model_name=model,
            device=device if device != "auto" else None,
            voice=voice or config.default_voice,
            max_duration=max_duration,
            config=config,
            cfg_weight=cfg_weight,
            exaggeration=exaggeration,
            language_id=language,
            verbose=verbose,
        )

        save_audio(result, output_path, verbose=verbose)

        if not quiet:
            console.print(f"[green]Audio saved:[/green] {output_path} ({result.duration:.1f}s)")

        if play:
            play_audio(
                result.audio,
                result.sample_rate,
                player_command=config.player_command,
                verbose=verbose,
            )

    except ChatterboxTTSError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(e.exit_code)
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted[/yellow]")
        raise typer.Exit(130)


@app.command("list-voices")
def list_voices_cmd() -> None:
    """List available voice presets."""
    from .config import get_voices_dir
    from .voices import list_voices

    console.print("[bold]Available voice presets:[/bold]\n")

    voices = list_voices()
    if not voices:
        voices_dir = get_voices_dir()
        console.print("[yellow]No voice presets found.[/yellow]")
        console.print(f"\nVoice presets should be placed in: {voices_dir}")
        console.print("Just add .wav files (~10 seconds of clear speech recommended).")
        console.print("\nExample:")
        console.print(f"  {voices_dir}/my-voice.wav")
        return

    for voice in voices:
        console.print(f"  {voice['name']}")

    console.print(f"\n[yellow]Usage:[/yellow] chatterbox-tts --voice {voices[0]['name']} --text 'Hello world'")


@app.command("info")
def info() -> None:
    """Show information about the installation."""
    import torch

    from .config import get_config_dir, get_voices_dir

    console.print(f"[bold]chatterbox-tts[/bold] version {__version__}\n")

    console.print("[bold]Available models:[/bold]")
    for name, model_info in MODELS.items():
        description = model_info.get("description", "")
        console.print(f"  {name}: {description}")

    console.print(f"\n[bold]Supported languages (multilingual model):[/bold]")
    console.print(f"  {', '.join(SUPPORTED_LANGUAGES)}")

    console.print(f"\n[bold]PyTorch version:[/bold] {torch.__version__}")
    console.print(f"[bold]CUDA available:[/bold] {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        console.print(f"[bold]CUDA device:[/bold] {torch.cuda.get_device_name(0)}")

    config = Config.load()
    console.print(f"\n[bold]Config directory:[/bold] {get_config_dir()}")
    console.print(f"[bold]Voices directory:[/bold] {get_voices_dir()}")
    console.print(f"[bold]Default model:[/bold] {config.default_model}")
    console.print(f"[bold]Default voice:[/bold] {config.default_voice or '(none)'}")
    console.print(f"[bold]Default language:[/bold] {config.default_language}")


@app.command("serve")
def serve(
    host: Annotated[
        str,
        typer.Option("--host", "-h", help="Host to bind to"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Port to bind to"),
    ] = 8000,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model to use (turbo, multilingual)"),
    ] = "turbo",
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Device (auto, cpu, cuda)"),
    ] = "auto",
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload for development"),
    ] = False,
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", help="Number of workers (default: 1)"),
    ] = 1,
) -> None:
    """Start the HTTP/WebSocket server."""
    try:
        import uvicorn
    except ImportError:
        err_console.print(
            "[red]Error:[/red] uvicorn not installed. "
            "Install with: pip install uvicorn"
        )
        raise typer.Exit(1)

    if workers > 1:
        console.print(
            "[yellow]Warning:[/yellow] Using multiple workers will load "
            "the model separately in each worker, increasing memory usage."
        )

    console.print("[bold]Starting chatterbox-tts server[/bold]")
    console.print(f"  Host: {host}")
    console.print(f"  Port: {port}")
    console.print(f"  Model: {model}")
    console.print(f"  Device: {device}")
    console.print(f"  Workers: {workers}")
    if reload:
        console.print("  [yellow]Reload mode enabled[/yellow]")

    if reload:
        uvicorn.run(
            "chatterbox_tts.server.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=reload,
        )
    else:
        from .server.app import create_app

        config = Config.load()
        app_instance = create_app(
            model_name=model,
            device=device,
            config=config,
        )
        uvicorn.run(
            app_instance,
            host=host,
            port=port,
            workers=workers,
        )


if __name__ == "__main__":
    app()
