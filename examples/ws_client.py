#!/usr/bin/env python3
"""Simple WebSocket client for chatterbox-tts server.

No external dependencies - uses only Python standard library.

Usage:
    python ws_client.py "Hello, this is a test"
    python ws_client.py --voice my-voice "Hello world"
    python ws_client.py --url ws://localhost:8000/stream "Hello"
    python ws_client.py --cfg-weight 0.5 --exaggeration 0.7 "Hello"
"""

import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import wave
from urllib.parse import urlparse

AUDIO_PLAYERS = ["ffplay", "play", "aplay", "paplay", "mpv", "vlc"]


class WebSocketClient:
    """Minimal WebSocket client using only stdlib."""

    def __init__(self, url: str):
        parsed = urlparse(url)
        self.host = parsed.hostname or "localhost"
        self.port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        self.path = parsed.path or "/"
        self.use_ssl = parsed.scheme == "wss"
        self.sock = None

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect((self.host, self.port))

        if self.use_ssl:
            import ssl
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(self.sock, server_hostname=self.host)

        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        self.sock.sendall(request.encode())

        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(1024)

        if b"101" not in response.split(b"\r\n")[0]:
            raise ConnectionError(f"WebSocket handshake failed: {response.decode()}")

    def send(self, data: str):
        payload = data.encode()
        frame = self._encode_frame(payload, opcode=0x1)
        self.sock.sendall(frame)

    def recv(self) -> tuple[int, bytes]:
        """Returns (opcode, payload). opcode: 1=text, 2=binary, 8=close, 9=ping, 10=pong"""
        header = self._recv_exact(2)
        opcode = header[0] & 0x0F
        masked = (header[1] & 0x80) != 0
        length = header[1] & 0x7F

        if length == 126:
            length = struct.unpack(">H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._recv_exact(8))[0]

        if masked:
            mask = self._recv_exact(4)
            payload = bytearray(self._recv_exact(length))
            for i in range(len(payload)):
                payload[i] ^= mask[i % 4]
            payload = bytes(payload)
        else:
            payload = self._recv_exact(length)

        if opcode == 9:  # Ping
            self._send_pong(payload)
            return self.recv()

        return opcode, payload

    def close(self):
        if self.sock:
            try:
                self.sock.sendall(self._encode_frame(b"", opcode=0x8))
                self.sock.close()
            except Exception:
                pass

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Connection closed")
            data += chunk
        return data

    def _encode_frame(self, payload: bytes, opcode: int) -> bytes:
        frame = bytearray()
        frame.append(0x80 | opcode)

        length = len(payload)
        if length < 126:
            frame.append(0x80 | length)
        elif length < 65536:
            frame.append(0x80 | 126)
            frame.extend(struct.pack(">H", length))
        else:
            frame.append(0x80 | 127)
            frame.extend(struct.pack(">Q", length))

        mask = os.urandom(4)
        frame.extend(mask)

        masked = bytearray(payload)
        for i in range(len(masked)):
            masked[i] ^= mask[i % 4]
        frame.extend(masked)

        return bytes(frame)

    def _send_pong(self, payload: bytes):
        self.sock.sendall(self._encode_frame(payload, opcode=0xA))


def find_audio_player() -> str | None:
    for player in AUDIO_PLAYERS:
        if shutil.which(player):
            return player
    return None


def start_streaming_player(sample_rate: int) -> subprocess.Popen | None:
    if not shutil.which("ffplay"):
        return None
    return subprocess.Popen(
        [
            "ffplay",
            "-f", "s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            "-nodisp",
            "-autoexit",
            "-probesize", "32",
            "-analyzeduration", "0",
            "-fflags", "nobuffer+fastseek+flush_packets",
            "-flags", "low_delay",
            "-sync", "ext",
            "-",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def play_with_command(audio_data: bytes, sample_rate: int, player: str) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
        with wave.open(tmp, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)

    try:
        if player == "ffplay":
            cmd = [player, "-nodisp", "-autoexit", tmp_path]
        elif player == "mpv":
            cmd = [player, "--no-video", tmp_path]
        elif player == "vlc":
            cmd = [player, "--intf", "dummy", "--play-and-exit", tmp_path]
        else:
            cmd = [player, tmp_path]

        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        os.unlink(tmp_path)


def synthesize_and_play(
    text: str,
    url: str = "ws://localhost:8000/stream",
    voice: str | None = None,
    output_file: str | None = None,
    stream: bool = False,
    cfg_weight: float = 0.5,
    exaggeration: float = 0.5,
    language_id: str | None = None,
):
    """Connect to chatterbox-tts server and stream audio."""
    audio_data = bytearray()
    sample_rate = 24000
    player_proc = None

    ws = WebSocketClient(url)
    ws.connect()

    try:
        request = {
            "type": "synthesize",
            "text": text,
            "cfg_weight": cfg_weight,
            "exaggeration": exaggeration,
        }
        if voice:
            request["voice"] = voice
        if language_id:
            request["language_id"] = language_id

        ws.send(json.dumps(request))
        print(f"Sent: {text[:50]}{'...' if len(text) > 50 else ''}")

        while True:
            opcode, payload = ws.recv()

            if opcode == 2:  # Binary
                audio_data.extend(payload)
                if stream and player_proc and player_proc.stdin:
                    try:
                        player_proc.stdin.write(payload)
                        player_proc.stdin.flush()
                    except BrokenPipeError:
                        pass
            elif opcode == 1:  # Text
                msg = json.loads(payload.decode())
                msg_type = msg.get("type")

                if msg_type == "start":
                    sample_rate = msg.get("sample_rate", 24000)
                    print(f"Streaming started (sample rate: {sample_rate} Hz)")
                    # Start player immediately on "start" message
                    if stream:
                        player_proc = start_streaming_player(sample_rate)
                        if player_proc:
                            print("Player ready...")
                        else:
                            print("Warning: ffplay not available for streaming")
                elif msg_type == "progress":
                    print(f"Progress: chunk {msg['chunk']}/{msg['total_chunks']}")
                elif msg_type == "complete":
                    print(f"Complete! Duration: {msg['duration']:.2f}s, Size: {msg['total_bytes']} bytes")
                    if player_proc and player_proc.stdin:
                        player_proc.stdin.close()
                        player_proc.wait()
                    break
                elif msg_type == "error":
                    print(f"Error: {msg['error']}")
                    return
                elif msg_type == "cancelled":
                    print("Cancelled")
                    return
            elif opcode == 8:  # Close
                break
    finally:
        ws.close()

    if not audio_data:
        print("No audio received")
        return

    if output_file:
        with wave.open(output_file, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)
        print(f"Saved to: {output_file}")

    if stream and player_proc:
        return

    player = find_audio_player()
    if player:
        print(f"Playing audio ({player})...")
        play_with_command(bytes(audio_data), sample_rate, player)
    elif not output_file:
        print("No audio player available. Use --output to save to file.")


def main():
    parser = argparse.ArgumentParser(description="WebSocket client for chatterbox-tts server")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("--url", default="ws://localhost:8000/stream", help="WebSocket URL")
    parser.add_argument("--voice", "-v", help="Voice preset name")
    parser.add_argument("--output", "-o", help="Save audio to WAV file")
    parser.add_argument("--stream", "-s", action="store_true",
                        help="Play audio as it arrives (requires ffplay)")
    parser.add_argument("--cfg-weight", type=float, default=0.5,
                        help="CFG weight (0.0-1.0, default: 0.5)")
    parser.add_argument("--exaggeration", type=float, default=0.5,
                        help="Expression exaggeration (0.0-2.0, default: 0.5)")
    parser.add_argument("--language", "-l", help="Language code for multilingual model")
    args = parser.parse_args()

    synthesize_and_play(
        text=args.text,
        url=args.url,
        voice=args.voice,
        output_file=args.output,
        stream=args.stream,
        cfg_weight=args.cfg_weight,
        exaggeration=args.exaggeration,
        language_id=args.language,
    )


if __name__ == "__main__":
    main()
