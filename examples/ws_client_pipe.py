#!/usr/bin/env python3
"""WebSocket client that outputs raw PCM to stdout for piping to audio players.

No external dependencies - uses only Python standard library.

Usage:
    python ws_client_pipe.py "Hello world" | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
    python ws_client_pipe.py --voice my-voice "Hello" | aplay -f S16_LE -r 24000 -c 1
    python ws_client_pipe.py "Test" > output.pcm
"""

import argparse
import base64
import json
import os
import socket
import struct
import sys
from urllib.parse import urlparse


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


def synthesize_to_stdout(
    text: str,
    url: str = "ws://localhost:8000/stream",
    voice: str | None = None,
    cfg_weight: float = 0.5,
    exaggeration: float = 0.5,
    language_id: str | None = None,
):
    """Connect to chatterbox-tts server and write PCM audio to stdout."""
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
        print(f"Sent: {text[:50]}{'...' if len(text) > 50 else ''}", file=sys.stderr)

        while True:
            opcode, payload = ws.recv()

            if opcode == 2:  # Binary
                sys.stdout.buffer.write(payload)
                sys.stdout.buffer.flush()
            elif opcode == 1:  # Text
                msg = json.loads(payload.decode())
                msg_type = msg.get("type")

                if msg_type == "start":
                    sample_rate = msg.get("sample_rate", 24000)
                    print(f"Sample rate: {sample_rate} Hz", file=sys.stderr)
                elif msg_type == "progress":
                    print(f"Progress: {msg['chunk']}/{msg['total_chunks']}", file=sys.stderr)
                elif msg_type == "complete":
                    print(f"Complete: {msg['duration']:.2f}s", file=sys.stderr)
                    break
                elif msg_type == "error":
                    print(f"Error: {msg['error']}", file=sys.stderr)
                    sys.exit(1)
                elif msg_type == "cancelled":
                    print("Cancelled", file=sys.stderr)
                    sys.exit(1)
            elif opcode == 8:  # Close
                break
    finally:
        ws.close()


def main():
    parser = argparse.ArgumentParser(
        description="WebSocket client that outputs PCM to stdout",
        epilog="Example: python ws_client_pipe.py 'Hello' | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -"
    )
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("--url", default="ws://localhost:8000/stream", help="WebSocket URL")
    parser.add_argument("--voice", "-v", help="Voice preset name")
    parser.add_argument("--cfg-weight", type=float, default=0.5,
                        help="CFG weight (0.0-1.0, default: 0.5)")
    parser.add_argument("--exaggeration", type=float, default=0.5,
                        help="Expression exaggeration (0.0-2.0, default: 0.5)")
    parser.add_argument("--language", "-l", help="Language code for multilingual model")
    args = parser.parse_args()

    synthesize_to_stdout(
        text=args.text,
        url=args.url,
        voice=args.voice,
        cfg_weight=args.cfg_weight,
        exaggeration=args.exaggeration,
        language_id=args.language,
    )


if __name__ == "__main__":
    main()
