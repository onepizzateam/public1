"""Local FastEmbed service kept separate from the vLLM/Hugging Face Hub runtime."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastembed import TextEmbedding

MODEL = os.environ.get("MAS_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
PORT = int(os.environ.get("MAS_EMBED_PORT", "8766"))
MAX_TEXTS = int(os.environ.get("MAS_EMBED_MAX_TEXTS", "512"))
embedder = TextEmbedding(MODEL)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ready", "model": MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/embed":
            self._send(404, {"error": "not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 16 * 1024 * 1024:
                raise ValueError("request body size is outside the allowed range")
            body = json.loads(self.rfile.read(size))
            texts = body.get("texts")
            if not isinstance(texts, list) or not texts or len(texts) > MAX_TEXTS:
                raise ValueError(f"texts must be a list with 1..{MAX_TEXTS} entries")
            if any(not isinstance(text, str) for text in texts):
                raise ValueError("every text must be a string")
            vectors = [vector.tolist() for vector in embedder.embed(texts)]
            self._send(200, {"vectors": vectors})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - contain model/runtime faults at the HTTP boundary.
            self._send(500, {"error": f"embedding failed: {type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        print("EMBED_HTTP", fmt % args, flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(json.dumps({"event": "embed_server_ready", "host": "127.0.0.1",
                      "port": PORT, "model": MODEL}), flush=True)
    server.serve_forever()
