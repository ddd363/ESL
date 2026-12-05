"""Serve the speech prototype and optional local punctuation on IPv4 loopback."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess

from punctuation import MODEL_NAME, PunctuationModel

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / ".punctuation" / MODEL_NAME
MAX_PUNCTUATION_BYTES = 16 * 1024
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/recognition.js": ("recognition.js", "text/javascript"),
    "/transcript.js": ("transcript.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


class PrototypeHandler(BaseHTTPRequestHandler):
    @property
    def local_host(self):
        return f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        asset = ASSETS.get(self.path.partition("?")[0])
        if self.headers.get("Host") != self.local_host or asset is None:
            self.send_error(404)
            return
        filename, content_type = asset
        body = (ROOT / filename).read_bytes()
        if filename == "index.html" and self.server.punctuation:
            body = body.replace(b'data-local-punctuation="false"', b'data-local-punctuation="true"')
        self.send_content(content_type, body)

    def do_POST(self):
        if self.path != "/punctuate" or self.headers.get("Host") != self.local_host or not self.server.punctuation:
            self.send_error(404)
            return
        if self.headers.get("Origin") != f"http://{self.local_host}":
            self.send_error(403)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_PUNCTUATION_BYTES:
                self.send_error(413)
                return
            request = json.loads(self.rfile.read(length))
            text = request.get("text") if isinstance(request, dict) else None
        except (ValueError, UnicodeError):
            self.send_error(400)
            return
        if not isinstance(text, str) or not text.strip():
            self.send_error(400)
            return
        try:
            marks = self.server.punctuation.marks(text)
        except (RuntimeError, ValueError):
            self.send_error(503, "Local punctuation failed")
            return
        self.send_content("application/json", json.dumps({"marks": marks}).encode("utf-8"))

    def send_content(self, content_type, body):
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        connect_src = "'self'" if self.server.punctuation else "'none'"
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            f"connect-src {connect_src}; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), PrototypeHandler)
    except OSError as error:
        parser.exit(1, f"Cannot start prototype on port {args.port}: {error}\n")
    with server:
        server.punctuation = None
        if (MODEL_DIR / "model.int8.onnx").is_file() and (MODEL_DIR / "bpe.vocab").is_file():
            try:
                server.punctuation = PunctuationModel(MODEL_DIR)
            except (ImportError, OSError, RuntimeError):
                print("Local punctuation could not load. Speech recognition and line splitting are available.", flush=True)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Local Speech Recognition at {url} (Ctrl+C to stop)", flush=True)
        if not args.no_open:
            result = subprocess.run(["open", "-a", "Google Chrome", url], check=False)
            if result.returncode:
                print("Open the address above in Google Chrome.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
