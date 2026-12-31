import json
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml
from skill_recorder.api.examples import import_video_as_demo

SCRIPT = [
    {"start": 0.0, "end": 1.0, "kind": "action", "action": "press_latch", "object": "ram_slot_latch"},
    {"start": 1.0, "end": 2.0, "kind": "action", "action": "grasp_and_place", "object": "ram"},
    {"start": 2.0, "end": 3.0, "kind": "action", "action": "unscrew", "object": "screw"},
]


def make_demo(workspace: Path, *, audio="sine=frequency=440:sample_rate=16000") -> Path:
    video = workspace / "recording.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=10",
         "-f", "lavfi", "-i", audio, "-t", "2",
         "-c:v", "libx264", "-c:a", "aac", str(video)],
        check=True, stdin=subprocess.DEVNULL,
    )
    return Path(import_video_as_demo.run(video, workspace / "demos")["demo_folder"])


def write_fake_models(path: Path, script=SCRIPT) -> Path:
    backend = {
        "type": "fake", "external": False, "script": script,
        "routes": {"default": "fake", "stages": {"reason": "fake"}},
    }
    return _write_settings(path, backend)


def write_server_models(path: Path, endpoint: str) -> tuple[Path, Path]:
    policy = path.with_suffix(".policy.json")
    policy.write_text(json.dumps({
        "schema_version": "1.0",
        "packages": {"skill": {"tiers": ["local"], "external_models": []}},
    }))
    return _write_settings(path, {
        "type": "openai", "endpoint": endpoint, "external": False,
        "routes": {"default": "default", "stages": {"perceive": "perceive"}},
    }), policy


def _write_settings(path: Path, backend: dict) -> Path:
    path.write_text(yaml.safe_dump({
        "settings_version": "0.1", "profile": "sovereign", "backends": {"local": backend},
    }))
    return path


class ModelServer:
    def __init__(self, url: str, hanging: threading.Event) -> None:
        self.url = url
        self.hanging = hanging
        self.requests: list[str] = []
        self.videos: list[str] = []


@contextmanager
def model_server(hang_on: str | None = None, reply=lambda prompt: "ok"):
    hanging, closing = threading.Event(), threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            model.requests.append(self.command)
            if self.path == "/v1/models":
                self.respond({"data": [{"id": "default"}, {"id": "perceive"}]})
            else:
                self.send_error(404)

        def do_POST(self):
            model.requests.append(self.command)
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request["model"] == hang_on:
                hanging.set()
                closing.wait(60)
                return
            content = request["messages"][0]["content"]
            model.videos.extend(part["video_url"]["url"] for part in content if part["type"] == "video_url")
            prompt = content[0]["text"]
            if (answer := reply(prompt)) is None:
                self.send_response(500)
                self.send_header("x-should-retry", "false")  # Disable retries for this response.
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            message = {"role": "assistant", "content": answer}
            self.respond({"choices": [{"message": message}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    model = ModelServer(f"http://127.0.0.1:{server.server_port}/v1", hanging)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    worker.start()
    try:
        yield model
    finally:
        closing.set()
        server.shutdown()
        server.server_close()
        worker.join()
