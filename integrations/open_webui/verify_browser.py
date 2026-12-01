"""Exercise a real, unmodified Open WebUI build and Chrome against a local mock."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import socket
import subprocess
import tempfile
import sys
import threading
import time

import httpx
from playwright.sync_api import TimeoutError as BrowserTimeout, sync_playwright
from uuid import uuid4

ROOT = Path(__file__).parent.resolve()
RUN_ROOT = Path(tempfile.mkdtemp(prefix="esl-openwebui-"))
REPO = ROOT.parent.parent
BASE_MODEL = "lesson-mock"
MODEL = "lesson-poc"
SIGNUP = {
    "name": "Synthetic Teacher",
    "email": "esl-poc@example.test",
    "password": "poc-only-password-314159",
}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
calls = []
gates = {}
results = []


def say(label):
    print(label, flush=True)
    results.append(label)


class MockProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def json_response(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.json_response({"object": "list", "data": [
                {"id": BASE_MODEL, "object": "model", "created": 1, "owned_by": "poc"}
            ]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls.append(request)
        n = len(calls)
        reply = f"MOCK-ANSWER-{n}"
        base = {"id": f"mock-{n}", "created": int(time.time()), "model": BASE_MODEL}
        usage = {"prompt_tokens": 25, "completion_tokens": 5, "total_tokens": 30}
        if not request.get("stream"):
            self.json_response({
                **base, "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                             "finish_reason": "stop"}], "usage": usage,
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def emit(delta, finish_reason=None, *, final=False):
            chunk = {
                **base, "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                **({"usage": usage} if final else {}),
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.flush()

        emit({"role": "assistant", "content": f"MOCK-STREAMING-{n} "})
        if n in gates and not gates[n].wait(30):
            return
        emit({"content": reply})
        emit({}, "stop", final=True)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def eventually(test, seconds=15, what="condition"):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = test()
        if result:
            return result
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for {what}")


@contextmanager
def webui(port, provider_url, overrides=None):
    data = RUN_ROOT / "data"
    data.mkdir(exist_ok=True)
    env = {
        "PATH": os.environ["PATH"], "PYTHONPATH": str(REPO), "HOME": str(RUN_ROOT / "home"),
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "DATA_DIR": str(data), "ENV": "prod", "CORS_ALLOW_ORIGIN": f"http://127.0.0.1:{port}",
        "FROM_INIT_PY": "true", "STATIC_DIR": str(RUN_ROOT / "static"),
        "ESL_POC_OUTBOX": str(RUN_ROOT / "outbox.sqlite"),
        "WEBUI_SECRET_KEY": "disposable-option3-native-chat-proof",
        "ENABLE_SIGNUP": "true", "WEBUI_AUTH": "true",
        "OFFLINE_MODE": "true", "HF_HUB_OFFLINE": "1",
        "RAG_EMBEDDING_ENGINE": "openai", "RAG_OPENAI_API_BASE_URL": provider_url,
        "RAG_OPENAI_API_KEY": "mock", "ENABLE_OLLAMA_API": "false",
        "OPENAI_API_BASE_URLS": provider_url, "OPENAI_API_KEYS": "mock",
        "ENABLE_TITLE_GENERATION": "false", "ENABLE_TAGS_GENERATION": "false",
        "ENABLE_FOLLOW_UP_GENERATION": "false", "ENABLE_AUTOCOMPLETE_GENERATION": "false",
        "ENABLE_RETRIEVAL_QUERY_GENERATION": "false", "ENABLE_CONTEXT_COMPACTION": "false",
        "ENABLE_MEMORIES": "false", "ENABLE_AUTOMATIONS": "false",
        "ENABLE_WEB_SEARCH": "false", "ENABLE_VERSION_UPDATE_CHECK": "false",
        "ENABLE_PERSISTENT_CONFIG": "false",
    }
    env.update(overrides or {})
    with (RUN_ROOT / "webui.log").open("a") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "bridge:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        origin = f"http://127.0.0.1:{port}"
        try:
            def healthy():
                if server.poll() is not None:
                    raise RuntimeError("WebUI exited. See the run-directory webui.log.")
                try:
                    return httpx.get(f"{origin}/health", timeout=1).status_code == 200
                except httpx.RequestError:
                    return False

            eventually(healthy, 90, "Open WebUI")
            yield origin
        finally:
            for gate in gates.values():
                gate.set()
            server.terminate()
            try:
                server.wait(timeout=12)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def request(client, method, path, **params):
    response = client.request(method, path, **params)
    if not response.is_success:
        raise AssertionError(f"{method} {path}: {response.status_code}: {response.text[:1000]}")
    return response.json()


def segment(key, text, at, *, revision=1, speaker="Student"):
    return {
        "key": key, "revision": revision, "speaker": speaker,
        "start": at, "end": at + 1.25, "text": text,
    }


def native_history(client, chat):
    return request(client, "GET", f"/api/v1/chats/{chat}")["chat"]["history"]


def assert_linear(history):
    nodes, cursor = history["messages"], history["currentId"]
    seen = set()
    child = None
    while cursor:
        assert cursor not in seen, "Conversation cycle"
        seen.add(cursor)
        node = nodes[cursor]
        assert node["childrenIds"] == ([child] if child else []), ("Branch", node)
        child, cursor = cursor, node["parentId"]
    assert seen == set(nodes), "Orphan branch or orphan reply"


def model_text(index):
    return " ".join(str(message.get("content", "")) for message in calls[index]["messages"])


def dismiss_changelog(page):
    try:
        page.get_by_text("Okay, Let's Go!", exact=True).click(timeout=3000)
    except BrowserTimeout:
        pass


def browser_flow(origin, browser):
    api = httpx.Client(base_url=origin, timeout=15)
    auth = request(api, "POST", "/api/v1/auths/signup", json=SIGNUP)
    token = auth["token"]
    api.headers["Authorization"] = f"Bearer {token}"
    models = request(api, "GET", "/api/models")
    assert BASE_MODEL in [entry["id"] for entry in models["data"]], models
    preset = request(api, "POST", "/api/v1/models/create", json={
        "id": MODEL, "base_model_id": BASE_MODEL, "name": "ESL lesson proof",
        "meta": {"capabilities": {"builtin_tools": False}},
        "params": {"function_calling": "legacy", "stream_response": True},
    })
    assert preset["id"] == MODEL
    chat = request(api, "POST", "/api/v1/chats/new", json={
        "chat": {"title": "Synthetic ESL lesson", "models": [MODEL],
                 "history": {"currentId": None, "messages": {}}}
    })["id"]
    stage_path = f"/api/esl-poc/{chat}/segments"

    def stage(*segments, defer=False):
        return request(api, "POST", stage_path, json={"segments": segments, "defer": defer})

    stage(segment("t1", "FIRST-TEACHER spoken sample", 12.25, speaker="Teacher"))
    assert len(calls) == 0
    say("PASS REST native create and first transcript write made zero inference calls")
    verify_native_rest_event(api, origin, browser)

    context = browser.new_context()
    context.add_init_script("localStorage.setItem('token', " + json.dumps(token) + ")")
    page = context.new_page()
    page.set_default_timeout(15000)
    frames = []
    navigations = []
    page.on("framenavigated", lambda frame: navigations.append(frame.url) if frame == page.main_frame else None)
    page.on("websocket", lambda event: event.on("framereceived", lambda payload: frames.append(str(payload))))
    page.on("pageerror", lambda exc: print("PAGE ERROR", str(exc)[:250], flush=True))
    page.goto(f"{origin}/c/{chat}", wait_until="domcontentloaded")
    page.get_by_text("FIRST-TEACHER", exact=False).first.wait_for()
    composer = page.locator('#chat-input')
    composer.wait_for()
    dismiss_changelog(page)
    nav_before = list(navigations)
    composer.fill("Teacher question one")
    stage(segment("s1", "STUDENT-ORIGINAL wording", 15))
    page.get_by_text("STUDENT-ORIGINAL", exact=False).first.wait_for()
    assert composer.inner_text() == "Teacher question one"
    assert navigations == nav_before
    assert any("chat:messages" in frame and "STUDENT-ORIGINAL" in frame for frame in frames)
    assert len(calls) == 0
    say("PASS native WebSocket append appeared while typing, with draft intact and no page navigation")

    stage(segment("s1", "STUDENT-CORRECTED wording", 15, revision=2))
    page.get_by_text("STUDENT-CORRECTED", exact=False).first.wait_for()
    assert page.get_by_text("STUDENT-ORIGINAL", exact=False).count() == 0
    stage(segment("s1", "STUDENT-CORRECTED wording", 15, revision=2))
    stage(segment("s1", "STUDENT-ORIGINAL wording", 15))
    history = native_history(api, chat)
    assert len(history["messages"]) == 2
    assert_linear(history)
    assert len(calls) == 0
    say("PASS earlier segment corrected in place, duplicate and stale revisions ignored, zero inference")

    stage(segment("s2", "PENDING-BEFORE-QUESTION", 20), defer=True)
    started = threading.Event()
    gates[1] = started
    with page.expect_request(lambda sent: sent.method == "POST" and sent.url.endswith("/api/chat/completions")) as event:
        page.locator("#send-message-button").click()
    first_send = event.value.post_data_json
    page.get_by_text("MOCK-STREAMING-1", exact=False).first.wait_for()
    assert len(calls) == 1
    first = model_text(0)
    for canary in ("FIRST-TEACHER", "STUDENT-CORRECTED", "PENDING-BEFORE-QUESTION", "Teacher question one"):
        assert canary in first, first
    assert "STUDENT-ORIGINAL" not in first
    assert first.index("PENDING-BEFORE-QUESTION") < first.index("Teacher question one")
    assert_linear(native_history(api, chat))
    say("PASS pre-send flush rebased a stale parent and mock received current transcript before the question")

    busy = stage(
        segment("t2", "QUEUED-DURING-STREAM", 22, speaker="Teacher"),
        segment("s1", "STUDENT-FINAL wording", 15, revision=3),
    )
    assert busy == {"pending": 2, "busy": True}, busy
    assert "QUEUED-DURING-STREAM" not in str(native_history(api, chat))
    assert len(calls) == 1
    started.set()
    page.get_by_text("MOCK-ANSWER-1", exact=False).first.wait_for()
    page.get_by_text("QUEUED-DURING-STREAM", exact=False).first.wait_for()
    assert "QUEUED-DURING-STREAM" not in first and "STUDENT-FINAL" not in first
    page.get_by_text("STUDENT-FINAL", exact=False).first.wait_for()
    assert len(calls) == 1
    assert_linear(native_history(api, chat))
    assert "already been submitted" in api.post("/api/chat/completions", json=first_send).text
    assert len(calls) == 1
    say("PASS retrying the same teacher send was rejected without another inference call")
    say("PASS transcript queued during generation appeared afterward and the streamed reply stayed intact")

    composer.fill("Teacher question two")
    page.locator("#send-message-button").click()
    page.get_by_text("MOCK-ANSWER-2", exact=False).first.wait_for()
    assert len(calls) == 2
    assert "MOCK-ANSWER-1" in model_text(1)
    assert "QUEUED-DURING-STREAM" in model_text(1)
    assert "Teacher question two" in model_text(1)
    assert "STUDENT-FINAL" in model_text(1) and "STUDENT-CORRECTED" not in model_text(1)
    assert navigations == nav_before
    assert_linear(native_history(api, chat))
    say("PASS second ordinary native turn used the previous answer and the latest transcript")

    page.reload(wait_until="domcontentloaded")
    page.get_by_text("MOCK-ANSWER-2", exact=False).first.wait_for()
    page.get_by_text("STUDENT-FINAL", exact=False).first.wait_for()
    stage(segment("s3", "PENDING-ACROSS-RESTART", 26), defer=True)
    assert "PENDING-ACROSS-RESTART" not in str(native_history(api, chat))
    assert len(calls) == 2
    say("PASS browser reload restored transcript and both answers from native chat storage")
    return api, chat, page


def verify_native_rest_event(api, origin, browser):
    before = len(calls)
    base = request(api, "POST", "/api/v1/chats/new", json={
        "chat": {"title": "Native REST control", "models": [MODEL],
                 "history": {"currentId": None, "messages": {}}}
    })["id"]
    context = browser.new_context()
    token = api.headers["authorization"].split(" ", 1)[1]
    context.add_init_script("localStorage.setItem('token', " + json.dumps(token) + ")")
    page = context.new_page()
    page.goto(f"{origin}/c/{base}", wait_until="domcontentloaded")
    page.locator("#chat-input").wait_for()
    mid = str(uuid4())
    message = {"id": mid, "role": "user", "content": "REST-ONLY-CONTROL",
               "parentId": None, "childrenIds": [], "timestamp": int(time.time()), "models": [MODEL]}
    patch = {"currentId": mid, "messages": {mid: message}}
    request(api, "POST", f"/api/v1/chats/{base}", json={"chat": {"history": patch}})
    # The save route persists the data. Explicitly send the separate native event.
    assert request(api, "POST", f"/api/v1/chats/{base}/messages/{mid}/event",
                   json={"type": "chat:messages", "data": patch}) is True
    page.get_by_text("REST-ONLY-CONTROL", exact=False).first.wait_for(timeout=10000)
    assert len(calls) == before
    say("PASS unwrapped native REST write + REST chat:messages event displayed a message with zero new inference")
    context.close()


def main():
    print(f"Test artifacts: {RUN_ROOT}", flush=True)
    mock = ThreadingHTTPServer(("127.0.0.1", 0), MockProvider)
    thread = threading.Thread(target=mock.serve_forever, daemon=True)
    thread.start()
    provider = f"http://127.0.0.1:{mock.server_port}/v1"
    port = free_port()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, executable_path=CHROME)
            try:
                with webui(port, provider) as origin:
                    api, chat, page = browser_flow(origin, browser)
                with webui(port, provider) as origin:
                    page.goto(f"{origin}/c/{chat}", wait_until="domcontentloaded")
                    page.get_by_text("MOCK-ANSWER-2", exact=False).first.wait_for()
                    composer = page.locator("#chat-input")
                    dismiss_changelog(page)
                    composer.fill("Teacher question three after restart")
                    page.locator("#send-message-button").click()
                    page.get_by_text("MOCK-ANSWER-3", exact=False).first.wait_for()
                    page.get_by_text("PENDING-ACROSS-RESTART", exact=False).first.wait_for()
                    history = native_history(api, chat)
                    assert len(calls) == 3
                    assert all(call["model"] == BASE_MODEL and not call.get("tools") for call in calls)
                    assert len(history["messages"]) == 11, history
                    assert_linear(history)
                    assert "PENDING-ACROSS-RESTART" in model_text(2)
                    assert "MOCK-ANSWER-2" in model_text(2)
                    say("PASS process restart restored all messages and flushed durable pending input before question three")
                say(f"TOTAL {len(calls)} mock inference calls for three teacher sends")
            finally:
                for browser_context in browser.contexts:
                    for page in browser_context.pages:
                        try:
                            page.screenshot(path=str(RUN_ROOT / "last-browser.png"), timeout=2000)
                        except Exception:
                            pass
                browser.close()
    finally:
        (RUN_ROOT / "results.json").write_text(json.dumps({"results": results,
            "inference_calls": calls}, indent=2))
        mock.shutdown()
        mock.server_close()


if __name__ == "__main__":
    main()
