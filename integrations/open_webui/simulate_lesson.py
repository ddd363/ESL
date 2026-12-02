"""Run 60 minutes of synthetic audio and ASR through the bridge and real DeepSeek."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
from threading import Thread
from time import monotonic

import httpx
from playwright.sync_api import sync_playwright

from verify_browser import (
    CHROME, RUN_ROOT, MockProvider, ThreadingHTTPServer, assert_linear,
    dismiss_changelog, eventually, free_port, native_history, request, webui,
)

STUDENT = "Synthetic ESL Learner"
EMAIL = "esl-simulation@example.test"
MODEL = "esl-live-lesson"
WIDTH = 30
SAMPLE_RATE = 8000
metrics = []


class DeepSeekProbe(MockProvider):
    """Observe streaming usage while forwarding only synthetic prompts to DeepSeek."""

    def do_GET(self):
        if self.path == "/v1/models":
            self.json_response({"object": "list", "data": [
                {"id": "deepseek-flash", "object": "model", "created": 1, "owned_by": "deepseek"}
            ]})
        else:
            self.send_error(404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            samples = payload["input"]
            if isinstance(samples, str):
                samples = [samples]
            vectors = []
            for index, sample in enumerate(samples):
                values = [0.05] * 16
                for word in str(sample).lower().split():
                    values[hashlib.sha256(word.encode()).digest()[0] % 16] += 1
                norm = math.sqrt(sum(value * value for value in values))
                vectors.append({"index": index, "object": "embedding", "embedding": [v / norm for v in values]})
            self.json_response({"object": "list", "model": "esl-fixture-embedding", "data": vectors})
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        started = monotonic()
        log = {"model": payload["model"], "first_text_s": None, "total_s": None,
               "usage": {}, "messages": payload["messages"], "answer": "", "finish_reason": None}
        with httpx.stream(
            "POST", "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {self.server.deepseek_key}"},
            json=payload, timeout=45, trust_env=False,
        ) as upstream:
            log["status"] = upstream.status_code
            if not upstream.is_success:
                metrics.append(log)
                self.send_error(upstream.status_code, "DeepSeek rejected the synthetic request")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in upstream.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    event = json.loads(line[6:])
                    for choice in event.get("choices", []):
                        text = choice.get("delta", {}).get("content")
                        if text:
                            if log["first_text_s"] is None:
                                log["first_text_s"] = round(monotonic() - started, 3)
                            log["answer"] += text
                        if choice.get("finish_reason"):
                            log["finish_reason"] = choice["finish_reason"]
                    if event.get("usage"):
                        log["usage"] = event["usage"]
                self.wfile.write((line + "\n").encode())
                self.wfile.flush()
        log["total_s"] = round(monotonic() - started, 3)
        metrics.append(log)


def run(browser, runtime, recorder, provider, port, teaching_env):
    audio = RUN_ROOT / "audio"
    vault = RUN_ROOT / "vault"
    (vault / STUDENT).mkdir(parents=True)
    (vault / STUDENT / "Lesson Notes.md").write_text("Learner preference: NIGHT-OWL mnemonic for verb tense. Level B1.")
    references_root = RUN_ROOT / "references"
    references_root.mkdir()
    (references_root / "dimensions.md").write_text(
        "ESL travel exercise reference. The approved activity code is LANTERN-54. Compare two past-tense travel plans."
    )
    teaching_env["ESL_TEACHING_REFERENCE_DIR"] = str(references_root)
    for index, name, label in [(1, STUDENT, "particle placement"), (2, "Different learner", "PRIVATE-OTHER")]:
        folder = audio / f"prior-{index}"
        folder.mkdir(parents=True)
        (folder / "lesson.json").write_text(json.dumps({"student": name, "recorded": "2025-01-02 13:00"}))
        (folder / "transcript.txt").write_text("Synthetic previous lesson")
        (folder / "session_manifest.json").write_text(
            json.dumps({"status": "ended", "started_at": "2025-01-02T00:00:00+00:00"})
        )
        (folder / "live_feedback.json").write_text(
            json.dumps({"feedback": {"one": {"status": "ok", "verdict": "issue", "label": label}}})
        )
    with webui(port, provider, teaching_env) as origin:
        client = httpx.Client(base_url=origin, timeout=15)
        auth = request(client, "POST", "/api/v1/auths/signup",
                       json={"name": "Simulation Teacher", "email": EMAIL, "password": "simulation-only-314159"})
        client.headers["Authorization"] = f"Bearer {auth['token']}"
        ctx = browser.new_context()
        ctx.add_init_script("localStorage.setItem('token', " + json.dumps(auth["token"]) + ")")
        page = ctx.new_page()
        page.goto(origin, wait_until="domcontentloaded")
        page.locator("#chat-input").wait_for()
        dismiss_changelog(page)
        import uuid

        recorder.headers["Authorization"] = f"Bearer {runtime.get_capture_token()}"
        owner = uuid.uuid4().hex
        lesson = request(recorder, "POST", "/lesson/start", json={
            "student": STUDENT, "owner": owner,
            "sources": {"teacher": SAMPLE_RATE, "student": SAMPLE_RATE},
        })
        lesson_dir = lesson["lesson_dir"]
        runtime.lesson_library.write_lesson_meta(lesson_dir, objective="Compare past and present travel.")
        recorder.headers.update({
            "X-Capture-Owner": owner, "X-Lesson-Id": lesson["lesson_id"],
            "X-Capture-Generation": str(lesson["generation"]),
        })
        session = runtime.get_active_session()

        def chat_from_marker():
            with sqlite3.connect(RUN_ROOT / "outbox.sqlite") as db:
                row = db.execute("SELECT chat_id FROM recording").fetchone()
                return row[0] if row else None

        chat = eventually(chat_from_marker, 24, "automatically created lesson chat")
        lesson_link = page.locator(f'a[href="/c/{chat}"]').first
        lesson_link.wait_for(timeout=15000)
        page.goto(f"{origin}{lesson_link.get_attribute('href')}", wait_until="domcontentloaded")
        references = request(client, "GET", "/api/v1/knowledge/")
        if isinstance(references, dict):
            references = references.get("items", [])
        collection = next(item for item in references if item["name"] == "Teaching references")

        def processed():
            result = request(client, "GET", f"/api/v1/knowledge/{collection['id']}/files")
            return any(item["filename"] == "dimensions.md" for item in result["items"])

        eventually(processed, 45, "synthetic knowledge document")

        page.locator("#chat-input").wait_for()
        dismiss_changelog(page)
        initial_history = str(native_history(client, chat))
        assert "NIGHT-OWL" in initial_history and "Compare past and present travel." in initial_history

        checks = {
            10: ("What mnemonic is in the student profile and what prior lesson issue was recorded? Name both.",
                 ("night-owl", "particle placement")),
            30: ("What ferry did the student name at the start of today's lesson? Give the exact name.",
                 ("sapphire ferry",)),
            52: ("What quay did the student actually name in the corrected transcript near the start? Give the exact name.",
                 ("cedar quay",)),
            73: ("What is the approved ESL travel exercise reference activity code? Give just the exercise code.",
                 ("lantern-54",)),
            96: ("There was a topic marker at minute 39. What landmark did the student mention there?",
                 ("marble lighthouse",)),
            119: ("What was the ferry name from my earlier question, and what verb-tense mnemonic does this learner prefer?",
                  ("sapphire ferry", "night-owl")),
        }
        topics = ("travel plans", "past events", "directions", "future journeys", "local landmarks", "travel stories")
        expected_results = []
        durations = []
        words = []
        pcm = (b"\x01\x00" * SAMPLE_RATE) * WIDTH

        def add_words(source, start, line):
            for index, word in enumerate(line.split()):
                begin = start + index * 0.30
                words.append({"source": source, "start": begin, "end": begin + 0.23,
                              "confidence": 0.99, "word": word})

        def milestone(bucket):
            with sqlite3.connect(RUN_ROOT / "outbox.sqlite") as db:
                row = db.execute("SELECT published_bucket FROM recording WHERE chat_id = ?", (chat,)).fetchone()
                return row and row[0] >= bucket

        def feed(bucket):
            topic = topics[(bucket // 10) % len(topics)]
            start = bucket * WIDTH
            student_line = f"I practised {topic} yesterday. I have another example from my last trip."
            if bucket == 0:
                student_line = "We took the Sapphire Ferry from Copper Quay."
            if bucket == 78:
                student_line = "The landmark near the harbour was the Marble Lighthouse."
            if bucket != 2:
                add_words("teacher", start + 1, f"Let's discuss {topic}. Could you tell me what happened?")
                add_words("student", start + 9, student_line)
            if bucket == 15:
                add_words("student", WIDTH * 2 + 3, "This late ASR line belongs before the later transcript.")
            if bucket == 45:
                for word in words:
                    if word["start"] < WIDTH and word["word"] == "Copper":
                        word["word"] = "Cedar"
            # Fixture ASR enters at the finalized-provider boundary. Audio ingestion and storage are real.
            manager = runtime.get_provider_manager()
            with manager.lock:
                manager.retired_words_deepgram = [dict(word) for word in words]
            for source in ("teacher", "student"):
                sent = monotonic()
                ack = request(recorder, "POST", "/chunk", content=pcm, headers={
                    "X-Track-Id": source, "X-Seq": str(bucket), "X-Sample-Rate": str(SAMPLE_RATE)
                })
                durations.append(monotonic() - sent)
                assert ack["ok"] and ack["samples"] == WIDTH * SAMPLE_RATE and ack["status"] == "accepted"

        bucket = 0
        control_seq = 0
        while bucket < 120:
            feed(bucket)
            if bucket == 60:
                control_seq += 1
                request(recorder, "POST", "/lesson/pause", json={
                    "control_seq": control_seq,
                    "expected_seqs": {"student": bucket + 1, "teacher": bucket + 1},
                })
                assert request(recorder, "GET", "/status")["lesson_state"] == "paused"
                control_seq += 1
                request(recorder, "POST", "/lesson/resume", json={"control_seq": control_seq})
            if bucket in checks:
                question, expected = checks[bucket]
                page.locator("#chat-input").fill(question)
                page.locator("#send-message-button").click()
                turn = len(expected_results) + 1
                # One block of recording proceeds independently of the real provider request.
                if bucket == 10:
                    bucket += 1
                    feed(bucket)
                eventually(lambda: len(metrics) >= turn, 60, f"DeepSeek answer {turn}")
                result = metrics[turn - 1]
                assert result["status"] == 200 and result["usage"], result["status"]
                answer = result["answer"].casefold()
                expected_results.append({"question": question, "passed": all(term in answer for term in expected)})
                eventually(lambda: not request(client, "GET", f"/api/tasks/chat/{chat}").get("task_ids"), 20,
                           "native response commit")
                eventually(lambda: any(result["answer"].strip() in str(node.get("content", ""))
                                       for node in native_history(client, chat)["messages"].values()), 15,
                           "saved native reply")
                print(f"Question {turn}: {result['first_text_s']}s first text, {result['usage']['total_tokens']} tokens, "
                      f"coherence {'PASS' if expected_results[-1]['passed'] else 'FAIL'}", flush=True)
            eventually(lambda: milestone(bucket + 1), 10, f"30-second publication {bucket + 1}")
            bucket += 1

        end = request(recorder, "POST", "/lesson/end", json={
            "control_seq": control_seq + 1,
            "expected_seqs": {"student": bucket, "teacher": bucket},
        })
        assert end["complete"], end
        eventually(lambda: len(native_history(client, chat)["messages"]) == 133, 20, "final native transcript")
        history = native_history(client, chat)
        assert_linear(history)
        timestamps = [node for node in history["messages"].values() if node.get("meta", {}).get("esl_revision")]
        assert sum(node["content"].startswith("[Lesson transcript") for node in timestamps) == 120
        late = next(node for node in timestamps if "This late ASR line" in node["content"])
        assert late["content"].startswith("[Lesson transcript 01:00.000–01:30.000]")
        assert late["meta"]["esl_revision"] == 2
        assert len(metrics) == 6 and "PRIVATE-OTHER" not in json.dumps(metrics)
        assert "LANTERN-54" in str(metrics[3]["messages"])
        status = {
            "audio_s": session.get_audio_clock(), "acknowledged_chunks": len(durations),
            "tracks": {source: {"samples": track.samples_received, "dropped": track.dropped_chunks,
                                "duplicates": track.duplicate_chunks, "closed": track.recorder.closed}
                       for source, track in session.tracks.items()},
            "max_ingestion_ack_ms": round(max(durations) * 1000, 2),
            "p95_ingestion_ack_ms": round(sorted(durations)[int(len(durations) * .95) - 1] * 1000, 2),
            "decoded_track_seconds": {},
        }
        for source, track in session.tracks.items():
            audio_file = Path(track.recorder.path)
            assert audio_file.stat().st_size > 44
            with open(os.devnull, "wb") as sink:
                command = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                           "-of", "default=nw=1:nk=1", str(audio_file)]
                status["decoded_track_seconds"][source] = float(subprocess.check_output(command, stderr=sink))
        assert all(abs(seconds - 3600) < 0.1 for seconds in status["decoded_track_seconds"].values())
        ctx.close()
        client.close()

    with webui(port, provider, teaching_env) as origin, httpx.Client(
        base_url=origin, headers={"Authorization": f"Bearer {auth['token']}"}, timeout=15
    ) as client:
        assert native_history(client, chat) == history
        with sqlite3.connect(RUN_ROOT / "outbox.sqlite") as db:
            assert db.execute("SELECT chat_id, finished FROM recording").fetchall() == [(chat, 1)]
    assert len(metrics) == 6
    return {"recording": status, "context_checks": expected_results, "inference_calls": len(metrics),
            "transcript_messages": 120, "native_messages": len(history["messages"]),
            "same_native_history_after_restart": True, "late_asr_revised_in_place": True}


def main():
    print(f"Simulation evidence: {RUN_ROOT}", flush=True)
    os.chdir(RUN_ROOT)
    port = free_port()
    recorder_port = free_port()
    origin = f"http://127.0.0.1:{recorder_port}"
    teaching_env = {
        "ESL_TEACHING_TEACHER_EMAIL": EMAIL, "ESL_TEACHING_TOKEN": "isolated-simulation-token",
        "ESL_TEACHING_AUDIO_ROOT": str(RUN_ROOT / "audio"), "ESL_TEACHING_VAULT_ROOT": str(RUN_ROOT / "vault"),
        "ESL_INGESTION_PORT": str(recorder_port), "ESL_TEACHING_INTERVAL_S": str(WIDTH),
        "ESL_TEACHING_POLL_S": "0.10", "RAG_EMBEDDING_MODEL": "esl-fixture-embedding",
    }
    os.environ.update(teaching_env)
    for name in ("DEEPGRAM_API_KEY", "GLADIA_API_KEY", "ASSEMBLYAI_API_KEY"):
        os.environ[name] = ""
    runtime = importlib.import_module("live_runtime")
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API")
    if not key:
        raise RuntimeError("DeepSeek credential is missing")
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), DeepSeekProbe)
    proxy.deepseek_key = key
    Thread(target=proxy.serve_forever, daemon=True).start()
    runtime.ensure_ingestion_server("127.0.0.1", recorder_port)
    report = {}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=CHROME, headless=True)
            try:
                with httpx.Client(base_url=origin, timeout=10) as recorder:
                    report = run(browser, runtime, recorder, f"http://127.0.0.1:{proxy.server_port}/v1",
                                 port, teaching_env)
            finally:
                browser.close()
        print(json.dumps(report, indent=2), flush=True)
        assert all(check["passed"] for check in report["context_checks"]), "Context checks failed"
    finally:
        (RUN_ROOT / "deepseek-results.json").write_text(
            json.dumps({"result": report, "calls": metrics}, indent=2)
        )
        runtime.stop_ingestion_server()
        proxy.shutdown()
        proxy.server_close()


if __name__ == "__main__":
    main()
