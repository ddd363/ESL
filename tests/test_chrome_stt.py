import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chrome_stt
import live_runtime as runtime
import live_monitor
import monitor_analysis as analysis
import teaching_transcript
import transcript_persistence


class ChromeCaptureTest(unittest.TestCase):
    def test_local_capture_persists_segments_without_any_cloud_provider(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "DEEPGRAM_API_KEY": "fixture", "GLADIA_API_KEY": "fixture", "ASSEMBLYAI_API_KEY": "fixture",
            "ESL_TEACHING_TOKEN": "teaching-fixture", "ESL_TEACHING_AUDIO_ROOT": "audio",
        }), patch.object(runtime, "APP_EVENT_LOG", str(Path(folder) / "events.log")), patch.multiple(
            runtime, DeepgramStreamingClient=DEFAULT, GladiaStreamingClient=DEFAULT,
            AssemblyAIStreamingClient=DEFAULT,
        ) as providers, patch.object(chrome_stt, "punctuation_marks", return_value=["", "", "."]):
            cwd = os.getcwd()
            self.addCleanup(os.chdir, cwd)
            os.chdir(folder)
            try:
                server = runtime.ensure_ingestion_server("127.0.0.1", 0)
                self.run_capture(server.server_port)
                for provider in providers.values():
                    provider.assert_not_called()
            finally:
                if runtime.get_active_session():
                    runtime.finish_active_lesson()
                runtime.stop_ingestion_server()
                os.chdir(cwd)

    def run_capture(self, port):
        auth = {"Authorization": "Bearer " + runtime.get_capture_token()}
        capture = {"owner": "test_owner_1234567890_abcdef"}

        def post(path, data, status=200, headers=None):
            raw = data if isinstance(data, bytes) else json.dumps(capture | data).encode()
            request = Request(f"http://127.0.0.1:{port}{path}", raw,
                              dict(auth, **(headers or {})), method="POST")
            try:
                with urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, status)
                    return json.load(response)
            except HTTPError as error:
                self.assertEqual(error.code, status)
                return json.load(error)

        args = {"student": "Synthetic Teacher Test", "sources": {"teacher": 16000, "student": 16000}}
        with patch.dict(os.environ, {"ESL_ENABLE_CHROME_STT": "0"}):
            post("/lesson/start", args | {"transcription_engine": chrome_stt.LOCAL}, 400)
        ack = post("/lesson/start", args | {"transcription_engine": chrome_stt.LOCAL})
        capture.update(lesson_id=ack["lesson_id"], generation=ack["generation"])
        post("/lesson/start", args, 409)
        lesson = runtime.get_active_session()

        def pcm(source, seq):
            post("/chunk", b"\1\0" * 4000, headers={
                "X-Capture-Owner": capture["owner"], "X-Lesson-Id": capture["lesson_id"],
                "X-Capture-Generation": str(capture["generation"]), "X-Track-Id": source,
                "X-Seq": str(seq), "X-Sample-Rate": "16000",
            })

        for source in ("teacher", "student"):
            pcm(source, 0)
        runtime.get_provider_manager()._check_and_recover_providers()
        post("/lesson/local", {"kind": "diagnostic", "event": "track-error", "epoch": 0,
                               "source": "student", "attempt": 1})
        final = {"kind": "final", "text": "I am agree", "epoch": 0, "source": "teacher", "attempt": 1, "index": 0}
        post("/lesson/local", final)
        post("/lesson/local", final)
        saved = transcript_persistence.read_committed_revision(lesson.lesson_dir)
        self.assertEqual(saved["source_variant"], chrome_stt.LOCAL)
        self.assertEqual(saved["words"], [])
        self.assertEqual(len(saved["segments"]), 1)
        self.assertEqual(saved["segments"][0]["raw_text"], "I am agree")
        self.assertEqual(saved["segments"][0]["text"], "I am agree.")
        self.assertEqual(saved["transcription"]["diagnostics"]["student"]["errors"], 1)
        request = Request(f"http://127.0.0.1:{port}/teaching/snapshot",
                          headers={"Authorization": "Bearer teaching-fixture"})
        with urlopen(request, timeout=5) as response:
            bridge = json.load(response)["lesson"]
        self.assertEqual(bridge["words"], [])
        self.assertEqual(bridge["segments"], saved["segments"])

        counts = {"teacher": 1, "student": 1}
        post("/lesson/local", {"kind": "boundary", "action": "pause", "epoch": 0, "control_seq": 1})
        self.assertTrue(lesson.chrome.fenced)
        post("/lesson/pause", {"expected_seqs": counts, "control_seq": 1})
        post("/lesson/resume", {"control_seq": 2})
        post("/lesson/local", final | {"text": "stale", "index": 1}, 409)
        pcm("student", 1)
        pcm("teacher", 1)
        post("/lesson/local", final | {"source": "student", "attempt": 2, "epoch": 2})
        end = post("/lesson/end", {"expected_seqs": {"teacher": 2, "student": 2}, "control_seq": 3})
        self.assertTrue(end["complete"])
        saved = transcript_persistence.read_committed_revision(lesson.lesson_dir)
        self.assertTrue(saved["final"])
        self.assertEqual(len(saved["segments"]), 2)
        self.assertTrue(lesson.paid_dispatch_closed)
        self.assertEqual(saved["segments"][1]["timing"], chrome_stt.TIMING)
        blocks = teaching_transcript.transcript_blocks([], 60, saved["segments"])
        self.assertIn("Chrome local", blocks["transcript:0"])
        handoff = json.loads((Path(lesson.lesson_dir) / teaching_transcript.SESSION_FILE).read_text())
        self.assertEqual(handoff["segments"], saved["segments"])
        self.assertEqual(handoff["state"], "ended")
        for source in ("teacher", "student"):
            self.assertEqual(lesson.tracks[source].recorder.bytes_written, 16000)


class ChromeDraftTest(unittest.TestCase):
    def test_monitor_suggests_before_final_respects_fence_and_reconciles(self):
        class Provider:
            label = "Mock"
            model = "fixture"

            def __init__(self):
                self.calls = 0

            def complete(self, messages, authorize):
                authorize()
                self.calls += 1
                dialogue = json.loads(messages[1]["content"])["new_dialogue"]
                assert dialogue[0]["provisional"]
                return json.dumps({"observations": [{
                    "category": "student_performance", "priority": "normal", "evidence": ["n1"],
                    "observation": "General prompt", "action": "Ask for an example", "draft_action": "ask_for_example",
                }]}), {"prompt_tokens": 10, "completion_tokens": 10}

        with tempfile.TemporaryDirectory() as folder:
            capture = SimpleNamespace(lesson_id="fixture", lesson_dir=folder, generation=1,
                                      state="recording", paid_dispatch_closed=False, chrome=chrome_stt.Transcript(),
                                      lock=threading.RLock(), paid_dispatch_lock=threading.Lock(), get_audio_clock=lambda: 20)
            provider = Provider()
            worker = live_monitor.CaptureMonitor(capture, provider)
            worker.start = {"student": 0, "teacher": 0}
            words = [f"word{n}" for n in range(24)]
            interim = {"kind": "interim", "text": " ".join(words), "source": "student", "attempt": 1, "index": 0}
            with patch("chrome_stt.time.monotonic", side_effect=[0, 2.1]):
                capture.chrome.receive(interim, 7)
                capture.chrome.receive(interim, 9)
            worker._refresh()
            worker._poll()
            self.assertEqual(provider.calls, 0)
            worker.enabled = True
            worker._poll()
            worker._poll()
            self.assertEqual(provider.calls, 1)
            self.assertTrue(worker.record["observations"][0]["examples"][0]["evidence"][0]["provisional"])
            self.assertIn("evidence_to_reply_ms", worker.record["last_batch"])

            capture.chrome.receive(interim | {"kind": "final", "text": " ".join(words[:20])}, 62)
            transcript_persistence.publish_transcript_snapshot(folder, lesson_id="fixture",
                source_variant=chrome_stt.LOCAL, segments=capture.chrome.snapshot(), audio_clock_s=62)
            worker._refresh()
            worker._poll()
            self.assertEqual(provider.calls, 1)
            self.assertFalse(worker.record["observations"][0]["examples"][0]["evidence"][0]["provisional"])
            capture.chrome.fenced = True
            self.assertFalse(worker._permitted((worker.activation, worker.config_revision)))

    def test_stable_interim_only_supports_provisional_coaching_and_reconciles(self):
        state = chrome_stt.Transcript()
        text = " ".join(f"word{n}" for n in range(32))
        interim = {"kind": "interim", "text": text, "source": "student", "attempt": 1, "index": 0}
        with patch("chrome_stt.time.monotonic", side_effect=[0, 2.1]):
            state.receive(interim, 5)
            self.assertFalse(list(state.draft_evidence(0)))
            state.receive(interim, 7)
        draft, = state.draft_evidence(0)
        self.assertTrue(draft["provisional"])
        finding = {"category": "student_performance", "priority": "normal", "evidence": ["n1"],
                   "observation": "Unverified claim", "action": "Free text", "draft_action": "ask_for_example"}
        accepted, rejected = analysis.parse_response(json.dumps({"observations": [
            finding, finding | {"category": "student_language"},
        ]}), {"n1": draft}, analysis.CATEGORIES)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(accepted[0]["action"], analysis.DRAFT_ACTIONS["ask_for_example"])
        self.assertNotIn("Unverified claim", accepted[0]["observation"])

        state.receive(interim | {"kind": "final"}, 61)
        finals = list(chrome_stt.evidence(state.snapshot()[0], 1))
        current = analysis.current_evidence(draft | {"new": True}, analysis.evidence_index(finals))
        self.assertFalse(current["provisional"])
        rows, backlog = analysis.candidate_batch(finals, [draft], {"student": 0}, 61, 90)
        self.assertEqual([r["sentence"] for key, r in rows.items() if key.startswith("n")], [finals[1]["sentence"]])
        changed = finals[0] | {"text": "different words"}
        self.assertIsNone(analysis.current_evidence(draft | {"new": True}, analysis.evidence_index([changed])))

    def test_fenced_or_ended_interim_clears(self):
        state = chrome_stt.Transcript()
        result = {"kind": "interim", "source": "teacher", "attempt": 1, "index": 0, "text": "Unfinished"}
        state.receive(result, 3)
        self.assertEqual(state.interim(), {"teacher": "Unfinished"})
        state.receive(result | {"kind": "clear-interim"}, 3)
        self.assertEqual(state.interim(), {})
