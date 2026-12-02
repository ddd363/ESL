import io
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import uuid
import wave

import lesson_audio

import live_runtime


class TestSessionLogic(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_lesson_")
        self.lesson_dir = os.path.join(self.temp_dir, "lesson_test_123")

    def tearDown(self):
        live_runtime.set_active_session(None)
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_active_lesson_session_sequences_and_duplicates(self):
        session = live_runtime.ActiveLessonSession(
            lesson_dir=self.lesson_dir, student="Test Student", capture_mode="audio_worklet"
        )
        live_runtime.set_active_session(session)

        manifest_path = os.path.join(self.lesson_dir, "session_manifest.json")
        self.assertTrue(os.path.exists(manifest_path))

        # 1. First chunk (seq 0)
        pcm = b"\x00\x00" * 4800  # 4800 samples = 0.1s
        status, ok = session.write_chunk("student", 0, pcm, 48000)
        self.assertTrue(ok)
        self.assertEqual(status, "accepted")

        track = session.tracks["student"]
        self.assertEqual(track.samples_received, 4800)
        self.assertEqual(track.last_seq, 0)
        self.assertEqual(track.dropped_chunks, 0)
        self.assertEqual(track.duplicate_chunks, 0)

        # 2. Duplicate chunk (seq 0 again)
        status, ok = session.write_chunk("student", 0, pcm, 48000)
        self.assertTrue(ok)
        self.assertEqual(status, "duplicate")
        # Samples should NOT have doubled
        self.assertEqual(track.samples_received, 4800)
        self.assertEqual(track.duplicate_chunks, 1)

        # 3. Gap detection (seq 3 instead of 1)
        status, ok = session.write_chunk("student", 3, pcm, 48000)
        self.assertTrue(ok)
        self.assertEqual(status, "accepted")
        self.assertEqual(track.samples_received, 9600)
        self.assertEqual(track.dropped_chunks, 2)  # missing 1 and 2

        # 4. Audio clock calculation
        clock = session.get_audio_clock("student")
        self.assertAlmostEqual(clock, 9600 / 48000.0, places=3)

        # 5. Manifest update
        session.write_manifest()
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["tracks"]["student"]["samples_received"], 9600)
        self.assertEqual(manifest["tracks"]["student"]["last_seq"], 3)

        # 6. Close session
        session.close()
        self.assertEqual(session.state, "ended")
        with open(manifest_path, "r", encoding="utf-8") as f:
            final_manifest = json.load(f)
        self.assertEqual(final_manifest["status"], "ended")

class TestOwnedCapture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.tracks = {"student": 8000, "teacher": 8000}
        self.owner = uuid.uuid4().hex
        self.pcm = b"\x00\x01" * 320
        cwd = os.getcwd()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, cwd)
        os.chdir(temp.name)
        for patcher in (
            patch.object(lesson_audio, "FFMPEG", None),
            patch.object(live_runtime, "get_capture_token", return_value="unit-test-token"),
            patch.object(live_runtime, "APP_EVENT_LOG", os.path.join(temp.name, "events.log")),
            patch.dict(os.environ, {key: "" for key in (
                "DEEPGRAM_API_KEY", "GLADIA_API_KEY", "ASSEMBLYAI_API_KEY", "ESL_TEACHING_TOKEN",
            )}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._cleanup_capture)

    def _cleanup_capture(self):
        if live_runtime.get_active_session():
            live_runtime.finish_active_lesson()
        live_runtime._CLOSED_CAPTURES.clear()

    def post(self, path, body=None, *, headers=None, token=True):
        handler = live_runtime.AudioIngestionHandler.__new__(live_runtime.AudioIngestionHandler)
        handler.path = path
        handler.client_address = ("127.0.0.1", 0)
        data = body if isinstance(body, bytes) else json.dumps(body or {}).encode()
        handler.headers = {
            "Content-Length": str(len(data)),
            "Authorization": "Bearer unit-test-token" if token else "",
            **(headers or {}),
        }
        handler.rfile = io.BytesIO(data)
        responses = []
        handler._send_json = lambda code, payload: responses.append((code, payload))
        handler.do_POST()
        self.assertEqual(len(responses), 1)
        return responses[0]

    def start(self, owner=None):
        status, ack = self.post("/lesson/start", {
            "owner": owner or self.owner, "student": "Synthetic learner", "sources": self.tracks,
        })
        self.assertEqual(status, 200, ack)
        return ack

    def owned(self, ack, owner=None):
        return {"owner": owner or self.owner, "lesson_id": ack["lesson_id"], "generation": ack["generation"]}

    def chunk(self, ack, source, seq, owner=None):
        return self.post("/chunk", self.pcm, headers={
            "X-Capture-Owner": owner or self.owner, "X-Lesson-Id": ack["lesson_id"],
            "X-Capture-Generation": str(ack["generation"]), "X-Track-Id": source,
            "X-Seq": str(seq), "X-Sample-Rate": str(self.tracks[source]),
        })

    def boundary(self, action, ack, count, *, seq=1, **fields):
        return self.post(f"/lesson/{action}", {
            **self.owned(ack), "control_seq": seq,
            "expected_seqs": {track: count for track in self.tracks}, **fields,
        })

    def test_start_is_idempotent_for_the_owner_and_protects_it_from_another_client(self):
        started = self.start()
        self.assertTrue(self.start()["idempotent"])
        self.assertEqual(len(list(Path("audio").iterdir())), 1)
        self.assertEqual(self.post("/lesson/start", {"owner": uuid.uuid4().hex, "sources": self.tracks})[0], 409)
        metadata = json.loads((Path(started["lesson_dir"]) / "lesson.json").read_text())
        self.assertEqual(metadata["student"], "Synthetic learner")
        self.assertEqual(self.post("/lesson/resume", self.owned(started), token=False)[0], 403)

    def test_wait_for_both_tracks_and_deduplicate_after_lost_ack(self):
        capture = self.start()
        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 0)[1]["status"], "accepted")
            self.assertEqual(self.chunk(capture, track, 0)[1]["status"], "duplicate")
        self.assertEqual(self.boundary("pause", capture, 2)[0], 409)
        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 1)[0], 200)
        self.assertTrue(self.boundary("pause", capture, 2)[1]["complete"])
        self.assertEqual(self.chunk(capture, "student", 2)[0], 409)
        self.assertEqual(self.post("/lesson/resume", {**self.owned(capture), "control_seq": 2})[1]["state"], "recording")
        self.assertEqual(self.boundary("end", capture, 3, seq=3)[0], 409)
        self.assertEqual(self.boundary("pause", capture, 2, seq=1)[1]["error"], "Stale capture control")
        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 2)[0], 200)
        ack = self.boundary("end", capture, 3, seq=3)[1]
        self.assertTrue(ack["complete"])
        self.assertEqual(self.boundary("end", capture, 3, seq=3)[1], ack)
        for src, row in ack["tracks"].items():
            self.assertEqual(row["samples_written"], 960)
            self.assertEqual(row["expected_seqs"], 3)
            self.assertEqual(row["missing_count"], 0)
            with wave.open(row["path"]) as wav:
                self.assertEqual(wav.readframes(960), self.pcm * 3)

    def test_incomplete_timeout_and_stale_controls_after_a_new_lesson(self):
        capture = self.start()
        self.assertEqual(self.chunk(capture, "student", 0)[0], 200)
        self.assertEqual(self.chunk(capture, "teacher", 0)[0], 200)
        status, final = self.boundary("end", capture, 2, allow_incomplete=True)
        self.assertEqual(status, 200)
        self.assertFalse(final["complete"])
        self.assertEqual(final["missing_seqs"], {"student": [1], "teacher": [1]})
        new = self.start(owner=uuid.uuid4().hex)
        self.assertEqual(self.chunk(capture, "student", 1)[0], 409)
        self.assertEqual(self.boundary("pause", capture, 2)[0], 409)
        self.assertEqual(self.boundary("end", capture, 2)[1], final)
        self.assertEqual(live_runtime.get_active_session().lesson_id, new["lesson_id"])

    def test_newer_resume_fences_delayed_pause_and_end_and_keeps_both_tracks(self):
        capture = self.start()
        owner = self.owned(capture)

        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 0)[0], 200)
        self.assertEqual(self.post("/lesson/resume", owner)[0], 400)
        for invalid in (-1, True, 1 << 53):
            self.assertEqual(self.post("/lesson/resume", {**owner, "control_seq": invalid})[0], 400)
        first_pause = self.boundary("pause", capture, 1, seq=1)
        self.assertEqual(self.boundary("pause", capture, 1, seq=1), first_pause)

        resume = self.post("/lesson/resume", {**owner, "control_seq": 4})
        self.assertEqual((resume[0], resume[1]["state"], resume[1]["control_seq"]), (200, "recording", 4))
        self.assertEqual(self.post("/lesson/resume", {**owner, "control_seq": 4}), resume)
        for action, seq in (("pause", 1), ("pause", 2), ("end", 3), ("pause", 4)):
            self.assertEqual(self.boundary(action, capture, 1, seq=seq)[1]["error"], "Stale capture control")

        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 1)[0], 200)
        end = self.boundary("end", capture, 2, seq=5)
        self.assertTrue(end[1]["complete"])
        self.assertEqual(self.boundary("end", capture, 2, seq=5, interrupted=True), end)
        self.assertEqual(self.boundary("end", capture, 1, seq=3)[0], 409)
        self.assertEqual(self.boundary("pause", capture, 2, seq=6)[0], 409)
        self.assertEqual(self.post("/lesson/resume", {**owner, "control_seq": 7})[0], 409)
        self.assertEqual(self.boundary("end", capture, 3, seq=8, interrupted=True)[1]["tracks"], end[1]["tracks"])
        for track in end[1]["tracks"].values():
            with wave.open(track["path"]) as wav:
                self.assertEqual(wav.readframes(640), self.pcm * 2)

    def test_failed_queue_admission_can_be_retried_at_the_same_sequence(self):
        capture = self.start()
        recorder = live_runtime.get_active_session().tracks["student"].recorder
        with patch.object(recorder, "write", return_value=False):
            self.assertEqual(self.chunk(capture, "student", 0)[0], 503)
        self.assertEqual(self.chunk(capture, "student", 0)[1]["status"], "accepted")

    def test_unconfirmed_pause_can_drain_only_its_tail(self):
        capture = self.start()
        ack = self.boundary("pause", capture, 1, allow_incomplete=True)[1]
        self.assertFalse(ack["complete"])
        self.assertEqual(self.chunk(capture, "teacher", 1)[0], 409)
        for track in self.tracks:
            self.assertEqual(self.chunk(capture, track, 0)[0], 200)
        self.assertTrue(self.boundary("end", capture, 1, seq=2)[1]["complete"])

    def test_disconnected_capture_closes_as_incomplete_and_rejects_stale_chunks(self):
        capture = self.start()
        live_runtime.get_active_session().last_client_seen -= 60
        live_runtime.abandon_disconnected_capture()
        result = self.boundary("end", capture, 0)[1]
        self.assertFalse(result["complete"])
        self.assertIn("connection lost", result["finalization_error"])
        self.assertEqual(self.chunk(capture, "student", 0)[0], 409)


class WriterBoundaryTests(unittest.TestCase):
    def test_writer_pressure_rejects_new_samples_without_evicting_accepted_pcm(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(lesson_audio, "FFMPEG", None), \
             patch.object(lesson_audio, "QUEUE_MAX_CHUNKS", 1):
            recorder = lesson_audio.TrackRecorder(folder, "student", 8000)
            started = threading.Event()
            release = threading.Event()
            original = recorder._emit
            chunk = b"\x00\x01" * 320

            def slow_emit(data):
                started.set()
                release.wait(timeout=1)
                return original(data)

            with patch.object(recorder, "_emit", side_effect=slow_emit):
                try:
                    self.assertTrue(recorder.write(chunk))
                    self.assertTrue(started.wait(timeout=1))
                    self.assertTrue(recorder.write(chunk))
                    self.assertFalse(recorder.write(chunk))
                finally:
                    release.set()
                    summary = recorder.close()
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["backpressure_count"], 1)
            with wave.open(recorder.path) as file:
                self.assertEqual(file.readframes(960), chunk * 2)

    def test_stalled_writer_close_reports_incomplete(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(lesson_audio, "FFMPEG", None):
            recorder = lesson_audio.TrackRecorder(folder, "student", 8000)
            started = threading.Event()
            release = threading.Event()

            def stalled(_):
                started.set()
                release.wait(timeout=1)
                return False

            with patch.object(recorder, "_emit", side_effect=stalled):
                try:
                    self.assertTrue(recorder.write(b"\0\0" * 320))
                    self.assertTrue(started.wait(timeout=1))
                    summary = recorder.close(timeout=.05)
                    self.assertFalse(summary["ok"])
                    self.assertEqual(summary["incomplete_reason"], "writer_drain_timeout")
                finally:
                    release.set()
                    recorder._thread.join(timeout=1)


if __name__ == "__main__":
    unittest.main()
