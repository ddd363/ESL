import io
import json
import os
import shutil
import tempfile
import time
import unittest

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

    def test_chunk_ignored_without_session(self):
        live_runtime.set_active_session(None)
        handler = live_runtime.AudioIngestionHandler.__new__(live_runtime.AudioIngestionHandler)
        handler.path = "/chunk"
        handler.headers = {"Content-Length": "20", "X-Track-Id": "student", "X-Seq": "1"}
        handler.rfile = io.BytesIO(b"x" * 20)

        sent_responses = []
        handler._send_json = lambda code, payload: sent_responses.append((code, payload))

        handler.do_POST()

        self.assertEqual(len(sent_responses), 1)
        code, payload = sent_responses[0]
        self.assertEqual(code, 200)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["ignored"], "No active recording session")
        # Ensure no zombie session was created!
        self.assertIsNone(live_runtime.get_active_session())


class TestLessonStartIngestion(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_lesson_start_")
        self.orig_audio_dir = live_runtime.AUDIO_DIR if hasattr(live_runtime, "AUDIO_DIR") else None

    def tearDown(self):
        live_runtime.set_active_session(None)
        pm = live_runtime.get_provider_manager()
        pm.stop_all(block=True)
        pm.reset()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_lesson_start_creates_student_folder_and_metadata(self):
        student_name = "Nurzan"
        req_body = json.dumps({
            "student": student_name,
            "capture_mode": "audio_worklet",
            "sources": {"student": 48000, "teacher": 48000},
        }).encode("utf-8")

        handler = live_runtime.AudioIngestionHandler.__new__(live_runtime.AudioIngestionHandler)
        handler.path = "/lesson/start"
        handler.headers = {"Content-Length": str(len(req_body))}
        handler.rfile = io.BytesIO(req_body)

        sent_responses = []
        handler._send_json = lambda code, payload: sent_responses.append((code, payload))

        handler.do_POST()

        self.assertEqual(len(sent_responses), 1)
        code, payload = sent_responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload.get("ok"))
        lesson_dir = payload.get("lesson_dir")
        self.assertIsNotNone(lesson_dir)
        self.assertIn("nurzan_", lesson_dir)

        # Check session_manifest.json and lesson.json both exist in the SAME directory
        manifest_path = os.path.join(lesson_dir, "session_manifest.json")
        meta_path = os.path.join(lesson_dir, "lesson.json")
        self.assertTrue(os.path.exists(manifest_path))
        self.assertTrue(os.path.exists(meta_path))

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta.get("student"), "Nurzan")

        # Cleanup created audio dir if inside audio/
        if os.path.exists(lesson_dir):
            shutil.rmtree(lesson_dir, ignore_errors=True)

    def test_lesson_start_idempotent_no_duplicate_folders(self):
        student_name = "Nurzan"
        req_body = json.dumps({
            "student": student_name,
            "capture_mode": "audio_worklet",
            "sources": {"student": 48000, "teacher": 48000},
        }).encode("utf-8")

        # First call
        handler1 = live_runtime.AudioIngestionHandler.__new__(live_runtime.AudioIngestionHandler)
        handler1.path = "/lesson/start"
        handler1.headers = {"Content-Length": str(len(req_body))}
        handler1.rfile = io.BytesIO(req_body)
        sent1 = []
        handler1._send_json = lambda code, payload: sent1.append((code, payload))
        handler1.do_POST()

        self.assertEqual(sent1[0][0], 200)
        first_dir = sent1[0][1]["lesson_dir"]

        # Second call (idempotent retry with same student)
        handler2 = live_runtime.AudioIngestionHandler.__new__(live_runtime.AudioIngestionHandler)
        handler2.path = "/lesson/start"
        handler2.headers = {"Content-Length": str(len(req_body))}
        handler2.rfile = io.BytesIO(req_body)
        sent2 = []
        handler2._send_json = lambda code, payload: sent2.append((code, payload))
        handler2.do_POST()

        self.assertEqual(sent2[0][0], 200)
        self.assertEqual(sent2[0][1]["lesson_dir"], first_dir)
        self.assertTrue(sent2[0][1].get("idempotent"))

        # Cleanup
        if os.path.exists(first_dir):
            shutil.rmtree(first_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

