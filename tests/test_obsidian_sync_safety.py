import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import app
import lesson_library
import live_runtime


class ObsidianSyncSafetyTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.obsidian_dir = os.path.join(self.test_dir, "OBSIDIAN_VAULT")
        os.makedirs(self.obsidian_dir, exist_ok=True)
        self.orig_obsidian_dir = lesson_library.OBSIDIAN_STUDENTS_DIR
        lesson_library.OBSIDIAN_STUDENTS_DIR = self.obsidian_dir

        self.lesson_dir = os.path.join(self.test_dir, "audio", "student_20261014_120000")
        os.makedirs(self.lesson_dir, exist_ok=True)
        lesson_library.write_lesson_meta(
            self.lesson_dir,
            student="TestStudent",
            recorded="2026-10-14 12:00",
        )

    def tearDown(self):
        lesson_library.OBSIDIAN_STUDENTS_DIR = self.orig_obsidian_dir
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_first_sync_creates_obsidian_file(self):
        text = "Lesson: student_20261014_120000\n\n[00:00] Teacher: Hello.\n\n[00:02] Student: Hi there, how are you today?"
        app.sync_transcript_to_obsidian(self.lesson_dir, text)

        expected_path = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", "14-10-2026 12-00 TestStudent.md")
        self.assertTrue(os.path.exists(expected_path))
        with open(expected_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content, text)

    def test_growing_transcript_updates_file_and_creates_backup(self):
        initial_text = (
            "Lesson: student_20261014_120000\n\n"
            "[00:00] Teacher: Hello there.\n\n"
            "[00:05] Student: Hello, I am ready for the lesson today."
        )
        app.sync_transcript_to_obsidian(self.lesson_dir, initial_text)

        target_file = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", "14-10-2026 12-00 TestStudent.md")
        self.assertTrue(os.path.exists(target_file))

        # Growing transcript with more dialogue
        longer_text = (
            initial_text + "\n\n"
            "[00:15] Teacher: Let's discuss business presentations and how to structure slides effectively.\n\n"
            "[00:25] Student: That sounds great because I have a big client meeting tomorrow morning."
        )
        app.sync_transcript_to_obsidian(self.lesson_dir, longer_text)

        with open(target_file, "r", encoding="utf-8") as f:
            updated_content = f.read()
        self.assertEqual(updated_content, longer_text)

        backup_file = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", ".backups", "14-10-2026 12-00 TestStudent.md.bak")
        self.assertTrue(os.path.exists(backup_file))
        with open(backup_file, "r", encoding="utf-8") as bf:
            backup_content = bf.read()
        self.assertEqual(backup_content, initial_text)

    def test_truncated_text_losing_half_conversation_is_rejected(self):
        full_conversation = (
            "Lesson: student_20261014_120000\n\n"
            "[00:00] Teacher: Good morning, how have you been this past week?\n\n"
            "[00:05] Student: I have been very busy working on our new software release.\n\n"
            "[00:15] Teacher: That sounds exciting. What was the most challenging technical part?\n\n"
            "[00:22] Student: We had to optimize database query performance under high concurrency.\n\n"
            "[00:35] Teacher: Excellent, let's practice explaining that architecture to stakeholders.\n\n"
            "[00:45] Student: Sure, I usually start with the high level system diagram.\n\n"
            "[00:55] Teacher: Good structure. And then discuss the bottlenecks identified in testing.\n\n"
            "[01:05] Student: Yes, exactly. We found table locks were causing high latency."
        )
        app.sync_transcript_to_obsidian(self.lesson_dir, full_conversation)

        target_file = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", "14-10-2026 12-00 TestStudent.md")
        with open(target_file, "r", encoding="utf-8") as f:
            original_content = f.read()

        # Incomplete text: lost second half of conversation
        incomplete_text = (
            "Lesson: student_20261014_120000\n\n"
            "[00:00] Teacher: Good morning, how have you been this past week?\n\n"
            "[00:05] Student: I have been very busy."
        )

        app.sync_transcript_to_obsidian(self.lesson_dir, incomplete_text)

        # Main file must NOT have been overwritten
        with open(target_file, "r", encoding="utf-8") as f:
            current_content = f.read()
        self.assertEqual(current_content, original_content)

        # Sidecar partial file must have been created
        trans_dir = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions")
        sidecars = [f for f in os.listdir(trans_dir) if "partial" in f]
        self.assertEqual(len(sidecars), 1)
        with open(os.path.join(trans_dir, sidecars[0]), "r", encoding="utf-8") as sf:
            sidecar_content = sf.read()
        self.assertEqual(sidecar_content, incomplete_text)

    def test_single_speaker_loss_is_rejected(self):
        two_speaker_dialogue = (
            "Lesson: student_20261014_120000\n\n"
            "[00:00] Teacher: Welcome to class today, let's work on vocabulary.\n\n"
            "[00:05] Student: Thank you, I want to learn more corporate idioms.\n\n"
            "[00:15] Teacher: Great! Have you heard of 'touching base' or 'ballpark figure'?\n\n"
            "[00:25] Student: Yes, I hear 'touch base' in email correspondence all the time."
        )
        app.sync_transcript_to_obsidian(self.lesson_dir, two_speaker_dialogue)

        target_file = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", "14-10-2026 12-00 TestStudent.md")

        # Now simulate a batch job that only had student audio, losing teacher entirely
        student_only_dialogue = (
            "Lesson: student_20261014_120000\n\n"
            "[00:05] Student: Thank you, I want to learn more corporate idioms.\n\n"
            "[00:25] Student: Yes, I hear 'touch base' in email correspondence all the time."
        )

        app.sync_transcript_to_obsidian(self.lesson_dir, student_only_dialogue)

        # Overwrite must be rejected because Teacher was dropped
        with open(target_file, "r", encoding="utf-8") as f:
            current_content = f.read()
        self.assertEqual(current_content, two_speaker_dialogue)

    def test_empty_or_header_only_text_is_rejected(self):
        initial_text = (
            "Lesson: student_20261014_120000\n\n"
            "[00:00] Teacher: Hello.\n\n"
            "[00:05] Student: Hi, I am here."
        )
        app.sync_transcript_to_obsidian(self.lesson_dir, initial_text)

        target_file = os.path.join(self.obsidian_dir, "TestStudent", "transcriptions", "14-10-2026 12-00 TestStudent.md")

        header_only = "Lesson: student_20261014_120000\nSaved: 2026-10-14 12:05:00\n\n"
        app.sync_transcript_to_obsidian(self.lesson_dir, header_only)

        with open(target_file, "r", encoding="utf-8") as f:
            current_content = f.read()
        self.assertEqual(current_content, initial_text)


class LiveRuntimeRetireSafetyTests(unittest.TestCase):
    def test_stop_all_harvests_active_streamer_words_before_close_completes(self):
        pm = live_runtime.ProviderManager()
        fake_streamer = MagicMock()
        fake_streamer.snapshot.return_value = {
            "final_words": [
                {"word": "hello", "start": 1.0, "end": 1.5, "confidence": 0.95},
                {"word": "world", "start": 1.6, "end": 2.0, "confidence": 0.98},
            ]
        }
        fake_streamer.audio_seconds_sent.return_value = 2.0

        pm.deepgram_streamers["student"] = fake_streamer

        # Calling stop_all() should immediately harvest snapshot words into retired_words_deepgram
        pm.stop_all(block=True)

        raw_words = pm.collect_raw_words("deepgram")
        self.assertEqual(len(raw_words), 2)
        self.assertEqual([w["word"] for w in raw_words], ["hello", "world"])


if __name__ == "__main__":
    unittest.main()
