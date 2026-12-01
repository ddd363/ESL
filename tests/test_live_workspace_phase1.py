"""Phase 1 acceptance tests for the Live Teaching Workspace.

Covers:
- Editable lesson context (multi-focus, objective edits during idle/recording/paused/reload)
- Authoritative student resolution & cross-student isolation
- Shared bounded student context resolver (profile locator + up to 3 earlier lessons)
- Deterministic consensus isolation from legacy DeepSeek utterance refinement and speaker filters
- Copy lesson context Markdown completeness, escaping, and interim omission
- Full tools state preservation across round trips via Streamlit AppTest
- Mocked post-lesson workflows & stage-change background job polling
- Inspector pagination retaining full exports
- Live AI feedback lower panel overflow fixture rendering
"""

import base64
import concurrent.futures
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import lesson_library
import live_runtime
import live_workspace
import teaching_transcript


class FakeSessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


class LessonContextAndIsolationTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="esl_phase1_ctx_")
        self.audio_dir = os.path.join(self.root, "audio")
        self.vault_dir = os.path.join(self.root, "vault")
        os.makedirs(self.audio_dir, exist_ok=True)
        os.makedirs(self.vault_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_focus_areas_and_objective_persistence_is_additive(self):
        lesson_dir = os.path.join(self.audio_dir, "alice_20261201_090000")
        lesson_library.write_lesson_meta(
            lesson_dir,
            student="Alice",
            recorded="2026-12-01 09:00",
            custom_legacy_field="keep-me",
        )

        live_workspace.save_lesson_context_meta(
            lesson_dir,
            focus_areas=["ielts", "Technical English", "IELTS", "not-a-focus"],
            objective="  Improve Task 2 coherence and tense consistency.  ",
        )

        meta_raw = lesson_library.read_lesson_meta(lesson_dir)
        self.assertEqual(meta_raw["student"], "Alice")
        self.assertEqual(meta_raw["recorded"], "2026-12-01 09:00")
        self.assertEqual(meta_raw["custom_legacy_field"], "keep-me")
        self.assertEqual(meta_raw["focus_areas"], ["IELTS", "Technical English"])
        self.assertEqual(meta_raw["objective"], "Improve Task 2 coherence and tense consistency.")

        parsed = live_workspace.read_lesson_context_meta(lesson_dir)
        self.assertEqual(parsed["focus_areas"], ["IELTS", "Technical English"])
        self.assertEqual(parsed["objective"], "Improve Task 2 coherence and tense consistency.")

    def test_tolerates_missing_or_corrupt_metadata(self):
        missing_dir = os.path.join(self.audio_dir, "missing_lesson")
        parsed = live_workspace.read_lesson_context_meta(missing_dir)
        self.assertEqual(parsed, {"student": "", "recorded": "", "focus_areas": [], "objective": ""})

        broken_dir = os.path.join(self.audio_dir, "broken_lesson")
        os.makedirs(broken_dir, exist_ok=True)
        with open(os.path.join(broken_dir, "lesson.json"), "w", encoding="utf-8") as f:
            f.write("{corrupt json")
        parsed_broken = live_workspace.read_lesson_context_meta(broken_dir)
        self.assertEqual(parsed_broken["focus_areas"], [])
        self.assertEqual(parsed_broken["objective"], "")

    def test_loaded_lesson_resolves_its_own_student_not_picker_student(self):
        alice_dir = os.path.join(self.audio_dir, "alice_20261120_100000")
        lesson_library.write_lesson_meta(alice_dir, student="Alice", recorded="2026-11-20 10:00")

        identity = live_workspace.resolve_lesson_identity(
            lesson_dir=alice_dir,
            lesson_state="ended",
            lesson_loaded=True,
            active_session_student="",
            picker_student="Bob",
        )
        self.assertEqual(identity["student"], "Alice")
        self.assertFalse(identity["is_draft"])

        # Older lesson with no student metadata must NOT inherit Bob from picker
        unlabeled_dir = os.path.join(self.audio_dir, "legacy_unlabeled")
        os.makedirs(unlabeled_dir, exist_ok=True)
        unlabeled_id = live_workspace.resolve_lesson_identity(
            lesson_dir=unlabeled_dir,
            lesson_state="ended",
            lesson_loaded=True,
            picker_student="Bob",
        )
        self.assertEqual(unlabeled_id["student"], "")

    def test_bounded_student_context_isolates_students_and_limits_prior_lessons(self):
        # Create vault notes for Alice and Bob
        os.makedirs(os.path.join(self.vault_dir, "Alice"), exist_ok=True)
        with open(os.path.join(self.vault_dir, "Alice", "profile.md"), "w", encoding="utf-8") as f:
            f.write("Alice note: preparing for IELTS academic in March. <script>alert(1)</script>")
        os.makedirs(os.path.join(self.vault_dir, "Bob"), exist_ok=True)
        with open(os.path.join(self.vault_dir, "Bob", "profile.md"), "w", encoding="utf-8") as f:
            f.write("Bob secret note: senior backend engineer interview prep.")

        # Create 4 earlier ended lessons for Alice + 1 for Bob + 1 current Alice lesson
        for idx in range(1, 5):
            ldir = os.path.join(self.audio_dir, f"alice_2026110{idx}_100000")
            lesson_library.write_lesson_meta(ldir, student="Alice", recorded=f"2026-11-0{idx} 10:00")
            with open(os.path.join(ldir, "session_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "ended", "started_at": f"2026-11-0{idx}T10:00:00+00:00"}, f)
            with open(os.path.join(ldir, "words.json"), "w", encoding="utf-8") as f:
                json.dump({"version": 2, "words": [{"source": "student", "word": "Hello.", "start": 0.0, "end": 0.5}]}, f)
            with open(os.path.join(ldir, "live_feedback.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": 2,
                        "feedback": {
                            f"s{idx}": {"status": "ok", "verdict": "issue", "label": f"past tense {idx}"}
                        },
                    },
                    f,
                )

        bob_dir = os.path.join(self.audio_dir, "bob_20261109_100000")
        lesson_library.write_lesson_meta(bob_dir, student="Bob", recorded="2026-11-09 10:00")
        with open(os.path.join(bob_dir, "session_manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"status": "ended", "started_at": "2026-11-09T10:00:00+00:00"}, f)
        with open(os.path.join(bob_dir, "words.json"), "w", encoding="utf-8") as f:
            json.dump({"version": 2, "words": [{"source": "student", "word": "Hi.", "start": 0.0, "end": 0.5}]}, f)
        with open(os.path.join(bob_dir, "live_feedback.json"), "w", encoding="utf-8") as f:
            json.dump(
                {"version": 2, "feedback": {"sb1": {"status": "ok", "verdict": "issue", "label": "bob only issue"}}},
                f,
            )

        current_alice = os.path.join(self.audio_dir, "alice_20261201_100000")
        lesson_library.write_lesson_meta(current_alice, student="Alice", recorded="2026-12-01 10:00")
        with open(os.path.join(current_alice, "session_manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"status": "recording", "started_at": "2026-12-01T10:00:00+00:00"}, f)

        alice_identity = live_workspace.resolve_lesson_identity(
            lesson_dir=current_alice, lesson_state="recording", lesson_loaded=False, picker_student="Bob"
        )
        ctx = live_workspace.load_bounded_student_context(
            alice_identity, audio_root=self.audio_dir, vault_root=self.vault_dir, profile_map_path=""
        )
        self.assertEqual(ctx["student"], "Alice")
        self.assertIn("Alice note", ctx["note_text"])
        self.assertNotIn("Bob secret note", ctx["note_text"])
        self.assertEqual(len(ctx["previous_lessons"]), 3)
        self.assertFalse(any("bob only issue" in line for line in ctx["previous_lessons"]))

        # Open WebUI teaching_context remains backward compatible
        record = {
            "folder": os.path.basename(current_alice),
            "student": "Alice",
            "started_at": "2026-12-01T10:00:00+00:00",
        }
        owui_text = teaching_transcript.teaching_context(record, self.audio_dir, self.vault_dir, {})
        self.assertIn("[ESL lesson context]", owui_text)
        self.assertIn("Student: Alice", owui_text)
        self.assertIn("Alice note", owui_text)
        self.assertNotIn("Bob secret note", owui_text)

        # HTML summary escapes script tag as data
        summary_html = live_workspace.render_live_context_summary_html(
            alice_identity, ["IELTS"], "Practice <b>past tense</b>", ctx
        )
        self.assertNotIn("<script>alert(1)</script>", summary_html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", summary_html)
        self.assertIn("Practice &lt;b&gt;past tense&lt;/b&gt;", summary_html)

        # Cross-student mismatch guard: passing Bob's context with Alice's identity excludes Bob's notes
        bob_identity = live_workspace.resolve_lesson_identity(
            lesson_dir=bob_dir, lesson_state="ended", lesson_loaded=True, picker_student="Alice"
        )
        bob_ctx = live_workspace.load_bounded_student_context(
            bob_identity, audio_root=self.audio_dir, vault_root=self.vault_dir, profile_map_path=""
        )
        guarded_md = live_workspace.build_lesson_context_markdown(
            alice_identity, ["IELTS"], "Alice goal", bob_ctx, []
        )
        self.assertNotIn("Bob secret note", guarded_md)


class RawTranscriptAndCopyTests(unittest.TestCase):
    def setUp(self):
        live_runtime.set_active_session(None)
        live_runtime.get_provider_manager().reset()

    def tearDown(self):
        live_runtime.set_active_session(None)
        live_runtime.get_provider_manager().reset()

    def test_live_view_and_copy_use_deterministic_consensus_both_speakers_and_omit_interim(self):
        words = [
            {"source": "teacher", "word": "Welcome,", "start": 0.5, "end": 1.0, "status": "consensus"},
            {"source": "teacher", "word": "tell", "start": 1.1, "end": 1.4, "status": "consensus"},
            {"source": "teacher", "word": "me", "start": 1.5, "end": 1.7, "status": "consensus"},
            {"source": "teacher", "word": "more.", "start": 1.8, "end": 2.1, "status": "consensus"},
            {"source": "student", "word": "Yesterday", "start": 1.9, "end": 2.4, "status": "consensus"},
            {"source": "student", "word": "I", "start": 2.5, "end": 2.7, "status": "consensus"},
            {"source": "student", "word": "go", "start": 2.8, "end": 3.0, "status": "consensus"},
            {"source": "student", "word": "to", "start": 3.1, "end": 3.2, "status": "consensus"},
            {"source": "student", "word": "school.", "start": 3.3, "end": 3.8, "status": "consensus"},
        ]
        turns = app.group_turns(words)
        # Simulate legacy DeepSeek utterance refinement stored in session_state
        utt_key = app.make_utterance_key(
            turns[1]["source"], turns[1]["start"], turns[1]["end"], turns[1]["text"]
        )
        fake_state = FakeSessionState(
            lesson_state="recording",
            lesson_loaded=False,
            lesson_dir=None,
            student_name="Alice",
            transcript_filter="Student only",
            saved_transcript_filter="Student only",
            deepseek_consensus_on=True,
            deepseek_consensus_switch=True,
            deepseek_utterances={utt_key: "Yesterday I went to school."},
            lesson_words=words,
            lesson_words_deepgram=words,
            lesson_words_gladia=[],
            lesson_words_assemblyai=[],
            lesson_context_focus_input=["IELTS", "Interview practice"],
            lesson_context_objective_input="Focus on past tense.",
            lesson_context_cache={
                "key": "k",
                "data": {"student": "Alice", "note_label": "Student profile", "note_text": "Needs verb forms.", "previous_lessons": []},
            },
            live_feedback={},
            live_feedback_futures={},
            deepseek_utterance_futures={},
        )

        with patch.object(app, "st", type("FakeSt", (), {"session_state": fake_state})()):
            with patch.object(live_runtime, "get_active_session", return_value=None):
                with patch.object(app, "interim_by_source", return_value={"student": "And tomorrow I will"}):
                    snap = app.collect_raw_transcript_snapshot()

        # Raw snapshot must keep deterministic consensus ("go", NOT legacy refined "went") and BOTH speakers
        self.assertEqual(len(snap["turns"]), 2)
        self.assertEqual(snap["turns"][0]["source"], "teacher")
        self.assertEqual(snap["turns"][1]["source"], "student")
        self.assertIn("Yesterday I go to school.", snap["turns"][1]["text"])
        self.assertNotIn("went", snap["turns"][1]["text"])

        identity = {"lesson_key": "draft:alice", "student": "Alice", "lesson_name": "alice_01", "is_draft": False}
        md = live_workspace.build_lesson_context_markdown(
            identity=identity,
            focus_areas=["IELTS", "Interview practice"],
            objective="Focus on past tense.",
            student_context=fake_state["lesson_context_cache"]["data"],
            turns=snap["turns"],
        )
        # Copy output has BOTH speakers, deterministic text, focus, objective, note, and NO interim speech
        self.assertIn("[00:00] Teacher: Welcome, tell me more.", md)
        self.assertIn("[00:01] Student: Yesterday I go to school.", md)
        self.assertNotIn("Yesterday I went to school.", md)
        self.assertNotIn("And tomorrow I will", md)
        self.assertIn("IELTS, Interview practice", md)
        self.assertIn("Focus on past tense.", md)
        self.assertIn("Needs verb forms.", md)

        # Live HTML renders BOTH speakers + distinct interim speech + base64 copy payload
        pane_html = live_workspace.render_live_transcript_html(
            turns=snap["turns"],
            interim=snap["interim"],
            lesson_key=identity["lesson_key"],
            copy_markdown=md,
            format_word_fn=app._format_word_html,
        )
        self.assertIn("Teacher:", pane_html)
        self.assertIn("Student:", pane_html)
        self.assertIn("Student (interim):", pane_html)
        self.assertIn("And tomorrow I will", pane_html)
        self.assertIn('data-interim="true"', pane_html)
        marker = 'data-copy-b64="'
        start_i = pane_html.index(marker) + len(marker)
        end_i = pane_html.index('"', start_i)
        decoded_md = base64.b64decode(pane_html[start_i:end_i]).decode("utf-8")
        self.assertEqual(decoded_md, md)

    def test_draft_context_persists_on_lesson_start_and_mid_recording_edits(self):
        root = tempfile.mkdtemp(prefix="esl_phase1_rec_")
        try:
            lesson_dir = os.path.join(root, "alice_20261201_101500")
            os.makedirs(lesson_dir, exist_ok=True)
            fake_state = FakeSessionState(
                lesson_state="idle",
                lesson_loaded=False,
                lesson_dir=None,
                student_name="Alice",
                lesson_context_draft_focus=["IELTS", "General conversation"],
                lesson_context_draft_objective="Warmup fluency",
                lesson_context_focus_input=["IELTS", "General conversation"],
                lesson_context_objective_input="Warmup fluency",
                lesson_context_bound_key="draft",
                lesson_words=[],
                lesson_words_deepgram=[],
                lesson_words_gladia=[],
                lesson_words_assemblyai=[],
                source_offsets={},
                gladia_source_offsets={},
                assemblyai_source_offsets={},
                deepgram_streamers={},
                gladia_streamers={},
                assemblyai_streamers={},
                lesson_recorders={},
                live_feedback={},
                live_feedback_futures={},
                live_feedback_windows=[],
                live_feedback_was_on=False,
                live_feedback_calls=0,
                live_feedback_errors=0,
                deepseek_utterances={},
                deepseek_utterance_futures={},
                cached_lessons_list=[],
            )
            fake_st = type("FakeSt", (), {"session_state": fake_state})()
            with patch.object(app, "st", fake_st), \
                 patch.object(live_runtime, "get_active_session", return_value=None), \
                 patch.object(live_runtime, "set_active_session"), \
                 patch.object(live_runtime, "get_provider_manager") as mock_pm:
                mock_pm.return_value.start_streams.return_value = None
                app.handle_recorder_event({
                    "event": "lesson_started",
                    "lesson_dir": lesson_dir,
                    "student": "Alice",
                    "sources": {"student": 48000, "teacher": 48000},
                })
                meta = live_workspace.read_lesson_context_meta(lesson_dir)
                self.assertEqual(meta["focus_areas"], ["IELTS", "General conversation"])
                self.assertEqual(meta["objective"], "Warmup fluency")

                # Edit objective mid-recording
                identity = app.get_current_lesson_identity()
                fkey, okey = app._lesson_context_widget_keys(identity)
                fake_state[fkey] = ["IELTS", "Technical English"]
                fake_state[okey] = "Explain distributed caches clearly"
                app.on_lesson_context_changed(focus_key=fkey, obj_key=okey)
                meta_mid = live_workspace.read_lesson_context_meta(lesson_dir)
                self.assertEqual(meta_mid["focus_areas"], ["IELTS", "Technical English"])
                self.assertEqual(meta_mid["objective"], "Explain distributed caches clearly")

                # Pause and edit objective again
                fake_state.lesson_state = "paused"
                fake_state[okey] = "Explain distributed caches + trade-offs"
                app.on_lesson_context_changed(focus_key=fkey, obj_key=okey)
                meta_paused = live_workspace.read_lesson_context_meta(lesson_dir)
                self.assertEqual(meta_paused["objective"], "Explain distributed caches + trade-offs")
        finally:
            shutil.rmtree(root, ignore_errors=True)


class PaginationAndFeedbackPanelTests(unittest.TestCase):
    def test_paginate_items_bounds_rows_cleanly(self):
        items = list(range(1, 102))
        page1, cur1, total_pages, s1, e1 = live_workspace.paginate_items(items, page=1, page_size=25)
        self.assertEqual((len(page1), cur1, total_pages, s1, e1), (25, 1, 5, 1, 25))
        page5, cur5, _, s5, e5 = live_workspace.paginate_items(items, page=99, page_size=25)
        self.assertEqual((len(page5), cur5, s5, e5), (1, 5, 101, 101))

    def test_live_ai_feedback_renders_overflow_fixture_safely(self):
        fixture_items = [
            {
                "category": "Student language",
                "priority": "high" if i % 3 == 0 else "normal",
                "timestamp": f"00:{i:02d}",
                "snippet": f"I go to <work> {i}",
                "observation": f"Observation #{i} for scroll overflow check",
                "action": "Prompt past tense 'went'",
            }
            for i in range(15)
        ]
        html_out = live_workspace.render_live_ai_feedback_html(items=fixture_items)
        self.assertIn('id="live-feedback-pane"', html_out)
        self.assertIn("Observation #14 for scroll overflow check", html_out)
        self.assertNotIn("<work>", html_out)
        self.assertIn("&lt;work&gt;", html_out)


class BackgroundJobPollingTests(unittest.TestCase):
    def test_stage_change_and_completion_trigger_rerun_without_sleep(self):
        root = tempfile.mkdtemp(prefix="esl_phase1_jobs_")
        try:
            lesson_dir = os.path.join(root, "lesson_job_1")
            os.makedirs(lesson_dir, exist_ok=True)
            status_path = os.path.join(lesson_dir, "status.txt")
            with open(status_path, "w", encoding="utf-8") as f:
                f.write("Step 2/5: Running Gladia pre-recorded transcription...")

            pending_future = concurrent.futures.Future()
            rerun_calls = []

            fake_state = FakeSessionState(
                lesson_dir=lesson_dir,
                replicate_future=None,
                synthesis_future=None,
                deepgram_batch_future=None,
                full_pipeline_future=pending_future,
                full_pipeline_last_status="",
                live_feedback_futures={},
                deepseek_utterance_futures={},
                retrospective_run=None,
            )

            class FakeSt:
                session_state = fake_state

                @staticmethod
                def rerun(scope=None):
                    rerun_calls.append(scope)

            with patch.object(app, "st", FakeSt):
                # 1. Stage change triggers one rerun
                app._poll_background_jobs_tick()
                self.assertEqual(len(rerun_calls), 1)
                self.assertEqual(fake_state.full_pipeline_last_status, "Step 2/5: Running Gladia pre-recorded transcription...")

                # 2. Same stage does NOT rerun
                app._poll_background_jobs_tick()
                self.assertEqual(len(rerun_calls), 1)

                # 3. Completion polls job and triggers rerun
                synth_future = concurrent.futures.Future()
                synth_future.set_result({"ok": True, "transcript": "[00:00] Student: Mocked synthesis"})
                fake_state.full_pipeline_future = None
                fake_state.synthesis_future = synth_future
                app._poll_background_jobs_tick()
                self.assertEqual(len(rerun_calls), 2)
                self.assertEqual(fake_state.synthesis_transcript, "[00:00] Student: Mocked synthesis")
                self.assertIsNone(fake_state.synthesis_future)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_completed_legacy_jobs_defer_reopen_during_active_or_paused_recording(self):
        root = tempfile.mkdtemp(prefix="esl_phase1_defer_")
        try:
            active_dir = os.path.join(root, "live_alice")
            past_dir = os.path.join(root, "past_bob")
            os.makedirs(active_dir, exist_ok=True)
            os.makedirs(past_dir, exist_ok=True)
            lesson_library.write_lesson_meta(past_dir, student="Bob", recorded="2026-11-28 10:00")
            with open(os.path.join(past_dir, "words.json"), "w", encoding="utf-8") as f:
                json.dump({"version": 2, "words": [{"source": "student", "word": "Done.", "start": 0.0, "end": 0.5}]}, f)

            dg_future = concurrent.futures.Future()
            dg_future.set_result({"ok": True, "lesson_dir": past_dir, "counts": {"student": 1}})
            fp_future = concurrent.futures.Future()
            fp_future.set_result({"ok": True, "lesson_dir": past_dir, "counts": {"student": 1}})

            fake_state = FakeSessionState(
                lesson_state="recording",
                lesson_dir=active_dir,
                lesson_loaded=False,
                deepgram_batch_future=dg_future,
                deepgram_batch_error="",
                deepgram_batch_note="",
                full_pipeline_future=fp_future,
                full_pipeline_error="",
                full_pipeline_note="",
                deferred_completed_job=None,
                deepgram_streamers={},
                gladia_streamers={},
                assemblyai_streamers={},
                lesson_recorders={},
                live_feedback={},
                live_feedback_futures={},
                live_feedback_windows=[],
                live_feedback_was_on=False,
                live_feedback_calls=0,
                live_feedback_errors=0,
                deepseek_utterances={},
                deepseek_utterance_futures={},
            )
            fake_st = type("FakeSt", (), {"session_state": fake_state})()
            with patch.object(app, "st", fake_st), \
                 patch.object(live_runtime, "get_active_session", return_value=None), \
                 patch.object(app, "load_lesson_into_session") as mock_load:
                # 1. Recording active: Deepgram batch must defer, NOT hijack lesson or kill streams
                app.poll_deepgram_batch_job()
                mock_load.assert_not_called()
                self.assertEqual(fake_state.lesson_dir, active_dir)
                self.assertEqual(fake_state.lesson_state, "recording")
                self.assertEqual(fake_state.deferred_completed_job["lesson_dir"], past_dir)

                # 2. Paused: Full pipeline must also defer
                fake_state.lesson_state = "paused"
                app.poll_full_pipeline_job()
                mock_load.assert_not_called()
                self.assertEqual(fake_state.deferred_completed_job["kind"], "full_pipeline")
                self.assertIn("deferred", fake_state.full_pipeline_note.lower())

                # 3. Still unsafe while ended with active_dir open (don't clobber just-ended lesson)
                fake_state.lesson_state = "ended"
                self.assertFalse(app.apply_deferred_completed_job_if_safe())
                mock_load.assert_not_called()

                # 4. Safe once idle with no lesson open: auto-reopens deferred lesson
                fake_state.lesson_state = "idle"
                fake_state.lesson_dir = None
                self.assertTrue(app.apply_deferred_completed_job_if_safe())
                mock_load.assert_called_once_with(past_dir)
                self.assertIsNone(fake_state.deferred_completed_job)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_compact_context_strip_and_split_divider_markup(self):
        identity = {
            "lesson_key": "lesson:alice",
            "lesson_name": "alice_20261201_080000",
            "student": "Alice",
            "is_draft": False,
        }
        ctx = {
            "student": "Alice",
            "note_label": "Student profile",
            "note_text": "ALICE_NOTE_TOKEN_7721 <tag>",
            "previous_lessons": ["- 2026-11-15 10:00: past tense (2)"],
        }
        strip_html = live_workspace.render_live_context_strip_html(
            identity=identity,
            focus_areas=["IELTS", "Technical English"],
            objective="Practice clear transitions",
            student_context=ctx,
            picker_student="Bob",
        )
        self.assertIn("Alice", strip_html)
        # Full lesson folder identifier moved out of permanently visible strip into details popover
        self.assertNotIn("alice_20261201_080000", strip_html)
        self.assertIn("Next rec: Bob", strip_html)
        self.assertIn("IELTS, Technical English", strip_html)
        self.assertIn("Practice clear transitions", strip_html)
        self.assertIn("ALICE_NOTE_TOKEN_7721 &lt;tag&gt;", strip_html)
        self.assertIn("past tense (2)", strip_html)

        divider_html = live_workspace.render_live_split_divider_html()
        self.assertIn('id="live-split-divider"', divider_html)
        self.assertIn('role="separator"', divider_html)
        self.assertIn('aria-orientation="horizontal"', divider_html)
        self.assertIn('id="live-split-ratio"', divider_html)
        self.assertIn(">60/40<", divider_html)
        self.assertIn('id="live-split-reset-btn"', divider_html)
        self.assertIn(">Reset<", divider_html)

    def test_health_evaluator_distinguishes_all_five_conditions_and_escapes_errors(self):
        identity = {
            "lesson_key": "lesson:alice",
            "lesson_name": "alice_20261201_140000",
            "student": "Alice",
            "is_draft": False,
        }
        healthy_tracks = {
            "student": {"error": None, "samples": 160000, "bytes": 1024 * 1024},
            "teacher": {"error": None, "samples": 160000, "bytes": 1024 * 1024},
        }
        # 1. All required systems healthy
        h_ok = live_workspace.evaluate_live_health(
            lesson_state="recording",
            tracks_info=healthy_tracks,
            providers_info=[
                {"provider": "Deepgram", "track": "student", "active": True, "connecting": False, "error": None, "retries": 0, "events": 5},
                {"provider": "Deepgram", "track": "teacher", "active": True, "connecting": False, "error": None, "retries": 0, "events": 4},
            ],
            identity=identity,
            picker_student="Bob",
            autosave_clock="14:05:47",
            audio_seconds=347.0,
            audio_mb=2.0,
        )
        self.assertEqual(h_ok["level"], "ok")
        self.assertEqual(h_ok["critical_banner"], "")
        details_ok = live_workspace.render_live_health_details_html(h_ok)
        self.assertIn("alice_20261201_140000", details_ok)
        self.assertIn("Bob", details_ok)
        self.assertIn("14:05:47", details_ok)
        self.assertIn("05:47", details_ok)

        # 2. One provider unavailable (Gladia HTTP 402), Deepgram continues for both speakers -> degraded, no extra row
        h_deg = live_workspace.evaluate_live_health(
            lesson_state="recording",
            tracks_info=healthy_tracks,
            providers_info=[
                {"provider": "Deepgram", "track": "student", "active": True, "connecting": False, "error": None, "retries": 0, "events": 5},
                {"provider": "Deepgram", "track": "teacher", "active": True, "connecting": False, "error": None, "retries": 0, "events": 4},
                {"provider": "Gladia", "track": "student", "active": False, "connecting": False, "error": "HTTP 402 <credits>", "retries": 2, "events": 0},
                {"provider": "Gladia", "track": "teacher", "active": False, "connecting": False, "error": "HTTP 402", "retries": 2, "events": 0},
            ],
            identity=identity,
        )
        self.assertEqual(h_deg["level"], "degraded")
        self.assertEqual(h_deg["critical_banner"], "")
        self.assertIn("degraded", h_deg["summary"].lower())
        gladia_rows = [r for r in h_deg["provider_rows"] if r["provider"] == "Gladia"]
        self.assertTrue(all(r["state"] == "error" for r in gladia_rows))
        details_deg = live_workspace.render_live_health_details_html(h_deg)
        self.assertIn("HTTP 402 &lt;credits&gt;", details_deg)
        self.assertNotIn("<credits>", details_deg)

        # 3. One speaker track has no active ASR -> track_down + critical banner
        h_trk = live_workspace.evaluate_live_health(
            lesson_state="recording",
            tracks_info=healthy_tracks,
            providers_info=[
                {"provider": "Deepgram", "track": "student", "active": False, "connecting": False, "error": "WS 1006", "retries": 3, "events": 0},
                {"provider": "Deepgram", "track": "teacher", "active": True, "connecting": False, "error": None, "retries": 0, "events": 4},
            ],
            identity=identity,
        )
        self.assertEqual(h_trk["level"], "track_down")
        self.assertEqual(h_trk["affected_tracks"], ["student"])
        self.assertIn("Student", h_trk["critical_banner"])

        # 4. Transcription stopped on both tracks -> asr_stopped + critical banner
        h_stop = live_workspace.evaluate_live_health(
            lesson_state="recording",
            tracks_info=healthy_tracks,
            providers_info=[
                {"provider": "Deepgram", "track": "student", "active": False, "connecting": False, "error": "timeout", "retries": 3, "events": 0},
                {"provider": "Deepgram", "track": "teacher", "active": False, "connecting": False, "error": "timeout", "retries": 3, "events": 0},
            ],
            identity=identity,
        )
        self.assertEqual(h_stop["level"], "asr_stopped")
        self.assertIn("Transcription stopped", h_stop["critical_banner"])

        # 5. Audio saving failed -> save_error + critical banner
        bad_tracks = {
            "student": {"error": "ENOSPC", "samples": 16000, "bytes": 0},
            "teacher": {"error": None, "samples": 16000, "bytes": 1000},
        }
        h_save = live_workspace.evaluate_live_health(
            lesson_state="recording",
            tracks_info=bad_tracks,
            providers_info=[
                {"provider": "Deepgram", "track": "student", "active": True, "connecting": False, "error": None, "retries": 0, "events": 5},
                {"provider": "Deepgram", "track": "teacher", "active": True, "connecting": False, "error": None, "retries": 0, "events": 4},
            ],
            identity=identity,
        )
        self.assertEqual(h_save["level"], "save_error")
        self.assertIn("Audio save failed", h_save["critical_banner"])
        self.assertIn('role="alert"', live_workspace.render_live_critical_banner_html(h_save))

    def test_stable_turn_ids_and_concise_feedback_placeholder(self):
        turns = [
            {"source": "teacher", "start": 1.24, "text": "First turn."},
            {"source": "student", "start": 1.24, "text": "Overlap turn."},
            {"source": "student", "start": 1.24, "text": "Same bucket turn."},
        ]
        html_t = live_workspace.render_live_transcript_html(
            turns=turns, interim=None, lesson_key="lesson:test", copy_markdown="md"
        )
        self.assertIn('data-turn-id="teacher:12"', html_t)
        self.assertIn('data-turn-id="student:12"', html_t)
        self.assertIn('data-turn-id="student:12:1"', html_t)
        self.assertIn('data-turn-start="1.24"', html_t)

        html_fb_empty = live_workspace.render_live_ai_feedback_html(items=None)
        self.assertIn("Live monitoring not yet enabled.", html_fb_empty)
        self.assertNotIn("Phase 1 workspace active", html_fb_empty)


class AppTestRoundTripTests(unittest.TestCase):
    def test_view_round_trip_preserves_full_tools_state_and_triggers_no_model_calls(self):
        from streamlit.testing.v1 import AppTest

        root = tempfile.mkdtemp(prefix="esl_phase1_apptest_")
        try:
            audio_dir = os.path.join(root, "audio")
            lesson_dir = os.path.join(audio_dir, "alice_20261125_100000")
            os.makedirs(lesson_dir, exist_ok=True)
            lesson_library.write_lesson_meta(
                lesson_dir,
                student="Alice",
                recorded="2026-11-25 10:00",
                focus_areas=["IELTS", "Interview practice"],
                objective="Practice structured answers",
            )
            with open(os.path.join(lesson_dir, "words_consensus.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": 2,
                        "words": [
                            {"source": "teacher", "word": "Hello", "start": 0.0, "end": 0.5, "status": "consensus"},
                            {"source": "student", "word": "Yesterday", "start": 1.0, "end": 1.5, "status": "consensus"},
                            {"source": "student", "word": "I", "start": 1.6, "end": 1.8, "status": "consensus"},
                            {"source": "student", "word": "go", "start": 1.9, "end": 2.1, "status": "consensus"},
                            {"source": "student", "word": "home.", "start": 2.2, "end": 2.6, "status": "consensus"},
                        ],
                    },
                    f,
                )

            script_path = os.path.join(root, "harness_app.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(
                    "import os, app, live_runtime\n"
                    f"app.AUDIO_DIR = {audio_dir!r}\n"
                    "app.audio_recorder_component = lambda **kwargs: None\n"
                    "live_runtime.ensure_ingestion_server = lambda *a, **k: None\n"
                    "app.render_app()\n"
                )

            with patch.dict(os.environ, {"ESL_TEACHING_VAULT_ROOT": os.path.join(root, "vault")}):
                at = AppTest.from_file(script_path, default_timeout=15)
                at.run()
                self.assertFalse(at.exception, str(at.exception))
                # Default view is Live teaching
                self.assertEqual(at.session_state["workspace_view"], "Live teaching")
                self.assertFalse(at.session_state["full_tools_visited"])

                # Switch to Full tools (one click)
                at.button(key="btn_toggle_workspace_view").click().run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertEqual(at.session_state["workspace_view"], "Full tools")
                self.assertTrue(at.session_state["full_tools_visited"])

                # Modify speaker filter and folder-name draft in Full tools
                at.radio(key="transcript_filter").set_value("Student only").run()
                at.text_input(key="lesson_upload_name").set_value("alice custom draft").run()
                self.assertEqual(at.session_state["transcript_filter"], "Student only")
                self.assertEqual(at.session_state["lesson_upload_name"], "alice custom draft")

                # Switch back to Live teaching
                at.button(key="btn_toggle_workspace_view").click().run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertEqual(at.session_state["workspace_view"], "Live teaching")
                # Upload dock remains mounted so lesson_upload_name is still preserved
                self.assertEqual(at.session_state["lesson_upload_name"], "alice custom draft")

                # Switch back to Full tools and confirm state persisted across round trip
                at.button(key="btn_toggle_workspace_view").click().run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertEqual(at.session_state["transcript_filter"], "Student only")
                self.assertEqual(at.session_state["lesson_upload_name"], "alice custom draft")
                self.assertEqual(at.session_state["live_feedback_calls"], 0)

                # Load Alice's lesson from Full tools while picker student is Test (different student)
                load_btn = next(b for b in at.button if b.label == "Load lesson")
                load_btn.click().run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertTrue(at.session_state["lesson_loaded"])

                # Switch back to Live teaching and verify Alice's lesson context is bound & isolated
                at.button(key="btn_toggle_workspace_view").click().run()
                self.assertFalse(at.exception, str(at.exception))
                self.assertEqual(
                    at.session_state["active_lesson_focus"],
                    ["IELTS", "Interview practice"],
                )
                self.assertEqual(
                    at.session_state["active_lesson_objective"],
                    "Practice structured answers",
                )
                # Edit objective and focus inside the Context popover and confirm persistence to lesson.json
                alice_identity = live_workspace.resolve_lesson_identity(
                    lesson_dir=lesson_dir, lesson_state="ended", lesson_loaded=True
                )
                fkey, okey = app._lesson_context_widget_keys(alice_identity)
                at.multiselect(key=fkey).set_value(["IELTS", "Technical English"]).run()
                at.text_input(key=okey).set_value("Updated mid-session objective").run()
                persisted = live_workspace.read_lesson_context_meta(lesson_dir)
                self.assertEqual(persisted["focus_areas"], ["IELTS", "Technical English"])
                self.assertEqual(persisted["objective"], "Updated mid-session objective")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_mocked_legacy_post_lesson_workflows_and_inspector_exports(self):
        root = tempfile.mkdtemp(prefix="esl_phase1_legacy_")
        try:
            lesson_dir = os.path.join(root, "alice_20261126_100000")
            os.makedirs(lesson_dir, exist_ok=True)
            student_audio = os.path.join(lesson_dir, "student.wav")
            teacher_audio = os.path.join(lesson_dir, "teacher.wav")
            with open(student_audio, "wb") as f:
                f.write(b"RIFF" + b"\x00" * 40)
            with open(teacher_audio, "wb") as f:
                f.write(b"RIFF" + b"\x00" * 40)
            lesson_library.write_lesson_meta(lesson_dir, student="Alice", recorded="2026-11-26 10:00")

            dg_words = [
                {"source": "teacher", "word": "How", "start": 0.0, "end": 0.3, "confidence": 0.99},
                {"source": "teacher", "word": "was", "start": 0.4, "end": 0.6, "confidence": 0.99},
                {"source": "teacher", "word": "work?", "start": 0.7, "end": 1.0, "confidence": 0.99},
                {"source": "student", "word": "Yesterday", "start": 1.5, "end": 2.0, "confidence": 0.98},
                {"source": "student", "word": "I", "start": 2.1, "end": 2.2, "confidence": 0.99},
                {"source": "student", "word": "go", "start": 2.3, "end": 2.5, "confidence": 0.95},
                {"source": "student", "word": "office.", "start": 2.6, "end": 3.0, "confidence": 0.96},
            ]
            with patch.object(app, "run_deepgram_prerecorded", side_effect=[
                ({"results": {}}, [w for w in dg_words if w["source"] == "student"]),
                ({"results": {}}, [w for w in dg_words if w["source"] == "teacher"]),
            ]), patch.object(app, "sync_transcript_to_obsidian"):
                dg_res = app.run_deepgram_batch_job(
                    lesson_dir, {"student": student_audio, "teacher": teacher_audio}
                )
            self.assertTrue(dg_res["ok"])
            self.assertTrue(os.path.exists(os.path.join(lesson_dir, "words.json")))
            self.assertTrue(os.path.exists(os.path.join(lesson_dir, "transcript.txt")))

            with patch.object(
                app,
                "run_replicate_transcription",
                return_value=({"segments": [{"start": 1.5, "end": 3.0, "text": "Yesterday I go office."}]}, "[00:01] Yesterday I go office."),
            ):
                rep_res = app.run_replicate_job(student_audio)
            self.assertTrue(rep_res["ok"])
            self.assertTrue(os.path.exists(app.replicate_transcript_path(student_audio)))

            with patch.object(
                app,
                "run_deepseek_synthesis",
                return_value="[00:00] Teacher: How was work?\n\n[00:01] Student: Yesterday I go office.",
            ):
                synth_res = app.run_deepseek_job(lesson_dir, student_audio)
            self.assertTrue(synth_res["ok"])
            self.assertIn("Yesterday I go office.", synth_res["transcript"])
            self.assertTrue(os.path.exists(app.synthesis_transcript_path(student_audio)))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
