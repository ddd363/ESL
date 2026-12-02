import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

import app
import feedback_retrospective
import live_runtime
import live_workspace
import test_audio_ingestion
import transcript_persistence as persistence
from test_live_workspace_phase1 import FakeSessionState


class TranscriptPublicationTests(unittest.TestCase):
    old = [{"word": "Before", "source": "student", "start": 0, "end": 1}]
    revised = [{"word": "After", "source": "student", "start": 0, "end": 1}]

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.target = self.root / persistence.REVISION_FILE
        self.first = self.publish(self.old, observed_ns=10)["snapshot"]

    def publish(self, words, **kwargs):
        return persistence.publish_transcript_snapshot(
            self.root, raw_dg=words, consensus_words=words, lesson_id="synth-lesson",
            transcript_text=words[0]["word"], **kwargs,
        )

    def assert_last_valid(self):
        self.assertEqual(persistence.read_committed_revision(self.root), self.first)
        self.assertEqual(feedback_retrospective.resolve_lesson_words(str(self.root)), self.old)

    def test_temp_creation_validation_and_commit_failure_preserve_previous_revision(self):
        with patch.object(persistence.tempfile, "NamedTemporaryFile", side_effect=OSError("temp failed")):
            with self.assertRaisesRegex(OSError, "temp failed"):
                self.publish(self.revised)
        self.assert_last_valid()
        with self.assertRaisesRegex(ValueError, "Invalid transcript field"):
            self.publish(self.revised, segments=["invalid"])
        self.assert_last_valid()
        with patch.object(persistence.os, "replace", side_effect=OSError("rename failed")):
            with self.assertRaisesRegex(OSError, "rename failed"):
                self.publish(self.revised, final=True)
        self.assert_last_valid()
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_partial_staged_bytes_are_never_published(self):
        original = persistence.tempfile.NamedTemporaryFile

        class PartialFile:
            def __init__(self, **kwargs):
                self.file = original(**kwargs)

            def __enter__(self):
                file = self.file.__enter__()
                return SimpleNamespace(
                    name=file.name, write=lambda value: file.write(value[:10]),
                    flush=file.flush, fileno=file.fileno,
                )

            def __exit__(self, *args):
                return self.file.__exit__(*args)

        with patch.object(persistence.tempfile, "NamedTemporaryFile", side_effect=PartialFile):
            with self.assertRaisesRegex(OSError, "Written bytes mismatch"):
                self.publish(self.revised)
        self.assert_last_valid()

    def test_export_and_obsidian_failures_leave_coherent_canonical_revision(self):
        second = self.publish(self.revised)["snapshot"]
        real_export = persistence.atomic_write_json

        def fail_projection(path, *args, **kwargs):
            if Path(path).name == "words_consensus.json":
                raise OSError("export failed")
            real_export(path, *args, **kwargs)

        with patch.object(persistence, "atomic_write_json", side_effect=fail_projection):
            with self.assertRaisesRegex(OSError, "export failed"):
                persistence.export_canonical_files(self.root, second)
        self.assertEqual(persistence.read_committed_revision(self.root), second)
        self.assertEqual(feedback_retrospective.resolve_lesson_words(str(self.root)), self.revised)

        def broken_sync(*args):
            raise OSError("sync failed")

        with self.assertRaisesRegex(OSError, "sync failed"):
            persistence.export_canonical_files(self.root, second, sync=broken_sync)
        self.assertEqual(persistence.read_committed_revision(self.root), second)

    def test_late_autosave_and_old_revision_cannot_replace_final_commit(self):
        final = self.publish(self.revised, observed_ns=30, final=True)["snapshot"]
        self.assertTrue(self.publish(self.old, observed_ns=20)["skipped"])
        self.assertTrue(self.publish(self.old, observed_ns=50, final=True, expected_base_revision=1)["skipped"])
        self.assertEqual(persistence.read_committed_revision(self.root), final)

    def test_worker_reads_complete_revision_while_publication_is_pending(self):
        before_replace = threading.Event()
        allow_replace = threading.Event()
        replace = os.replace

        def pause_publish(source, target):
            if Path(target) == self.target:
                before_replace.set()
                if not allow_replace.wait(timeout=5):
                    raise TimeoutError("test did not release canonical publication")
            replace(source, target)

        with (
            patch.object(persistence.os, "replace", side_effect=pause_publish),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as threads,
        ):
            publication = threads.submit(self.publish, self.revised, observed_ns=20)
            try:
                self.assertTrue(before_replace.wait(timeout=5))
                pending = threads.submit(persistence.load_committed_transcript_snapshot, self.root)
                self.assertEqual(pending.result(timeout=2), self.first)
            finally:
                allow_replace.set()
            committed = publication.result(timeout=5)["snapshot"]

        self.assertEqual(persistence.load_committed_transcript_snapshot(self.root), committed)
        self.assertEqual(committed["words_consensus"], self.revised)

    def test_new_batch_variant_leaves_canonical_and_existing_exports_untouched(self):
        persistence.export_canonical_files(self.root, self.first)
        first_text = (self.root / "transcript.txt").read_text()
        revision = app.write_prerecorded_lesson(self.root, self.revised, {})
        self.assertEqual((self.root / "transcript.txt").read_text(), first_text)
        self.assertIn(revision, (self.root / "transcript_batch.txt").read_text())
        self.assertIn("After", (self.root / "transcript_batch.txt").read_text())
        self.assert_last_valid()


class SegmentAndHealthTests(unittest.TestCase):
    def test_revision_keeps_same_speaker_anchor_when_start_moves(self):
        original = [
            {"source": "student", "start": 4.0, "end": 5.5},
            {"source": "teacher", "start": 4.0, "end": 5.5},
        ]
        ids = persistence.assign_segment_ids(original, [])
        revised = [
            {"source": "teacher", "start": 3.5, "end": 5.0},
            {"source": "student", "start": 3.71, "end": 5.5},
        ]
        assigned = persistence.assign_segment_ids(revised, ids)
        self.assertEqual([item["id"] for item in assigned], [ids[1]["id"], ids[0]["id"]])
        split = [
            {"source": "student", "start": 3.71, "end": 4.0},
            {"source": "student", "start": 4.0, "end": 5.5},
        ]
        split_ids = persistence.assign_segment_ids(split, assigned)
        self.assertEqual(len(set(item["id"] for item in split_ids)), 2)
        self.assertIn(ids[0]["id"], {item["id"] for item in split_ids})
        merged = persistence.assign_segment_ids([revised[1]], split_ids)
        self.assertIn(merged[0]["id"], {item["id"] for item in split_ids})

    def test_health_distinguishes_capture_from_transcription_and_finalization(self):
        tracks = {source: {"samples": 48000, "arrival_age": 1} for source in ("teacher", "student")}
        dig = [{"track": source, "active": True} for source in tracks]

        def level(data, providers=dig, **kwargs):
            return live_workspace.evaluate_live_health("recording", data, providers, **kwargs)["level"]

        self.assertEqual(level({}), "track_missing")
        self.assertEqual(level({}, recording_age=1), "starting")
        self.assertEqual(level({"student": tracks["student"]}), "track_missing")
        self.assertEqual(level({**tracks, "teacher": {"samples": 48000, "arrival_age": 5}}), "track_missing")
        self.assertEqual(level({**tracks, "teacher": {"samples": 48000, "writer_drops": 1}}), "save_error")
        self.assertEqual(level(tracks, []), "asr_stopped")
        self.assertEqual(level(tracks, [{"track": src, "connecting": True} for src in tracks]), "starting")
        self.assertEqual(level(tracks), "ok")
        self.assertEqual(level(tracks, transcript_save_error="Failed"), "save_error")
        self.assertEqual(level(tracks, finalization={"complete": False}), "incomplete")


class PaidBoundaryTests(unittest.TestCase):
    def start_capture(self):
        owned = test_audio_ingestion.TestOwnedCapture()
        owned.setUp()
        self.addCleanup(owned.doCleanups)
        started = owned.start()
        for track in owned.tracks:
            self.assertEqual(owned.chunk(started, track, 0)[0], 200)
        return owned, started

    def test_loaded_legacy_results_need_explicit_resume_and_revocation_blocks_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            client = Mock()
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"verdict":"ok"}'))],
            )
            state = FakeSessionState(
                lesson_state="ended", lesson_dir=folder, lesson_loaded=True, workspace_view="Full tools",
                live_feedback_run_id="saved-run", live_feedback_futures={}, live_feedback_calls=0,
                retrospective_run={
                    "run_id": "saved-run", "is_complete": False, "feedback": {},
                    "items": [{"sentence_id": "one", "status": "pending", "payload": {"sentence": "I went."}}],
                },
                deepseek_consensus_switch=True,
            )

            def run_now(func, *args):
                result = concurrent.futures.Future()
                result.set_result(func(*args))
                return result

            fake = SimpleNamespace(session_state=state)
            with patch.object(app, "st", fake), patch.object(app, "deepseek_api_key", return_value="fake"), \
                 patch.object(app, "live_feedback_client", return_value=client), \
                 patch.object(app.LIVE_FEEDBACK_EXECUTOR, "submit", side_effect=run_now), \
                 patch.object(app, "_is_recording_or_paused", return_value=False):
                app.dispatch_retrospective_queue()
                app.dispatch_deepseek_utterances([], [], [], [], 50)
                client.chat.completions.create.assert_not_called()
                app.resume_retrospective()
                self.assertEqual(client.chat.completions.create.call_count, 1)
                scope = app._paid_authorization("retrospective")
                app._revoke_paid_work("retrospective")
                self.assertTrue(app.run_live_feedback_job(
                    "two", "system", "test", {"sentence": "I went."}, "saved-run", scope,
                )["cancelled"])
                state.lesson_dir = folder + "-next"
                app.dispatch_retrospective_queue()
                self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_automatic_scope_disables_queued_retries_at_the_provider_boundary(self):
        owned, started = self.start_capture()
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"verdict":"ok"}'))],
        )
        state = FakeSessionState(
            lesson_state="recording", lesson_dir=started["lesson_dir"], lesson_loaded=False,
            capture_ref=owned.owned(started),
            workspace_view="Full tools", live_feedback_on=True, live_feedback_windows=[],
            live_feedback_futures={}, live_feedback_calls=0, live_feedback={},
        )
        with patch.object(app, "st", SimpleNamespace(session_state=state)), \
             patch.object(app, "get_captured_audio_clock", return_value=3.0), \
             patch.object(app, "deepseek_api_key", return_value="fake"), \
             patch.object(app, "live_feedback_client", return_value=client):
            app.mirror_live_feedback_switch()
            scope = app._paid_authorization("live_feedback")
            self.assertIsNotNone(scope)
            payload = {"sentence": "This is synthetic speech."}
            app.run_live_feedback_job("one", "system", "test", payload, authorization=scope)
            self.assertEqual(client.chat.completions.create.call_count, 1)

            app._toggle_workspace_view()
            self.assertTrue(app.run_live_feedback_job(
                "hidden", "system", "test", payload, authorization=scope,
            )["cancelled"])
            app._toggle_workspace_view()
            state.live_feedback_on = False
            app.mirror_live_feedback_switch()
            self.assertTrue(app.run_live_feedback_job(
                "retry", "system", "test", payload, authorization=scope,
            )["cancelled"])
            self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_automatic_queue_cannot_submit_after_authenticated_end(self):
        owned, started = self.start_capture()
        state = FakeSessionState(
            capture_ref=owned.owned(started), lesson_dir=started["lesson_dir"], lesson_state="recording",
            workspace_view="Full tools", live_feedback_on=True, live_feedback_windows=[],
            live_feedback_futures={}, live_feedback_calls=0, live_feedback={},
        )
        client = Mock()
        release = threading.Event()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(release.wait, 5)
            try:
                with (
                    patch.object(app, "st", SimpleNamespace(session_state=state)),
                    patch.object(app, "deepseek_api_key", return_value="fake"),
                    patch.object(app, "get_captured_audio_clock", return_value=0),
                    patch.object(app, "live_feedback_client", return_value=client),
                    patch.object(app, "LIVE_FEEDBACK_EXECUTOR", executor),
                ):
                    app.mirror_live_feedback_switch()
                    utterances = app._authorize_paid_work("utterances")
                    app.dispatch_live_feedback([{
                        "id": "queued", "source": "student", "start": 1, "end": 2, "word_count": 12,
                        "text": "This synthetic sentence was queued before the session ended.", "words": [],
                    }], [])
                    feedback = state.live_feedback_futures["queued"]
                    refinement = executor.submit(app._run_authorized_utterance, utterances, "queued", client, {})
                    self.assertFalse(feedback.running())
                    self.assertTrue(owned.boundary("end", started, 1)[1]["complete"])
                    self.assertIsNone(live_runtime.capture_from_event(state.capture_ref))
                    self.assertEqual(state.lesson_state, "recording")  # No browser event or rerun.
                    release.set()
                    self.assertTrue(feedback.result(timeout=5)["cancelled"])
                    self.assertTrue(refinement.result(timeout=5)["cancelled"])
                    client.chat.completions.create.assert_not_called()
            finally:
                release.set()

    def test_closure_rejects_a_prepared_http_request_and_allows_in_flight_and_manual_work(self):
        owned, started = self.start_capture()
        capture = live_runtime.capture_from_event(owned.owned(started))
        automatic = live_runtime.PaidDispatchScope(capture.lesson_id, capture)
        retrospective = live_runtime.PaidDispatchScope(capture.lesson_id)
        in_flight = threading.Event()
        preparing = threading.Event()
        release = threading.Event()
        client = live_runtime.openai_client("test-phase1-http-gate", "https://invalid.example/v1", 5)

        def before_gate(request):
            if json.loads(request.content)["model"] == "preparing":
                preparing.set()
                if not release.wait(5):
                    raise TimeoutError("Fixture did not release request preparation")

        def transport(request):
            if json.loads(request.content)["model"] == "in-flight":
                in_flight.set()
                if not release.wait(5):
                    raise TimeoutError("Fixture did not release in-flight response")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"ok"}'}}]})

        send = Mock(side_effect=transport)
        hooks = client._client.event_hooks
        with (
            patch.dict(hooks, {"request": [before_gate, *hooks["request"]]}),
            patch.object(client._client, "_transport_for_url", return_value=httpx.MockTransport(send)),
            patch.object(app, "live_feedback_client", return_value=client),
            patch.object(app, "deepseek_api_key", return_value="fake"),
            concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor,
        ):
            payload = {"sentence": "Synthetic speech"}
            try:
                sent = executor.submit(app.run_live_feedback_job, "one", "system", "in-flight", payload, None, automatic)
                self.assertTrue(in_flight.wait(5))
                waiting = executor.submit(app.run_live_feedback_job, "two", "system", "preparing", payload, None, automatic)
                self.assertTrue(preparing.wait(5))
                closing = executor.submit(owned.boundary, "end", started, 1)
                self.assertTrue(closing.result(timeout=2)[1]["complete"])
                self.assertFalse(sent.done())
            finally:
                release.set()
            self.assertTrue(sent.result(timeout=5)["ok"])
            self.assertTrue(waiting.result(timeout=5)["cancelled"])
            self.assertEqual(send.call_count, 1)
            self.assertTrue(app.run_live_feedback_job("three", "system", "manual", payload, "saved", retrospective)["ok"])
            self.assertEqual(send.call_count, 2)

    def test_lease_closure_revokes_automatic_scope_before_draining_audio(self):
        owned, started = self.start_capture()
        ref = owned.owned(started)
        capture = live_runtime.capture_from_event(ref)
        state = FakeSessionState(capture_ref={**ref, "owner": "unrelated-owner"}, lesson_dir=capture.lesson_dir)
        entered = threading.Event()
        release = threading.Event()
        close_track = capture.tracks["student"].recorder.close

        def drain_track(**kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Fixture did not release audio drain")
            return close_track(**kwargs)

        with (
            patch.object(app, "st", SimpleNamespace(session_state=state)),
            patch.object(app, "deepseek_api_key", return_value="fake"),
            patch.object(app, "live_feedback_client") as client,
            patch.object(capture.tracks["student"].recorder, "close", side_effect=drain_track),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
        ):
            self.assertIsNone(app._authorize_paid_work("live_feedback"))
            state.capture_ref = ref
            scope = app._authorize_paid_work("live_feedback")
            self.assertTrue(scope.allows_dispatch())
            capture.last_client_seen -= 60
            closed = executor.submit(live_runtime.abandon_disconnected_capture)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(capture.state, "finalizing")
                self.assertTrue(app.run_live_feedback_job(
                    "retry", "system", "model", {"sentence": "Synthetic speech"}, authorization=scope,
                )["cancelled"])
                self.assertIsNone(app._authorize_paid_work("utterances"))
                client.assert_not_called()
            finally:
                release.set()
            closed.result(timeout=5)
            self.assertEqual(capture.state, "ended")

    def test_custom_prompt_and_draft_isolation_through_real_widget_round_trip(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audio").mkdir()
            prompt_file = root / "prompt.txt"
            harness = root / "harness.py"
            harness.write_text(
                "import app, live_runtime, lesson_library\n"
                "app.audio_recorder_component = lambda **kwargs: None\n"
                "live_runtime.ensure_ingestion_server = lambda: None\n"
                "lesson_library.load_students = lambda: ['Alpha', 'Beta']\n"
                f"app.AUDIO_DIR = {str(root / 'audio')!r}\n"
                f"app.LIVE_FEEDBACK_PROMPT_PATH = {str(prompt_file)!r}\n"
                "app.render_app()\n", encoding="utf-8",
            )
            with patch.dict(os.environ, {"ESL_TEACHING_VAULT_ROOT": str(root), "ESL_SKIP_AUTO_RENDER": "1"}):
                page = AppTest.from_file(str(harness)).run()
                page.selectbox(key="student_choice").set_value("Alpha").run()
                key = "ctx_obj_" + hashlib.sha1(b"draft:alpha").hexdigest()[:10]
                page.text_input(key=key).set_value("Alpha objective").run()
                page.selectbox(key="student_choice").set_value("Beta").run()
                self.assertEqual(page.session_state["active_lesson_objective"], "")
                self.assertIn("Beta", next(el.value for el in page.markdown if 'id="live-context-summary"' in el.value))
                page.selectbox(key="student_choice").set_value("Alpha").run()
                self.assertEqual(page.session_state["active_lesson_objective"], "Alpha objective")

                page.button(key="btn_toggle_workspace_view").click().run()
                page.text_area(key="live_feedback_prompt").set_value("Synthetic custom prompt").run()
                for _ in range(4):
                    page.button(key="btn_toggle_workspace_view").click().run()
                self.assertFalse(page.exception, str(page.exception))
                self.assertEqual(page.text_area(key="live_feedback_prompt").value, "Synthetic custom prompt")
                self.assertEqual(prompt_file.read_text(), "Synthetic custom prompt")
                restarted = AppTest.from_file(str(harness)).run()
                restarted.button(key="btn_toggle_workspace_view").click().run()
                self.assertEqual(restarted.text_area(key="live_feedback_prompt").value, "Synthetic custom prompt")
