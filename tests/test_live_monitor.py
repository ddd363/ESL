"""Mocked lifecycle, canonical evidence, privacy, and persistence regressions."""

import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpcore
import httpx

import live_monitor as monitor
import live_runtime
import live_workspace
import monitor_analysis as analysis
import test_audio_ingestion
import transcript_persistence as persistence


def words(text, start, source="student", confidence=.99):
    return [
        {"word": token, "source": source, "start": start + i * .2,
         "end": start + i * .2 + .15, "confidence": confidence}
        for i, token in enumerate(text.split())
    ]


def finding(category="student_language", evidence=None, family="discuss-extra-preposition"):
    return {
        "category": category, "priority": "normal", "evidence": evidence or ["n1"],
        "observation": "The exchange shows a specific issue.", "action": "Ask for one concrete example.",
        "issue_family": family,
    }


def response(*findings):
    return json.dumps({"observations": findings})


class ProviderConfigurationTests(unittest.TestCase):
    def test_deepseek_is_default_and_mock_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            provider = monitor.build_provider("synthetic-key")
            self.assertIsInstance(provider, monitor.DeepSeekProvider)
            self.assertEqual((provider.base_url, provider.model), (monitor.BASE_URL, monitor.MODEL))
            self.assertIn("DEEPSEEK_API_KEY", monitor.provider_configuration_error(""))
        with patch.dict(os.environ, {"ESL_MONITOR_PROVIDER": "mock"}, clear=True):
            self.assertIsInstance(monitor.build_provider(None), monitor.MockProvider)
        with patch.dict(os.environ, {"ESL_MONITOR_PROVIDER": "mokk"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ESL_MONITOR_PROVIDER"):
                monitor.build_provider("synthetic-key")

    def test_existing_endpoint_model_and_key_reach_mock_transport(self):
        def reply_to_request(request):
            self.assertEqual(str(request.url), "https://deepseek.invalid/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-key")
            self.assertEqual(json.loads(request.content)["model"], "configured-model")
            return httpx.Response(200, json={"choices": [{"message": {"content": response()}}]})

        with patch.dict(os.environ, {
            "DEEPSEEK_BASE_URL": "https://deepseek.invalid/v1",
            "DEEPSEEK_LIVE_MODEL": "configured-model",
        }, clear=True):
            provider = monitor.build_provider("synthetic-key")
            provider.transport_factory = lambda: httpx.MockTransport(reply_to_request)
            authorize = Mock()
            text, _ = provider.complete([{"role": "user", "content": "Synthetic data"}], authorize)
            self.assertEqual(text, response())
            authorize.assert_called_once()
        with patch.dict(os.environ, {"DEEPSEEK_BASE_URL": "not a URL"}, clear=True):
            self.assertIn("DEEPSEEK_BASE_URL", monitor.provider_configuration_error("synthetic-key"))

    def test_monitor_panel_shows_configuration_error_without_activation(self):
        from streamlit.testing.v1 import AppTest

        script = """
import monitor_ui
identity = dict(lesson_dir=None, lesson_key="draft", student="")
monitor_ui.render(identity, {key})
"""
        with patch.dict(os.environ, {
            "ESL_MONITOR_PROVIDER": "deepseek",
            "DEEPSEEK_BASE_URL": monitor.BASE_URL,
            "DEEPSEEK_LIVE_MODEL": monitor.MODEL,
        }), patch.object(monitor, "build_provider") as build:
            page = AppTest.from_string(script.format(key="None")).run()
            self.assertFalse(page.exception, str(page.exception))
            self.assertEqual(page.button(key="monitor_toggle").label, "AI Off")
            self.assertTrue(any("DeepSeek setup required" in row.value for row in page.markdown))
            self.assertTrue(any("DEEPSEEK_API_KEY" in row.value for row in page.warning))
            configured = AppTest.from_string(script.format(key=repr("synthetic-key"))).run()
            self.assertFalse(configured.exception, str(configured.exception))
            self.assertEqual(configured.button(key="monitor_toggle").label, "AI Off")
            self.assertFalse(configured.warning)
            build.assert_not_called()


class AnalysisTests(unittest.TestCase):
    def test_sections_settle_by_speaker_and_audio_clock_even_with_overlap(self):
        source = words(" ".join(["word"] * 44) + " Still speaking", 10)
        teacher = words("Could you explain why?", 12, "teacher")
        early = analysis.evidence_from_snapshot({
            "revision": 1, "audio_clock_s": 25, "words_consensus": source + teacher,
        })
        self.assertEqual([row["settled"] for row in early], [True, True, False])
        self.assertTrue(all(row["speaker"] == "student" for row in (early[0], early[2])))
        late = analysis.evidence_from_snapshot({"revision": 2, "audio_clock_s": 28, "words_consensus": source + teacher})
        self.assertTrue(late[-1]["settled"])

    def test_schema_rejects_malformed_uncertain_wrong_category_and_invented_quote(self):
        with self.assertRaises(ValueError):
            analysis.parse_response("", {}, ("student_language",))
        cases = [
            (response(finding(evidence=["invented"])), {"n1": "clean"}),
            (response(finding(evidence=["c1"])), {"c1": "clean"}),
            (response(finding("teacher_feedback")), {"n1": "clean"}),
            (response(finding()), {"n1": "uncertain"}),
            (response(finding() | {"observation": 'Student said "invented".'}), {"n1": "clean"}),
            (response(finding() | {"action": 'The student said "invented".'}), {"n1": "clean"}),
        ]
        for payload, evidence in cases:
            with self.subTest(payload=payload, evidence=evidence):
                rows = {key: {"uncertain": ["x"] if flag == "uncertain" else [], "text": "Clean.",
                              "speaker": "student"} for key, flag in evidence.items()}
                accepted, rejected = analysis.parse_response(payload, rows, ("student_language",))
                self.assertFalse(accepted)
                self.assertEqual(len(rejected), 1)
        self.assertEqual(analysis.parse_response(response(), {}, tuple(analysis.CATEGORIES)), ([], []))

    def test_canonical_quote_and_proposed_correction_survive_bad_sibling(self):
        rows = {
            "n1": {"uncertain": [], "text": "We discussed about the issue.", "speaker": "student"},
            "n2": {"uncertain": ["meal"], "text": "It is a meal issue.", "speaker": "student"},
        }
        good = finding() | {
            "category": "Student language", "priority": "Medium", "evidence": "n1",
            "observation": 'The phrase “discussed about” uses an extra preposition.',
            "action": 'Replace "discussed about" with "discussed".',
            "issue_family": "Discuss Extra Preposition", "timestamp": 3600,
        }
        accepted, rejected = analysis.parse_response(
            response(good, finding(evidence=["n2"])), rows, ("student_language",)
        )
        self.assertEqual(rejected, ["Observation cited uncertain or truncated evidence"])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["evidence"][0]["text"], rows["n1"]["text"])
        self.assertEqual(accepted[0]["issue_family"], "discuss-extra-preposition")
        self.assertEqual(accepted[0]["priority"], "normal")
        self.assertNotIn("timestamp", accepted[0])

        messages = analysis.make_messages(
            monitor.Settings(), {"focus_areas": [], "objective": ""}, {
                key: row | {"start": 1, "end": 2} for key, row in rows.items()
            }, []
        )
        dialogue = json.loads(messages[-1]["content"])["new_dialogue"]
        self.assertEqual([row["can_cite"] for row in dialogue], [True, False])

    def test_synthetic_lesson_activities_accept_all_three_categories(self):
        scenes = [
            ("IELTS speaking", "Practice answer development", "It is useful because it saves time.",
             "student_performance", "Ask for one concrete example."),
            ("Professional English", "Practise a concise business recommendation", "We could maybe delay the rollout.",
             "student_performance", "Lead with the recommendation and give a reason."),
            ("Technical English", "Explain the cache invalidation sequence", "After writing, the server updates the cache.",
             "student_performance", "Ask what a client might read between the two steps."),
            ("Interview practice", "Develop a result statement", "The project went well.",
             "student_performance", "Ask for a measurable result."),
            ("General conversation", "Develop natural interaction", "We discussed about the issue.",
             "student_language", "Say we discussed the issue."),
            ("Targeted language", "Practise past tense", "And yesterday I go home.",
             "student_language", "Use went for yesterday."),
            ("System design", "Clarify workload assumptions", "Choose a database immediately.",
             "teacher_feedback", "Ask the student to clarify the read and write workload first."),
        ]
        settings = monitor.Settings()
        for focus, objective, speech, category, action in scenes:
            with self.subTest(focus=focus):
                source = "teacher" if category == "teacher_feedback" else "student"
                evidence = analysis.evidence_from_snapshot({
                    "revision": 1, "audio_clock_s": 25, "words_consensus": words(speech, 8, source),
                })
                rows = {"n1": evidence[0]}
                messages = analysis.make_messages(settings, {"focus_areas": [focus], "objective": objective}, rows, [])
                self.assertEqual(json.loads(messages[1]["content"])["objective"], objective)
                record = finding(category) | {"action": action}
                parsed, rejected = analysis.parse_response(response(record), rows, settings.categories)
                self.assertFalse(rejected)
                self.assertEqual(parsed[0]["evidence"][0]["text"], speech)
                self.assertEqual(parsed[0]["action"], action)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.capture_test = test_audio_ingestion.TestOwnedCapture()
        self.capture_test.setUp()
        self.addCleanup(self.capture_test.doCleanups)
        self.started = self.capture_test.start()
        for source in self.capture_test.tracks:
            self.assertEqual(self.capture_test.chunk(self.started, source, 0)[0], 200)
        self.capture = live_runtime.capture_from_event(self.capture_test.owned(self.started))
        self.requests = []
        self.reply = response()
        self.on_transport = None
        self.worker = monitor.CaptureMonitor(self.capture, monitor.DeepSeekProvider(
            "mock-only", lambda: httpx.MockTransport(self.transport),
        ))
        # Tests step the actual poll synchronously unless a fixture delays it.
        self.worker.thread = Mock()
        self.folder = Path(self.capture.lesson_dir)
        self.publish([], clock=0)

    def transport(self, request):
        self.requests.append(json.loads(request.content))
        if self.on_transport:
            self.on_transport()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 20, "prompt_cache_hit_tokens": 30},
        })

    def publish(self, speech, clock=30):
        previous = persistence.read_committed_revision(self.folder)
        result = persistence.publish_transcript_snapshot(
            self.folder, consensus_words=speech, lesson_id=self.capture.lesson_id, audio_clock_s=clock,
            segments=persistence.assign_segment_ids(live_runtime.lesson_turns.group_turns(speech), previous.get("segments", [])),
        )
        return result["snapshot"]

    def poll(self):
        self.worker._refresh()
        self.worker._poll()

    def test_off_empty_activation_reactivation_budget_and_context_privacy(self):
        live_workspace.save_lesson_context_meta(
            self.folder, focus_areas=["General conversation", "Other"], objective="Develop context-bound feedback",
        )
        self.publish(words("Dialogue from before activation.", .01), clock=5)
        self.poll()
        self.assertEqual(len(self.requests), 0)
        self.worker.configure(monitor.Settings(max_requests=2))
        self.worker.toggle()
        self.poll()
        self.assertEqual(len(self.requests), 0)
        source = words("Dialogue from before activation.", .01) + words("We discussed about the issue.", 8)
        self.publish(source)
        self.reply = response(finding())
        self.poll()
        self.poll()
        self.assertEqual(len(self.requests), 1)
        payload = json.loads(self.requests[0]["messages"][-1]["content"])
        self.assertEqual(self.requests[0]["thinking"], {"type": "disabled"})
        self.assertEqual(self.requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(payload["objective"], "Develop context-bound feedback")
        self.assertEqual(payload["preceding_dialogue"][0]["id"], "c1")
        self.assertEqual(payload["new_dialogue"][0]["id"], "n1")
        self.assertNotIn("optional_student_context", payload)
        self.assertNotIn(str(self.folder), json.dumps(payload))
        self.assertNotIn(self.capture.lesson_id, json.dumps(payload))
        self.worker.toggle()
        self.publish(source + words("Private speech from disabled interval.", 12), clock=18)
        self.poll()
        self.assertEqual(len(self.requests), 1)
        self.worker.configure(monitor.Settings(max_requests=2, history_mode="Selected note excerpt"), "A selected excerpt")
        with patch.object(self.capture, "get_audio_clock", return_value=18):
            self.worker.toggle()
        self.publish(source + words("Private speech from disabled interval.", 12) + words("We discussed about the proposal.", 22), 32)
        self.poll()
        self.assertEqual(len(self.requests), 2)
        payload = json.loads(self.requests[1]["messages"][-1]["content"])
        self.assertNotIn("disabled interval", json.dumps(payload))
        self.assertNotIn("about the issue", json.dumps(payload))
        self.assertEqual(payload["optional_student_context"], "A selected excerpt")
        observation = self.worker.view()["observations"][0]
        self.assertEqual(observation["recurrence"], 2)
        self.assertEqual(self.worker.view()["usage"]["cached"], 60)
        self.publish(source + words("A later sample remains queued.", 34), 40)
        self.poll()
        self.assertEqual(self.worker.view()["status"], "Budget reached")
        self.assertEqual(len(self.requests), 2)

    def test_server_end_after_sdk_preparation_before_transport(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        prepared, release = threading.Event(), threading.Event()

        def prepare():
            prepared.set()
            if not release.wait(3):
                raise TimeoutError

        provider = monitor.DeepSeekProvider("mock-only", lambda: (prepare(), httpx.MockTransport(self.transport))[1])
        self.worker.provider = provider
        thread = threading.Thread(target=self.poll)
        thread.start()
        try:
            self.assertTrue(prepared.wait(2))
            self.assertTrue(self.capture_test.boundary("end", self.started, 1)[1]["complete"])
        finally:
            release.set()
            thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.requests), 0)
        self.assertEqual(self.worker.view()["usage"]["attempts"], 0)

    def test_real_http_transport_fences_end_during_connection_setup(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        connecting, release = threading.Event(), threading.Event()
        stream = Mock(spec=httpcore.NetworkStream)
        stream.start_tls.return_value = stream
        stream.get_extra_info.return_value = None

        class Network(httpcore.NetworkBackend):
            def connect_tcp(self, *args, **kwargs):
                connecting.set()
                if not release.wait(4):
                    raise TimeoutError
                return stream

        def transport():
            actual = httpx.HTTPTransport()
            actual._pool._network_backend = Network()
            return actual

        self.worker.provider = monitor.DeepSeekProvider("mock-only", transport)
        thread = threading.Thread(target=self.poll)
        thread.start()
        try:
            self.assertTrue(connecting.wait(2))
            self.assertTrue(self.capture_test.boundary("end", self.started, 1)[1]["complete"])
        finally:
            release.set()
            thread.join(4)
        self.assertFalse(thread.is_alive())
        stream.start_tls.assert_called_once()
        stream.write.assert_not_called()
        self.assertEqual(self.worker.view()["usage"]["attempts"], 0)

    def test_off_revokes_in_flight_publication_and_retry(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        self.reply = response(finding())
        self.on_transport = self.worker.toggle
        self.poll()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.worker.view()["usage"]["responses"], 1)
        self.assertFalse(self.worker.view()["observations"])

        def fail():
            self.worker.toggle()
            raise httpx.ReadTimeout("fixture")

        self.worker.toggle()
        self.on_transport = fail
        self.publish(words("We discussed about a different issue.", 14))
        self.poll()
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.worker.view()["usage"]["retries"], 0)
        self.assertEqual(self.worker.view()["usage"]["unknown"], 1)

    def test_pause_fences_dispatch_and_dispatched_result_can_publish(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        self.capture.pause()
        self.poll()
        self.assertEqual(len(self.requests), 0)
        self.capture.resume()
        self.reply = response(finding())
        self.on_transport = self.capture.pause
        self.poll()
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(self.worker.view()["paused"])
        self.assertEqual(len(self.worker.view()["observations"]), 1)
        self.capture.resume()
        self.poll()
        self.assertEqual(len(self.requests), 1)

    def test_end_does_not_wait_for_in_flight_request_or_publish_result(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        self.reply = response(finding())
        sent, release = threading.Event(), threading.Event()

        def stall():
            sent.set()
            if not release.wait(4):
                raise TimeoutError

        self.on_transport = stall
        thread = threading.Thread(target=self.poll)
        thread.start()
        try:
            self.assertTrue(sent.wait(2))
            self.assertTrue(self.capture_test.boundary("end", self.started, 1)[1]["complete"])
            self.assertTrue(thread.is_alive())
        finally:
            release.set()
            thread.join(4)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.worker.view()["usage"]["attempts"], 1)
        self.assertFalse(self.worker.view()["observations"])

    def test_rate_limit_charges_bounded_retry_and_malformed_payload_is_visible(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.configure(monitor.Settings(max_requests=2))
        self.worker.toggle()

        def unavailable():
            if len(self.requests) == 1:
                raise monitor.httpx.ReadTimeout("fixture")

        self.on_transport = unavailable
        self.reply = "{}"
        self.poll()
        usage = self.worker.view()["usage"]
        self.assertEqual((usage["attempts"], usage["failures"], usage["retries"], usage["unknown"]), (2, 2, 1, 1))
        self.assertIn("Rejected response", self.worker.view()["error"])
        self.assertFalse(self.worker.view()["observations"])

    def test_authentication_failure_is_visible_and_does_not_retry(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        send = Mock(return_value=httpx.Response(401, json={"error": {"message": "Fixture"}}))
        self.worker.provider.transport_factory = lambda: httpx.MockTransport(send)
        self.poll()
        view = self.worker.view()
        self.assertEqual(view["status"], "DeepSeek access denied")
        self.assertIn("API key", view["error"])
        self.assertEqual(view["usage"]["retries"], 0)
        send.assert_called_once()

    def test_mixed_provider_reply_publishes_valid_feedback_and_saves_safe_diagnostic(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        good = finding() | {
            "observation": 'The phrase "discussed about" has an extra preposition.',
            "action": 'Say "We discussed the issue."',
        }
        bad = finding(evidence=["not-in-transcript"]) | {"observation": "Unpublishable fixture"}
        self.reply = response(good, bad)
        self.poll()
        view = self.worker.view()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(view["status"], "Up to date")
        self.assertEqual(view["usage"]["failures"], 0)
        self.assertEqual([item["action"] for item in view["observations"]], [good["action"]])
        saved = monitor.read_record(self.folder)["last_batch"]
        self.assertIn("Invalid evidence references", saved["validation_error"])
        self.assertNotIn("Unpublishable fixture", saved["validation_error"])

    def test_atomic_monitor_record_teacher_actions_and_transcript_retraction(self):
        self.publish(words("We discussed about the issue.", 8))
        self.worker.toggle()
        self.reply = response(finding())
        self.poll()
        first = monitor.read_record(self.folder)
        observation = first["observations"][0]
        target = self.folder / monitor.FILENAME
        before = target.read_bytes()
        with patch.object(persistence.os, "replace", side_effect=OSError("fixture")):
            self.worker.action(observation["id"], "saved")
        self.assertEqual(target.read_bytes(), before)
        self.assertIn("last committed", self.worker.view()["save_error"])
        self.worker.action(observation["id"], "addressed")
        self.worker.toggle()
        self.publish(words("We discussed the issue.", 8))
        canonical = (self.folder / persistence.REVISION_FILE).read_bytes()
        self.worker._refresh()
        after = monitor.read_record(self.folder)
        item = after["observations"][0]
        self.assertEqual(item["id"], observation["id"])
        self.assertEqual(item["teacher_action"], "addressed")
        self.assertFalse(item["valid"])
        self.assertEqual(item["recurrence"], 0)
        self.assertIn("retracted_at", item["examples"][0])
        self.assertEqual((self.folder / persistence.REVISION_FILE).read_bytes(), canonical)
        self.assertFalse(monitor.CaptureMonitor(self.capture, monitor.MockProvider()).view()["enabled"])
        monitor.saved_action(self.folder, item["id"], "active")
        self.assertEqual(monitor.read_record(self.folder)["observations"][0]["teacher_action"], "active")
