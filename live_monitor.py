"""Lesson-scoped automatic teaching monitor. No Streamlit or recorder I/O."""

import copy
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass

import httpx

import live_workspace
import monitor_analysis as analysis
import chrome_stt
from live_runtime import PaidDispatchCancelled
from transcript_persistence import REVISION_FILE, atomic_write_json, load_committed_transcript_snapshot

FILENAME = "live_monitor.json"
SETTINGS_PATH = os.path.join("outputs", "live_monitor_settings.json")
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
# Peak USD per million tokens, verified 2026-12-02. Using peak avoids
# guessing DeepSeek's holiday calendar. Estimates are informational.
PEAK_RATES = (0.006, 0.30, 1.20)
MAX_RETRIES = 1
RETRY_BACKOFF = 3
TEACHER_ACTIONS = ("active", "saved", "addressed", "dismissed")
_HISTORY_LOCK = threading.Lock()


@dataclass(frozen=True)
class Settings:
    interval: int = 20
    context_seconds: int = 90
    sensitivity: str = "Selective"
    categories: tuple = tuple(analysis.CATEGORIES)
    history_mode: str = "None"
    max_requests: int = 120
    max_tokens: int = 300_000
    prompt: str = analysis.DEFAULT_PROMPT

    @classmethod
    def from_dict(cls, values):
        def integer(name, minimum, maximum):
            value = values.get(name)
            return max(minimum, min(value, maximum)) if type(value) is int else getattr(cls, name)

        categories = values.get("categories", cls.categories)
        if not isinstance(categories, (list, tuple)):
            categories = cls.categories
        return cls(
            interval=integer("interval", 5, 120),
            context_seconds=integer("context_seconds", 0, 180),
            sensitivity=values["sensitivity"] if values.get("sensitivity") in analysis.SENSITIVITY else cls.sensitivity,
            categories=tuple(key for key in analysis.CATEGORIES if key in categories),
            history_mode=values["history_mode"] if values.get("history_mode") in analysis.HISTORY_MODES else cls.history_mode,
            max_requests=integer("max_requests", 1, 360),
            max_tokens=integer("max_tokens", 2000, 2_000_000),
            prompt=str(values.get("prompt") or cls.prompt).strip()[:6000] or cls.prompt,
        )


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as file:
            return Settings.from_dict(json.load(file))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Settings()


def save_settings(settings):
    # Historical disclosure is a per-lesson choice. Never store the excerpt.
    atomic_write_json(SETTINGS_PATH, vars(settings) | {"history_mode": "None"})


def _record(lesson_id):
    return {
        "schema_version": 1, "lesson_id": lesson_id,
        "observations": [], "processed": [], "last_batch": None,
        "usage": dict.fromkeys((
            "attempts", "responses", "failures", "retries", "input", "cached",
            "uncached", "output", "unknown", "unknown_token_allowance",
            "latency_ms", "estimated_usd", "connection_failures",
        ), 0),
    }


def _validate_record(record):
    if (
        not isinstance(record, dict) or record.get("schema_version") != 1
        or not isinstance(record.get("lesson_id"), str)
        or not isinstance(record.get("observations"), list)
        or not isinstance(record.get("processed"), list)
        or not isinstance(record.get("usage"), dict)
        or set(record["usage"]) != set(_record("")["usage"])
    ):
        raise ValueError("Invalid live monitor record")
    if any(
        not isinstance(item, dict) or item.get("category") not in analysis.CATEGORIES
        or item.get("lesson_id") != record["lesson_id"] or not isinstance(item.get("examples"), list)
        or not item.get("id") or item.get("teacher_action") not in TEACHER_ACTIONS
        for item in record["observations"]
    ):
        raise ValueError("Invalid saved observation")


def read_record(folder, lesson_id=None):
    if folder:
        try:
            with open(os.path.join(folder, FILENAME), encoding="utf-8") as file:
                saved = json.load(file)
            _validate_record(saved)
            if lesson_id is None or saved["lesson_id"] == lesson_id:
                return saved
        except (OSError, TypeError, ValueError):
            pass
    return _record(lesson_id or "")


def write_record(folder, record):
    atomic_write_json(os.path.join(folder, FILENAME), record, validator=_validate_record)


def _revalidate_saved(folder, record):
    if record["observations"]:
        snapshot = load_committed_transcript_snapshot(folder)
        if snapshot.get("lesson_id") == record["lesson_id"]:
            return analysis.revalidate(record["observations"], analysis.evidence_from_snapshot(snapshot))
    return False


def review_saved(folder):
    with _HISTORY_LOCK:
        record = read_record(folder)
        if _revalidate_saved(folder, record):
            try:
                write_record(folder, record)
            except (OSError, ValueError):
                return record, "Evidence was checked, but live feedback could not be saved."
        return record, ""


def saved_action(folder, item_id, action):
    with _HISTORY_LOCK:
        record = read_record(folder)
        _revalidate_saved(folder, record)
        if set_teacher_action(record, item_id, action):
            write_record(folder, record)


def set_teacher_action(record, item_id, action):
    if action not in TEACHER_ACTIONS:
        raise ValueError("Invalid teacher action")
    for item in record["observations"]:
        if item["id"] == item_id:
            item["teacher_action"] = action
            return True
    return False


class Transport(httpx.BaseTransport):
    """Admit POSTs only when the connection is ready to send request headers."""

    def __init__(self, authorize, inner=None):
        self.authorize = authorize
        self.inner = inner if inner is not None else httpx.HTTPTransport(retries=0, http2=False, trust_env=False)

    def handle_request(self, request):
        if isinstance(self.inner, httpx.MockTransport):
            self.authorize()
        else:
            # HTTPX forwards the HTTP Core trace callback. It runs after DNS,
            # connection and TLS setup. Keep those and response I/O outside
            # the lifecycle lock. This transport uses HTTP/1.1 exclusively.
            def trace(event, details):
                if event == "http11.send_request_headers.started":
                    self.authorize()
            request.extensions["trace"] = trace
        return self.inner.handle_request(request)

    def close(self):
        self.inner.close()


class DeepSeekProvider:
    label = "DeepSeek"

    def __init__(self, key, transport_factory=None, *, base_url=BASE_URL, model=MODEL):
        self.key = key
        self.transport_factory = transport_factory
        self.base_url = base_url
        self.model = model

    def complete(self, messages, authorize):
        from openai import OpenAI

        if not self.key:
            raise RuntimeError("DeepSeek API key is missing")
        inner = self.transport_factory() if self.transport_factory else None
        timeout = httpx.Timeout(15, connect=5, pool=3)
        with httpx.Client(transport=Transport(authorize, inner), timeout=timeout, trust_env=False) as http:
            client = OpenAI(api_key=self.key, base_url=self.base_url, max_retries=0, http_client=http)
            try:
                response = client.chat.completions.create(
                    model=self.model, messages=messages, response_format={"type": "json_object"},
                    max_tokens=analysis.MAX_OUTPUT_TOKENS, extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                # The SDK may wrap a transport rejection as APIConnectionError.
                if isinstance(exc.__cause__, PaidDispatchCancelled):
                    raise exc.__cause__ from None
                raise
            text = response.choices[0].message.content if response.choices else ""
            usage = response.usage.model_dump() if response.usage else {}
            return text, usage


class MockProvider:
    label = "Mock"

    def complete(self, messages, authorize):
        authorize()
        payload = json.loads(messages[-1]["content"])
        observations = []
        for row in payload["new_dialogue"]:
            if row["uncertain_words"] or row["speaker"] != "Student":
                continue
            if "student_language" in payload["categories"] and "discussed about" in row["text"].lower():
                observations.append({
                    "category": "student_language", "priority": "normal", "evidence": [row["id"]],
                    "observation": "An extra preposition follows discussed.",
                    "action": "Say we discussed the issue.", "issue_family": "discuss-extra-preposition",
                })
        return json.dumps({"observations": observations[:payload["suggested_max_observations"]]}), {
            "prompt_tokens": analysis.input_token_allowance(messages) // 3, "completion_tokens": 35 * len(observations) + 8,
        }


def provider_mode():
    mode = os.environ.get("ESL_MONITOR_PROVIDER", "").strip().lower() or "deepseek"
    return {"deepseek": "DeepSeek", "mock": "Mock"}.get(mode, "Invalid")


def deepseek_model():
    return os.environ.get("DEEPSEEK_LIVE_MODEL", MODEL).strip()


def provider_configuration_error(key):
    mode = provider_mode()
    if mode == "Mock":
        return ""
    if mode == "Invalid":
        return "Set ESL_MONITOR_PROVIDER to deepseek or mock and restart the app."
    if not key or not key.strip():
        return "Set DEEPSEEK_API_KEY in .env.project1.local and restart the app."
    try:
        url = httpx.URL(os.environ.get("DEEPSEEK_BASE_URL", BASE_URL))
        if url.scheme not in ("http", "https") or not url.host:
            raise httpx.InvalidURL("Expected an absolute HTTP or HTTPS URL")
    except (httpx.InvalidURL, ValueError):
        return "Check DEEPSEEK_BASE_URL and restart the app."
    if not deepseek_model():
        return "Set DEEPSEEK_LIVE_MODEL to a valid model and restart the app."
    return ""


def build_provider(key):
    error = provider_configuration_error(key)
    if error:
        raise ValueError(error)
    if provider_mode() == "Mock":
        return MockProvider()
    return DeepSeekProvider(
        key.strip(), base_url=os.environ.get("DEEPSEEK_BASE_URL", BASE_URL), model=deepseek_model(),
    )


def provider_failure(code, error_type):
    if code in (401, 403):
        return "DeepSeek access denied", "Check the DeepSeek API key and permissions for the configured endpoint and model."
    if code == 402:
        return "DeepSeek balance required", "Check the DeepSeek account balance."
    if code in (400, 404, 422):
        return "DeepSeek configuration rejected", f"Check DEEPSEEK_BASE_URL and DEEPSEEK_LIVE_MODEL. Provider HTTP {code}."
    if code == 429:
        return "Rate limited", "DeepSeek is rate limiting requests. Provider HTTP 429."
    return "Unavailable", f"Provider HTTP {code}." if code else f"Provider error ({error_type})."


class CaptureMonitor:
    """One worker and at most one pending/in-flight batch for an owned capture."""

    def __init__(self, capture, provider):
        self.lesson = capture.lesson_id
        self.capture = capture
        self.lock = capture.paid_dispatch_lock
        self.provider = provider
        self.folder = capture.lesson_dir
        self.capture_generation = capture.generation
        self.activation = 0
        self.config_revision = 0
        self.enabled = False
        self.settings = Settings()
        self.history = None
        self.start = {}
        self.record = read_record(self.folder, self.lesson)
        self.status = "Off"
        self.error = ""
        self.save_error = ""
        self.preview = None
        self.next_poll = 0
        self.wake = threading.Event()
        self.save_lock = threading.Lock()
        self.record_lock = threading.Lock()
        self.thread = None
        self.snapshot_stamp = None
        self.snapshot = {}
        self.evidence = []

    def _permitted(self, key, *, publication=False):
        return (
            self.enabled and not self.capture.paid_dispatch_closed
            and self.capture.generation == self.capture_generation
            and key == (self.activation, self.config_revision)
            and (publication or (self.capture.state == "recording"
                 and not getattr(getattr(self.capture, "chrome", None), "fenced", False)))
        )

    def toggle(self):
        # Read the capture's sample counters and change the generation as one
        # operation. The extra half-second excludes a browser chunk still in transit.
        with self.capture.lock, self.lock:
            if self.capture.paid_dispatch_closed:
                return
            self.activation += 1
            self.enabled = not self.enabled
            self.status = "Waiting for speech" if self.enabled else "Off"
            self.error = ""
            self.preview = None
            self.next_poll = 0
            if self.enabled:
                elapsed = self.capture.recording_elapsed_s()
                self.start = {
                    source: max(self.capture.get_audio_clock(source) + .5, elapsed + .25)
                    for source in ("student", "teacher")
                }
                if self.thread is None:
                    self.thread = threading.Thread(target=self._run, name="live-teaching-monitor", daemon=True)
                    self.thread.start()
            self.wake.set()

    def configure(self, settings, history=None):
        with self.lock:
            if (settings, history) != (self.settings, self.history):
                self.settings = settings
                self.history = history
                self.config_revision += 1
                self.preview = None
                self.next_poll = 0
                self.wake.set()

    def view(self):
        with self.record_lock:
            observations = copy.deepcopy(self.record["observations"])
            usage = dict(self.record["usage"])
            last_batch = dict(self.record.get("last_batch") or {})
            validation_error = last_batch.get("validation_error", "")
        with self.lock:
            enabled = self.enabled and not self.capture.paid_dispatch_closed
            paused = enabled and self.capture.state != "recording"
            return {
                "enabled": enabled, "paused": paused, "status": self.status if enabled else "Off",
                "error": self.error if enabled else validation_error, "save_error": self.save_error,
                "observations": observations, "usage": usage, "preview": self.preview, "last_batch": last_batch,
            }

    def action(self, item_id, action):
        with self.record_lock:
            changed = set_teacher_action(self.record, item_id, action)
        if changed:
            self._save()

    def _save(self):
        with self.save_lock:
            with self.record_lock:
                record = copy.deepcopy(self.record)
            try:
                write_record(self.folder, record)
                error = ""
            except (OSError, ValueError):
                error = "Could not save live feedback. The last committed record is still available."
            with self.lock:
                self.save_error = error

    def _refresh(self):
        chrome = getattr(self.capture, "chrome", None)
        if chrome is not None:
            snapshot = load_committed_transcript_snapshot(self.folder)
            final = analysis.evidence_from_snapshot(snapshot) if snapshot.get("lesson_id") == self.lesson else []
            with self.capture.lock:
                clock = self.capture.get_audio_clock()
                draft = list(chrome.draft_evidence(snapshot.get("revision", 0))) if self.capture.state == "recording" else []
                if self.capture.state == "recording":
                    # Keep matching provisional evidence until its accepted final reaches disk.
                    committed = {row["segment"] for row in final}
                    waiting = {row["sentence"]: row["fingerprint"] for segment in chrome.finals.values()
                               if segment["id"] not in committed for row in chrome_stt.evidence(segment, 0)}
                    draft.extend(row for row in self.evidence if row.get("provisional")
                                 and waiting.get(row["sentence"]) == row.get("fingerprint"))
            self.snapshot = snapshot | {"audio_clock_s": clock, "revision": snapshot.get("revision", 0)}
            self.evidence = sorted(final + draft, key=lambda row: (row["start"], row["speaker"]))
            with self.record_lock:
                changed = analysis.revalidate(self.record["observations"], self.evidence)
            if changed:
                self._save()
            return
        try:
            stat = os.stat(os.path.join(self.folder, REVISION_FILE))
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return
        if stamp == self.snapshot_stamp:
            return
        snapshot = load_committed_transcript_snapshot(self.folder)
        if snapshot.get("lesson_id") != self.lesson:
            return
        evidence = analysis.evidence_from_snapshot(snapshot)
        self.snapshot_stamp, self.snapshot, self.evidence = stamp, snapshot, evidence
        with self.record_lock:
            changed = analysis.revalidate(self.record["observations"], evidence)
        if changed:
            self._save()

    def _budget_available(self, allowance=0):
        usage = self.record["usage"]
        return usage["attempts"] + usage["connection_failures"] < self.settings.max_requests and (
            usage["input"] + usage["output"] + usage["unknown_token_allowance"] + allowance
            <= self.settings.max_tokens
        )

    def _poll(self):
        with self.lock:
            key = (self.activation, self.config_revision)
            if not self._permitted(key):
                return
            settings, history, start = self.settings, self.history, self.start
            if not settings.categories:
                self.status = "Waiting for enabled categories"
                return
            if not self._budget_available():
                self.status = "Budget reached"
                return
            if isinstance(self.provider, DeepSeekProvider) and not self.provider.key:
                self.status, self.error = "Unavailable", "Set the DeepSeek API key and restart the app."
                return
        clock = self.snapshot.get("audio_clock_s") or 0
        with self.record_lock:
            previous = copy.deepcopy(self.record["observations"][-30:])
            self.record["processed"] = [
                row for row in self.record["processed"] if row["end"] >= clock - analysis.BACKLOG_SECONDS - 10
            ]
            processed = list(self.record["processed"])
        rows, backlog = analysis.candidate_batch(
            self.evidence, processed, start, clock, settings.context_seconds, reactivated=key[0] > 1,
        )
        if not rows:
            with self.lock:
                if self._permitted(key) and not self.error:
                    self.status = "Up to date" if processed else "Waiting for speech"
            return

        context = live_workspace.read_lesson_context_meta(self.folder)
        context["history"] = history
        messages = analysis.make_messages(settings, context, rows, previous)
        allowance = analysis.input_token_allowance(messages) + analysis.MAX_OUTPUT_TOKENS
        with self.lock:
            if not self._permitted(key):
                return
            if not self._budget_available(allowance):
                self.status = "Budget reached"
                return
            self.preview = messages
            self.status = "Catching up" if backlog else "Analysing"
            self.error = ""
        self._execute(key, settings, rows, messages, allowance, backlog)

    def _execute(self, key, settings, rows, messages, allowance, backlog):
        batch_id = uuid.uuid4().hex
        checkpointed = False
        for retry in range(MAX_RETRIES + 1):
            admitted = False

            def authorize():
                nonlocal admitted, checkpointed
                with self.record_lock, self.lock:
                    if admitted or not self._permitted(key) or not self._budget_available(allowance):
                        raise PaidDispatchCancelled()
                    admitted = True
                    usage = self.record["usage"]
                    usage["attempts"] += 1
                    usage["retries"] += retry > 0
                    if not checkpointed:
                        checkpointed = True
                        self.record["processed"].extend(
                            {field: row[field] for field in ("speaker", "sentence", "segment", "start", "end", "revision",
                                                              "source_variant", "fingerprint") if field in row}
                            for ref, row in rows.items() if ref.startswith("n")
                        )
                    self.record["last_batch"] = {
                        "id": batch_id, "capture_generation": self.capture_generation,
                        "activation": key[0], "revision": self.snapshot["revision"], "status": "dispatched",
                    }

            with self.lock:
                if not self._permitted(key):
                    return
                if not self._budget_available(allowance):
                    self.status = "Budget reached"
                    return
            started = time.monotonic()
            try:
                content, usage = self.provider.complete(messages, authorize)
            except PaidDispatchCancelled:
                return
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                retryable = (
                    code in (408, 429) or isinstance(code, int) and code >= 500
                    or type(exc).__name__ in ("APITimeoutError", "APIConnectionError", "TimeoutError")
                )
                with self.record_lock, self.lock:
                    still_authorized = self._permitted(key, publication=True)
                    if admitted:
                        self._account(None, allowance, started, failed=True)
                        self.record["last_batch"]["status"] = "failed"
                    elif still_authorized:
                        counts = self.record["usage"]
                        counts["connection_failures"] += 1
                        counts["failures"] += 1
                        counts["retries"] += retry > 0
                        counts["latency_ms"] += round((time.monotonic() - started) * 1000)
                    if still_authorized:
                        self.status, self.error = provider_failure(code, type(exc).__name__)
                if admitted or still_authorized:
                    self._save()
                if not retryable or retry == MAX_RETRIES:
                    return
                # An Off, settings change or closure may wake the worker. The
                # lifecycle and budget are checked again before the next attempt.
                with self.lock:
                    self.wake.clear()
                    if not self._permitted(key):
                        return
                self.wake.wait(RETRY_BACKOFF)
                continue
            if not admitted:
                raise RuntimeError("Provider returned without transport admission")
            self._complete(key, settings, rows, batch_id, content, usage, allowance, started, backlog)
            return

    def _account(self, usage, allowance, started, *, failed):
        counts = self.record["usage"]
        counts["latency_ms"] += round((time.monotonic() - started) * 1000)
        counts["failures"] += failed
        if usage is None:
            counts["unknown"] += 1
            counts["unknown_token_allowance"] += allowance
            return
        counts["responses"] += 1
        if any(type(usage.get(key)) is not int or usage[key] < 0 for key in ("prompt_tokens", "completion_tokens")):
            counts["unknown"] += 1
            counts["unknown_token_allowance"] += allowance
            return
        input_tokens, output = usage["prompt_tokens"], usage["completion_tokens"]
        cache_detail = usage.get("prompt_tokens_details") or {}
        reported_cache = usage.get("prompt_cache_hit_tokens", cache_detail.get("cached_tokens"))
        cached = min(input_tokens, max(0, reported_cache)) if type(reported_cache) is int else 0
        uncached = input_tokens - cached
        for key, value in (("input", input_tokens), ("output", output), ("cached", cached), ("uncached", uncached)):
            counts[key] += value
        if self.provider.label == "DeepSeek" and self.provider.model == MODEL:
            counts["estimated_usd"] += (cached * PEAK_RATES[0] + uncached * PEAK_RATES[1] + output * PEAK_RATES[2]) / 1_000_000

    def _complete(self, key, settings, rows, batch_id, content, usage, allowance, started, backlog):
        try:
            findings, rejected = analysis.parse_response(content, rows, settings.categories)
            error = ""
            if rejected:
                summary = f"Skipped feedback items ({len(rejected)})" if findings else "Rejected response"
                error = " · ".join((summary, *dict.fromkeys(rejected)))
        except (ValueError, TypeError) as exc:
            findings, error = [], f"Rejected response · {exc}"
        failed = bool(error and not findings)
        self._refresh()
        # Reconcile against the latest committed revision before accepting any item.
        index = analysis.evidence_index(self.evidence)
        supported = []
        for finding in findings:
            current = [
                analysis.current_evidence(row, index) for row in finding["evidence"]
            ]
            if all(current):
                for row, submitted in zip(current, finding["evidence"]):
                    row["submitted_revision"] = submitted["revision"]
                supported.append(finding | {"evidence": current})
        with self.record_lock:
            self._account(usage, allowance, started, failed=failed)
            proposed = self.record | {"observations": copy.deepcopy(self.record["observations"])}
            analysis.merge_findings(proposed, supported, batch_id)
            with self.lock:
                authorized = self._permitted(key, publication=True)
                batch = self.record["last_batch"]
                batch["response_ms"] = round((time.monotonic() - started) * 1000)
                if getattr(self.capture, "chrome", None) is not None:
                    latest = max(row["end"] for row in rows.values())
                    batch["evidence_to_reply_ms"] = round(max(0, (self.snapshot["audio_clock_s"] or 0) - latest) * 1000)
                batch["status"] = "discarded" if not authorized else "invalid" if failed else "processed"
                if authorized:
                    if error:
                        batch["validation_error"] = error
                    self.record["observations"] = proposed["observations"]
                    self.error = error
                    self.status = "Reply rejected" if failed else "Catching up" if backlog else "Up to date"
        self._save()

    def _run(self):
        while True:
            self.wake.clear()
            try:
                with self.lock:
                    enabled = self.enabled and not self.capture.paid_dispatch_closed
                    revalidate = bool(self.record["observations"])
                    due = enabled and time.monotonic() >= self.next_poll
                    if due:
                        self.next_poll = time.monotonic() + self.settings.interval
                if enabled or revalidate:
                    self._refresh()
                if self.capture.monitor_finalized.is_set():
                    if revalidate:
                        self._refresh()
                    return
                if due:
                    self._poll()
            except Exception as exc:
                with self.lock:
                    self.status = "Unavailable"
                    self.error = f"Monitor error ({type(exc).__name__})."
            self.wake.wait(1)
