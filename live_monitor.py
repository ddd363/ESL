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
from live_runtime import PaidDispatchCancelled, PaidDispatchScope
from transcript_persistence import atomic_write_json, load_committed_transcript_snapshot

FILENAME = "live_monitor.json"
SETTINGS_PATH = os.path.join("outputs", "live_monitor_settings.json")
MODEL = "deepseek-flash"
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
            "latency_ms", "estimated_usd",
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


def read_record(folder, lesson_id=None):
    if folder:
        try:
            with open(os.path.join(folder, FILENAME), encoding="utf-8") as file:
                saved = json.load(file)
            _validate_record(saved)
            if lesson_id is None or saved["lesson_id"] == lesson_id:
                return saved
        except (OSError, ValueError):
            pass
    return _record(lesson_id or "")


def write_record(folder, record):
    atomic_write_json(os.path.join(folder, FILENAME), record, validator=_validate_record)


def saved_observations(folder, record):
    # Historical review uses the latest committed evidence, including revisions
    # published after the live worker stopped.
    if record["observations"]:
        snapshot = load_committed_transcript_snapshot(folder)
        if snapshot.get("lesson_id") == record["lesson_id"]:
            analysis.revalidate(record["observations"], analysis.evidence_from_snapshot(snapshot))
    return record["observations"]


def saved_action(folder, item_id, action):
    with _HISTORY_LOCK:
        record = read_record(folder)
        saved_observations(folder, record)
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
    """Final application-side admission before handing the request to HTTPX."""

    def __init__(self, authorize, inner=None):
        self.authorize = authorize
        self.inner = inner if inner is not None else httpx.HTTPTransport(retries=0, trust_env=False)

    def handle_request(self, request):
        self.authorize()
        return self.inner.handle_request(request)

    def close(self):
        self.inner.close()


class DeepSeekProvider:
    label = "DeepSeek"

    def __init__(self, key, transport_factory=None):
        self.key = key
        self.transport_factory = transport_factory

    def complete(self, messages, authorize):
        from openai import OpenAI

        if not self.key:
            raise RuntimeError("DeepSeek API key is missing")
        inner = self.transport_factory() if self.transport_factory else None
        timeout = httpx.Timeout(15, connect=5, pool=3)
        with httpx.Client(transport=Transport(authorize, inner), timeout=timeout, trust_env=False) as http:
            client = OpenAI(api_key=self.key, base_url="https://api.deepseek.com", max_retries=0, http_client=http)
            try:
                response = client.chat.completions.create(
                    model=MODEL, messages=messages, response_format={"type": "json_object"},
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
    return "DeepSeek" if os.environ.get("ESL_MONITOR_PROVIDER", "").lower() == "deepseek" else "Mock"


def build_provider(key):
    return DeepSeekProvider(key) if provider_mode() == "DeepSeek" else MockProvider()


class CaptureMonitor(PaidDispatchScope):
    """One worker and at most one pending/in-flight batch for an owned capture."""

    def __init__(self, capture, provider):
        super().__init__(capture.lesson_id, capture)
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
        self.thread = None
        self.snapshot_stamp = None
        self.snapshot = {}
        self.evidence = []

    def _permitted(self, key, *, publication=False):
        return (
            self.enabled and not self.capture.paid_dispatch_closed
            and self.capture.generation == self.capture_generation
            and key == (self.activation, self.config_revision)
            and (publication or self.capture.state == "recording")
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
                self.start = {source: self.capture.get_audio_clock(source) + .5 for source in ("student", "teacher")}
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
        with self.lock:
            enabled = self.enabled and not self.capture.paid_dispatch_closed
            paused = enabled and self.capture.state != "recording"
            return {
                "enabled": enabled, "paused": paused, "status": self.status if enabled else "Off",
                "error": self.error if enabled else "", "save_error": self.save_error,
                "observations": copy.deepcopy(self.record["observations"]),
                "usage": dict(self.record["usage"]), "preview": self.preview,
            }

    def action(self, item_id, action):
        with self.lock:
            changed = set_teacher_action(self.record, item_id, action)
        if changed:
            self._save()

    def _save(self):
        with self.save_lock:
            with self.lock:
                record = copy.deepcopy(self.record)
            try:
                write_record(self.folder, record)
                error = ""
            except (OSError, ValueError):
                error = "Could not save live feedback. The last committed record is still available."
            with self.lock:
                self.save_error = error

    def _refresh(self):
        try:
            stat = os.stat(os.path.join(self.folder, "transcript_revision.json"))
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return
        if stamp == self.snapshot_stamp:
            return
        snapshot = load_committed_transcript_snapshot(self.folder)
        if snapshot.get("lesson_id") != self.lesson:
            return
        evidence = analysis.evidence_from_snapshot(snapshot)
        with self.lock:
            observations = copy.deepcopy(self.record["observations"])
        changed = analysis.revalidate(observations, evidence)
        self.snapshot_stamp, self.snapshot, self.evidence = stamp, snapshot, evidence
        if changed:
            with self.lock:
                actions = {item["id"]: item["teacher_action"] for item in self.record["observations"]}
                for item in observations:
                    item["teacher_action"] = actions[item["id"]]
                self.record["observations"] = observations
            self._save()

    def _budget_available(self, allowance=0):
        usage = self.record["usage"]
        return usage["attempts"] < self.settings.max_requests and (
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
            previous = copy.deepcopy(self.record["observations"])
        clock = self.snapshot.get("audio_clock_s") or 0
        with self.lock:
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
        for retry in range(MAX_RETRIES + 1):
            admitted = False

            def authorize():
                nonlocal admitted
                with self.lock:
                    if admitted or not self._permitted(key) or not self._budget_available(allowance):
                        raise PaidDispatchCancelled()
                    admitted = True
                    usage = self.record["usage"]
                    usage["attempts"] += 1
                    usage["retries"] += retry > 0
                    if not retry:
                        self.record["processed"].extend(
                            {field: row[field] for field in ("speaker", "sentence", "segment", "start", "end", "revision")}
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
                retryable = admitted and (
                    code in (408, 429) or isinstance(code, int) and code >= 500
                    or type(exc).__name__ in ("APITimeoutError", "APIConnectionError", "TimeoutError")
                )
                with self.lock:
                    if admitted:
                        self._account(None, allowance, started, failed=True)
                        self.record["last_batch"]["status"] = "failed"
                    if self._permitted(key, publication=True):
                        self.status = "Rate limited" if code == 429 else "Unavailable"
                        self.error = f"Provider HTTP {code}." if code else f"Provider error ({type(exc).__name__})."
                if admitted:
                    self._save()
                if not retryable or retry == MAX_RETRIES:
                    return
                # An Off, settings change or closure may wake the worker. The
                # lifecycle and budget are checked again before the next attempt.
                self.wake.wait(RETRY_BACKOFF)
                continue
            if admitted:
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
        if self.provider.label == "DeepSeek":
            counts["estimated_usd"] += (cached * PEAK_RATES[0] + uncached * PEAK_RATES[1] + output * PEAK_RATES[2]) / 1_000_000

    def _complete(self, key, settings, rows, batch_id, content, usage, allowance, started, backlog):
        try:
            findings = analysis.parse_response(content, rows, settings.categories)
            error = ""
        except (ValueError, TypeError) as exc:
            findings, error = [], f"Rejected response · {exc}"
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
        with self.lock:
            self._account(usage, allowance, started, failed=bool(error))
            authorized = self._permitted(key, publication=True)
            self.record["last_batch"]["status"] = (
                "discarded" if not authorized else "invalid" if error else "processed"
            )
            if authorized:
                analysis.merge_findings(self.record, supported, batch_id)
                self.error = error
                self.status = "Unavailable" if error else "Catching up" if backlog else "Up to date"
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
                    return
                if due:
                    self._poll()
            except Exception as exc:
                with self.lock:
                    self.status = "Unavailable"
                    self.error = f"Monitor error ({type(exc).__name__})."
            self.wake.wait(1)
