"""Process-lifetime singletons, background audio ingestion daemon, and provider manager.

Runs independently of Streamlit reruns.
- AudioIngestionServer: Binds to 127.0.0.1:8765, accepts binary PCM chunks with sequence tracking.
- TrackRecorder: Authoritative on-disk sink (student.ogg, teacher.ogg) written BEFORE chunk ACK.
- ProviderManager: Isolated provider streaming (Deepgram, Gladia, AssemblyAI) with 1s watchdog,
  rolling pre-buffer replay, and transcript deduplication.
- Durable session manifest: Atomically maintains session_manifest.json for crash recovery.
"""

from __future__ import annotations

import os
import sys

def _load_env_files():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for name in (".env.project1.local", ".env.local", ".env"):
        p = os.path.join(base_dir, name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v
        except Exception:
            pass

_load_env_files()

import collections
import concurrent.futures
import http.server
import hmac
import json
import re
import secrets
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Dict, List, Optional, Set, Tuple

import lesson_audio
import chrome_stt
import lesson_library
import lesson_turns
import teaching_transcript
import transcript_persistence
from deepgram_stream import DeepgramStreamingClient
from gladia_stream import GladiaStreamingClient
from assemblyai_stream import AssemblyAIStreamingClient
from live_consensus import build_consensus_words, normalize_token

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INGESTION_HOST = os.environ.get("ESL_INGESTION_HOST", "127.0.0.1")
INGESTION_PORT = int(os.environ.get("ESL_INGESTION_PORT", "8765"))
PREBUFFER_DURATION_S = 3.0
MAX_TRACKED_MISSING_SEQS = 5000
CAPTURE_TRACKS = ("student", "teacher")
MAX_CAPTURE_SEQUENCES = 172800
MAX_CONTROL_SEQUENCE = (1 << 53) - 1  # Largest integer the browser can represent exactly.
WATCHDOG_INTERVAL_S = 1.0
APP_EVENT_LOG = os.environ.get("ESL_EVENT_LOG", "audio/events.log")
_PROCESS_CAPTURE_TOKEN = secrets.token_urlsafe(24)


def get_capture_token() -> str:
    return os.environ.get("ESL_CAPTURE_TOKEN") or _PROCESS_CAPTURE_TOKEN

# Background thread pool for LLM live feedback calls
EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=3, thread_name_prefix="live-feedback"
)
POST_LESSON_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="post-lesson"
)

_CLIENTS = {}
_CLIENTS_LOCK = threading.Lock()
_PAID_DISPATCH_SCOPE = ContextVar("paid_dispatch_scope", default=None)


class PaidDispatchCancelled(Exception):
    """Authorization was withdrawn before the HTTP request left the client."""


class PaidDispatchScope:
    def __init__(self, lesson, capture=None):
        self.lesson = lesson
        self.capture = capture
        self.lock = capture.paid_dispatch_lock if capture else threading.Lock()
        self.revoked = False
        self.suspended = False

    def revoke(self):
        with self.lock:
            self.revoked = True

    def suspend(self, suspended):
        with self.lock:
            self.suspended = suspended

    def allows_dispatch(self):
        with self.lock:
            return not (self.revoked or self.suspended or (self.capture and self.capture.paid_dispatch_closed))

    def dispatch(self, create, **kwargs):
        if not self.allows_dispatch():
            raise PaidDispatchCancelled()
        token = _PAID_DISPATCH_SCOPE.set(self)
        try:
            return create(**kwargs)
        finally:
            _PAID_DISPATCH_SCOPE.reset(token)


def _admit_paid_request(request):
    # HTTPX calls this after the SDK builds the actual request and before handing
    # it to the transport, including on redirects. This is the dispatch point.
    # Admission and capture closure share a lock. Network I/O runs outside it.
    scope = _PAID_DISPATCH_SCOPE.get()
    if scope is not None and not scope.allows_dispatch():
        raise PaidDispatchCancelled()


def openai_client(api_key, base_url, timeout):
    """One client per key, reused for the life of the process."""
    key = (api_key, base_url, timeout)
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            from openai import DefaultHttpxClient, OpenAI
            client = OpenAI(
                api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0,
                http_client=DefaultHttpxClient(event_hooks={"request": [_admit_paid_request]}),
            )
            _CLIENTS[key] = client
        return client


def log_event(event: str, **fields):
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    try:
        log_dir = os.path.dirname(APP_EVENT_LOG)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(APP_EVENT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


_GENERATION_LOCK = threading.Lock()
_NEXT_GENERATION = 0


def _allocate_generation() -> int:
    global _NEXT_GENERATION
    with _GENERATION_LOCK:
        _NEXT_GENERATION += 1
        return _NEXT_GENERATION


# ---------------------------------------------------------------------------
# Active Lesson Session (Authoritative on-disk sink + Sequence tracking)
# ---------------------------------------------------------------------------
class TrackState:
    def __init__(self, source: str, sample_rate: int, recorder: lesson_audio.TrackRecorder):
        self.source = source
        self.sample_rate = sample_rate
        self.recorder = recorder
        self.samples_received = 0
        self.chunks_received = 0
        self.max_seq = -1
        self.last_seq = -1
        self.missing_seqs: Set[int] = set()
        self.untracked_gap_count = 0
        self.out_of_order_chunks = 0
        self.dropped_chunks = 0
        self.duplicate_chunks = 0
        self.rolling_prebuffer: collections.deque[Tuple[int, bytes, int]] = collections.deque(maxlen=30)
        self.last_chunk_at = perf_counter()

    def missing_for_expected(self, expected_count: Optional[int] = None) -> List[int]:
        missing = sorted(self.missing_seqs)
        if expected_count is not None and expected_count > self.max_seq + 1:
            missing.extend(range(self.max_seq + 1, min(expected_count, self.max_seq + 1 + MAX_TRACKED_MISSING_SEQS)))
        return missing


class ActiveLessonSession:
    def __init__(
        self,
        lesson_dir: str,
        student: str = "",
        capture_mode: str = "audio_worklet",
        lesson_id: Optional[str] = None,
        generation: Optional[int] = None,
        owner_id: str = "",
        expected_tracks: Optional[Tuple[str, ...]] = None,
        transcription_engine: str = chrome_stt.CLOUD,
        native_punctuation: bool = False,
    ):
        self.lesson_dir = lesson_dir
        self.student = student
        self.capture_mode = capture_mode
        self.transcription_engine = transcription_engine
        self.native_punctuation = native_punctuation
        self.chrome = chrome_stt.Transcript() if transcription_engine == chrome_stt.LOCAL else None
        self.lesson_id = lesson_id or uuid.uuid4().hex
        self.generation = int(generation) if generation is not None else _allocate_generation()
        self.owner_id = owner_id or ""
        self.require_ownership = bool(self.owner_id)
        self.expected_tracks: Tuple[str, ...] = tuple(expected_tracks) if expected_tracks else ("student", "teacher")
        self.state = "recording"  # recording, pausing, paused, finalizing, ended
        self.finalization_status = "active"  # active, finalizing, complete, incomplete
        self.finalization_error = ""
        self.paused_expected = {}
        self.control_seq = 0
        self.control_action = None
        self.control_ack = None
        self.paid_dispatch_lock = threading.Lock()
        self.paid_dispatch_closed = False
        self.monitor = None
        self.monitor_init_lock = threading.Lock()
        self.monitor_finalized = threading.Event()
        self.last_finalization_result: Optional[Dict[str, Any]] = None
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started_perf = perf_counter()
        self.last_client_seen = self.started_perf
        self.transcript_save_error = ""
        self.last_resumed_perf: Optional[float] = self.started_perf
        self.active_elapsed_s = 0.0
        self.tracks: Dict[str, TrackState] = {}
        self.lock = threading.RLock()
        self.manifest_path = os.path.join(lesson_dir, "session_manifest.json")
        os.makedirs(self.lesson_dir, exist_ok=True)
        self.write_manifest()

    def recording_elapsed_s(self) -> float:
        with self.lock:
            elapsed = self.active_elapsed_s
            if self.state == "recording" and self.last_resumed_perf is not None:
                elapsed += max(0.0, perf_counter() - self.last_resumed_perf)
            return elapsed

    def add_track(self, source: str, sample_rate: int):
        with self.lock:
            if source in self.tracks:
                return self.tracks[source]
            os.makedirs(self.lesson_dir, exist_ok=True)
            recorder = lesson_audio.TrackRecorder(
                self.lesson_dir, source, sample_rate, on_event=log_event
            )
            track = TrackState(source, sample_rate, recorder)
            self.tracks[source] = track
            self.write_manifest()
            return track

    def get_audio_clock(self, source: Optional[str] = None) -> float:
        with self.lock:
            if source and source in self.tracks:
                t = self.tracks[source]
                return t.samples_received / float(t.sample_rate) if t.sample_rate else 0.0
            candidates = [0.0]
            for t in self.tracks.values():
                if t.sample_rate:
                    candidates.append(t.samples_received / float(t.sample_rate))
            return max(candidates)

    def write_manifest(self):
        try:
            payload = {
                "version": 2,
                "lesson_id": self.lesson_id,
                "generation": self.generation,
                "lesson_dir": self.lesson_dir,
                "student": self.student,
                "status": self.state,
                "finalization_status": self.finalization_status,
                "finalization_error": self.finalization_error,
                "started_at": self.started_at,
                "capture_mode": self.capture_mode,
                "transcription_engine": self.transcription_engine,
                "expected_tracks": list(self.expected_tracks),
                "finalization": self.last_finalization_result,
                "audio_clock_s": round(self.get_audio_clock(), 2),
                "active_elapsed_s": round(self.recording_elapsed_s(), 2),
                "tracks": {
                    src: {
                        "sample_rate": t.sample_rate,
                        "samples_received": t.samples_received,
                        "samples_written": t.recorder.bytes_written // 2,
                        "bytes_queued": t.recorder.bytes_queued,
                        "bytes_written": t.recorder.bytes_written,
                        "bytes_dropped": getattr(t.recorder, "bytes_dropped", 0),
                        "last_seq": t.last_seq,
                        "max_seq": t.max_seq,
                        "missing_seqs": sorted(t.missing_seqs)[:100],
                        "dropped_chunks": t.dropped_chunks + getattr(t.recorder, "dropped_chunks", 0),
                        "writer_dropped_chunks": getattr(t.recorder, "dropped_chunks", 0),
                        "duplicate_chunks": t.duplicate_chunks,
                        "recorder_error": t.recorder.error,
                    }
                    for src, t in self.tracks.items()
                },
            }
            transcript_persistence.atomic_write_json(
                self.manifest_path, payload, indent=2, prefix=".session_manifest_"
            )
        except Exception as e:
            log_event("manifest_write_error", error=str(e))

    def write_chunk(
        self, source: str, seq: int, chunk_bytes: bytes, sample_rate: int
    ) -> Tuple[str, bool]:
        """Write chunk to authoritative TrackRecorder path.

        Returns (status, ok):
        - ("duplicate", True): Chunk seq already received; ignored without error.
        - ("accepted", True): Chunk written to recorder.
        - ("paused_or_ended", False): Session not accepting new audio.
        - ("invalid_seq", False): Negative sequence number.
        - ("recorder_error", False): Recorder failed or closed.
        """
        if seq < 0:
            return "invalid_seq", False

        with self.lock:
            track = self.tracks.get(source)
            if track is not None and seq <= track.max_seq and seq not in track.missing_seqs:
                track.duplicate_chunks += 1
                return "duplicate", True

            paused_tail = self.state == "paused" and seq < self.paused_expected.get(source, 0)
            if not paused_tail and self.state not in ("recording", "pausing"):
                return "paused_or_ended", False

            if track is None:
                track = self.add_track(source, sample_rate)

            # Memory admission precedes bookkeeping so a failed write can be retried.
            if track.sample_rate != sample_rate:
                return "sample_rate_changed", False
            if track.recorder.closed or track.recorder.error:
                return "recorder_error", False
            if track.recorder.write(chunk_bytes) is False:
                return "writer_busy", False

            if seq in track.missing_seqs:
                track.missing_seqs.discard(seq)
                track.out_of_order_chunks += 1
                if track.dropped_chunks > 0:
                    track.dropped_chunks -= 1
            elif seq > track.max_seq + 1:
                start_gap = track.max_seq + 1
                gap = seq - start_gap
                track.dropped_chunks += gap
                kept = min(gap, MAX_TRACKED_MISSING_SEQS - len(track.missing_seqs))
                track.missing_seqs.update(range(start_gap, start_gap + kept))
                track.untracked_gap_count += gap - kept
                log_event("chunk_gap_detected", source=source, expected=start_gap, received=seq, gap=gap)

            if seq > track.max_seq:
                track.max_seq = seq
                track.last_seq = seq

            track.last_chunk_at = perf_counter()

            # Rolling prebuffer for provider watchdog replay
            track.rolling_prebuffer.append((seq, chunk_bytes, sample_rate))

            samples_in_chunk = len(chunk_bytes) // 2
            track.samples_received += samples_in_chunk
            track.chunks_received += 1

        return "accepted", True

    def pause(
        self,
        expected_seqs: Optional[Dict[str, int]] = None,
        timeout: float = 2.0,
    ) -> Dict[str, Any]:
        with self.lock:
            if self.state == "paused":
                return self._build_pause_summary(expected_seqs)
            if self.state == "ended":
                return {
                    "ok": False,
                    "state": "ended",
                    "error": "Session already ended",
                    "lesson_id": self.lesson_id,
                    "generation": self.generation,
                }
            if self.last_resumed_perf is not None:
                self.active_elapsed_s += max(0.0, perf_counter() - self.last_resumed_perf)
                self.last_resumed_perf = None
            with self.paid_dispatch_lock:
                self.state = "pausing"
            tracks_snapshot = list(self.tracks.items())

        for _, track in tracks_snapshot:
            try:
                track.recorder.drain(timeout=timeout)
            except Exception as e:
                log_event("track_recorder_drain_error", source=track.source, error=str(e))

        with self.lock:
            self.state = "paused"
            self.paused_expected = dict(expected_seqs or {})
            summary = self._build_pause_summary(expected_seqs)
            self.write_manifest()
            return summary

    def _build_pause_summary(self, expected_seqs: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        exp_map = expected_seqs or {}
        missing_by_track: Dict[str, List[int]] = {}
        tracks_payload: Dict[str, Dict[str, Any]] = {}
        complete = True
        for src, t in self.tracks.items():
            exp_count = exp_map.get(src)
            missing = t.missing_for_expected(exp_count)
            if (
                missing or t.untracked_gap_count > 0 or t.recorder.error
                or t.recorder.dropped_chunks > 0 or t.recorder.bytes_queued != t.recorder.bytes_written
            ):
                complete = False
            missing_by_track[src] = missing
            tracks_payload[src] = {
                "samples_received": t.samples_received,
                "bytes_queued": t.recorder.bytes_queued,
                "bytes_written": t.recorder.bytes_written,
                "max_seq": t.max_seq,
                "missing_seqs": missing[:100],
                "error": t.recorder.error,
            }
        return {
            "ok": True,
            "state": self.state,
            "lesson_id": self.lesson_id,
            "generation": self.generation,
            "lesson_dir": self.lesson_dir,
            "complete": complete,
            "missing_seqs": missing_by_track,
            "tracks": tracks_payload,
        }

    def resume(self) -> Dict[str, Any]:
        with self.lock:
            if self.state == "ended":
                return {
                    "ok": False,
                    "state": "ended",
                    "error": "Session already ended",
                    "lesson_id": self.lesson_id,
                    "generation": self.generation,
                }
            if self.state != "recording":
                with self.paid_dispatch_lock:
                    self.state = "recording"
                self.paused_expected = {}
                self.last_resumed_perf = perf_counter()
                self.write_manifest()
            return {
                "ok": True,
                "state": self.state,
                "lesson_id": self.lesson_id,
                "generation": self.generation,
                "lesson_dir": self.lesson_dir,
            }

    def close(
        self,
        expected_seqs: Optional[Dict[str, int]] = None,
        client_dropped_seqs: Optional[Dict[str, List[int]]] = None,
        timeout: Optional[float] = None,
        client_error: str = "",
    ) -> Dict[str, Any]:
        with self.lock:
            if self.state == "ended" and self.last_finalization_result is not None:
                return dict(self.last_finalization_result)
            with self.paid_dispatch_lock:
                self.paid_dispatch_closed = True
                self.state = "finalizing"
            if self.last_resumed_perf is not None:
                self.active_elapsed_s += max(0.0, perf_counter() - self.last_resumed_perf)
                self.last_resumed_perf = None
            self.finalization_status = "finalizing"
            tracks_snapshot = list(self.tracks.items())

        close_summaries: Dict[str, Dict[str, Any]] = {}
        for src, track in tracks_snapshot:
            try:
                close_summaries[src] = track.recorder.close(timeout=timeout)
            except Exception as e:
                log_event("track_recorder_close_error", source=track.source, error=str(e))
                close_summaries[src] = {"ok": False, "error": str(e)}

        with self.lock:
            exp_map = expected_seqs or {}
            client_drop_map = client_dropped_seqs or {}
            missing_by_track: Dict[str, List[int]] = {}
            tracks_payload: Dict[str, Dict[str, Any]] = {}
            issues = [client_error] if client_error else []
            complete = not client_error

            all_sources = dict.fromkeys((*self.tracks, *exp_map, *(self.expected_tracks if self.require_ownership else ())))
            for src in all_sources:
                t = self.tracks.get(src)
                exp_count = exp_map.get(src)
                if t is None:
                    missing = list(range(min(int(exp_count or 0), MAX_TRACKED_MISSING_SEQS)))
                    missing_by_track[src] = missing
                    if missing or exp_count or self.require_ownership:
                        complete = False
                        issues.append(f"{src}: track missing on server")
                    continue

                missing = set(t.missing_for_expected(exp_count))
                for ds in (client_drop_map.get(src) or []):
                    if ds > t.max_seq or ds in t.missing_seqs:
                        missing.add(ds)
                missing_sorted = sorted(missing)
                missing_by_track[src] = missing_sorted

                csum = close_summaries.get(src) or {}
                writer_ok = bool(csum.get("ok", True))
                if (
                    missing_sorted
                    or t.untracked_gap_count > 0
                    or not writer_ok
                    or t.recorder.error
                    or t.recorder.dropped_chunks > 0
                    or (self.require_ownership and t.samples_received == 0)
                ):
                    complete = False
                    if self.require_ownership and t.samples_received == 0:
                        issues.append(f"{src}: no samples received")
                    if missing_sorted:
                        issues.append(f"{src}: missing {len(missing_sorted)} chunk(s)")
                    if not writer_ok or t.recorder.error:
                        issues.append(f"{src}: {t.recorder.error or csum.get('incomplete_reason') or 'writer incomplete'}")

                tracks_payload[src] = {
                    "sample_rate": t.sample_rate,
                    "samples_received": t.samples_received,
                    "samples_written": t.recorder.bytes_written // 2,
                    "bytes_queued": t.recorder.bytes_queued,
                    "bytes_written": t.recorder.bytes_written,
                    "bytes_dropped": getattr(t.recorder, "bytes_dropped", 0),
                    "max_seq": t.max_seq,
                    "expected_seqs": exp_count,
                    "missing_seqs": missing_sorted[:200],
                    "missing_count": max(
                        len(missing_sorted) + t.untracked_gap_count,
                        t.dropped_chunks + max(0, int(exp_count or 0) - t.max_seq - 1),
                    ),
                    "dropped_chunks": t.dropped_chunks + getattr(t.recorder, "dropped_chunks", 0),
                    "duplicate_chunks": t.duplicate_chunks,
                    "recorder_error": t.recorder.error,
                    "incomplete_reason": getattr(t.recorder, "incomplete_reason", None),
                    "path": t.recorder.path,
                    "complete": bool(not missing_sorted and t.untracked_gap_count == 0 and writer_ok),
                }

            self.state = "ended"
            self.finalization_status = "complete" if complete else "incomplete"
            self.finalization_error = "; ".join(issues)
            result = {
                "ok": True,
                "state": "ended",
                "complete": complete,
                "finalization_status": self.finalization_status,
                "finalization_error": self.finalization_error,
                "lesson_id": self.lesson_id,
                "generation": self.generation,
                "lesson_dir": self.lesson_dir,
                "missing_seqs": missing_by_track,
                "tracks": tracks_payload,
            }
            self.last_finalization_result = result
            self.write_manifest()
            return dict(result)


# ---------------------------------------------------------------------------
# Provider Manager (Watchdogs, Rolling Replay, Deduplication)
# ---------------------------------------------------------------------------
class ProviderManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.generation = 0
        self.deepgram_streamers: Dict[str, DeepgramStreamingClient] = {}
        self.gladia_streamers: Dict[str, GladiaStreamingClient] = {}
        self.assemblyai_streamers: Dict[str, AssemblyAIStreamingClient] = {}

        self.deepgram_offsets: Dict[str, float] = {}
        self.gladia_offsets: Dict[str, float] = {}
        self.assemblyai_offsets: Dict[str, float] = {}

        self.retired_words_deepgram: List[Dict[str, Any]] = []
        self.retired_words_gladia: List[Dict[str, Any]] = []
        self.retired_words_assemblyai: List[Dict[str, Any]] = []

        self.seen_word_keys: Set[Tuple[str, str, float]] = set()
        self.stop_event = threading.Event()
        self.watchdog_thread: Optional[threading.Thread] = None
        self.reconnect_counts = {"deepgram": 0, "gladia": 0, "assemblyai": 0}
        self._start_watchdog()

    def _start_watchdog(self):
        if self.watchdog_thread and self.watchdog_thread.is_alive():
            return

        def _watchdog_loop():
            while not self.stop_event.is_set():
                time.sleep(WATCHDOG_INTERVAL_S)
                if self.stop_event.is_set():
                    break
                abandon_disconnected_capture()
                self._check_and_recover_providers()

        self.watchdog_thread = threading.Thread(
            target=_watchdog_loop, daemon=True, name="provider-watchdog"
        )
        self.watchdog_thread.start()

    def _check_and_recover_providers(self):
        session = get_active_session()
        if not session or session.state != "recording" or session.chrome is not None:
            return

        with self.lock:
            if session is not get_active_session() or session.state != "recording":
                return
            # 1. Deepgram watchdog
            dg_key = os.environ.get("DEEPGRAM_API_KEY")
            if dg_key:
                for source, track in session.tracks.items():
                    streamer = self.deepgram_streamers.get(source)
                    if streamer is None or (not streamer.is_active and not streamer.is_connecting):
                        self._recover_streamer("deepgram", source, track, dg_key)

            # 2. Gladia watchdog
            gl_key = os.environ.get("GLADIA_API_KEY")
            if gl_key:
                for source, track in session.tracks.items():
                    streamer = self.gladia_streamers.get(source)
                    if streamer is None or (not streamer.is_active and not streamer.is_connecting):
                        self._recover_streamer("gladia", source, track, gl_key)

            # 3. AssemblyAI watchdog
            aai_key = os.environ.get("ASSEMBLYAI_API_KEY")
            if aai_key:
                for source, track in session.tracks.items():
                    streamer = self.assemblyai_streamers.get(source)
                    if streamer is None or (not streamer.is_active and not streamer.is_connecting):
                        self._recover_streamer("assemblyai", source, track, aai_key)

    def _recover_streamer(self, provider: str, source: str, track: TrackState, api_key: str):
        session = get_active_session()
        if session and session.chrome is not None:
            return
        log_event(f"{provider}_stream_watchdog_restart", source=source)
        self.reconnect_counts[provider] = self.reconnect_counts.get(provider, 0) + 1

        # Retire dead streamer and record timeline offset
        if provider == "deepgram":
            old = self.deepgram_streamers.pop(source, None)
            if old:
                self._retire_deepgram_streamer(source, old)
            new_streamer = DeepgramStreamingClient(api_key, track.sample_rate, on_event=log_event)
            new_streamer.start()
            self.deepgram_streamers[source] = new_streamer
        elif provider == "gladia":
            old = self.gladia_streamers.pop(source, None)
            if old:
                self._retire_gladia_streamer(source, old)
            new_streamer = GladiaStreamingClient(api_key=api_key, sample_rate=track.sample_rate, on_event=log_event)
            new_streamer.start()
            self.gladia_streamers[source] = new_streamer
        elif provider == "assemblyai":
            old = self.assemblyai_streamers.pop(source, None)
            if old:
                self._retire_assemblyai_streamer(source, old)
            new_streamer = AssemblyAIStreamingClient(api_key=api_key, sample_rate=track.sample_rate, on_event=log_event)
            new_streamer.start()
            self.assemblyai_streamers[source] = new_streamer
        else:
            return

        # Replay rolling prebuffer to recover speech during the reconnect gap
        with track.recorder._lock:
            chunks_to_replay = list(track.rolling_prebuffer)
        for seq, chunk_bytes, s_rate in chunks_to_replay:
            new_streamer.send_pcm16(chunk_bytes)

    def _retire_deepgram_streamer(self, source: str, streamer: DeepgramStreamingClient):
        with self.lock:
            generation = self.generation
            snap = streamer.snapshot()
            offset = self.deepgram_offsets.get(source, 0.0)
            initial_count = len(snap.get("final_words", []))
            for w in snap.get("final_words", []):
                st_time = (w.get("start") or 0.0) + offset
                end_time = (w.get("end") or 0.0) + offset
                token = w.get("word") or ""
                self.retired_words_deepgram.append({
                    "source": source,
                    "word": token,
                    "start": st_time,
                    "end": end_time,
                    "confidence": w.get("confidence"),
                })

        def _do_retire():
            try:
                streamer.close()
            except Exception:
                pass
            final_snap = streamer.snapshot()
            with self.lock:
                if generation != self.generation:
                    return
                offset = self.deepgram_offsets.get(source, 0.0)
                new_words = final_snap.get("final_words", [])[initial_count:]
                for w in new_words:
                    st_time = (w.get("start") or 0.0) + offset
                    end_time = (w.get("end") or 0.0) + offset
                    token = w.get("word") or ""
                    self.retired_words_deepgram.append({
                        "source": source,
                        "word": token,
                        "start": st_time,
                        "end": end_time,
                        "confidence": w.get("confidence"),
                    })
                self.deepgram_offsets[source] = offset + streamer.audio_seconds_sent()
                
        t = threading.Thread(target=_do_retire, daemon=True, name=f"deepgram-close-{source}")
        t.start()
        return t

    def _retire_gladia_streamer(self, source: str, streamer: GladiaStreamingClient):
        with self.lock:
            generation = self.generation
            snap = streamer.snapshot()
            offset = self.gladia_offsets.get(source, 0.0)
            initial_count = len(snap.get("final_words", []))
            for w in snap.get("final_words", []):
                st_time = (w.get("start") or 0.0) + offset
                end_time = (w.get("end") or 0.0) + offset
                token = w.get("word") or ""
                self.retired_words_gladia.append({
                    "source": source,
                    "word": token,
                    "start": st_time,
                    "end": end_time,
                    "confidence": w.get("confidence"),
                })

        def _do_retire():
            try:
                streamer.close()
            except Exception:
                pass
            final_snap = streamer.snapshot()
            with self.lock:
                if generation != self.generation:
                    return
                offset = self.gladia_offsets.get(source, 0.0)
                new_words = final_snap.get("final_words", [])[initial_count:]
                for w in new_words:
                    st_time = (w.get("start") or 0.0) + offset
                    end_time = (w.get("end") or 0.0) + offset
                    token = w.get("word") or ""
                    self.retired_words_gladia.append({
                        "source": source,
                        "word": token,
                        "start": st_time,
                        "end": end_time,
                        "confidence": w.get("confidence"),
                    })
                self.gladia_offsets[source] = offset + streamer.audio_seconds_sent()
        t = threading.Thread(target=_do_retire, daemon=True, name=f"gladia-close-{source}")
        t.start()
        return t

    def _retire_assemblyai_streamer(self, source: str, streamer: AssemblyAIStreamingClient):
        with self.lock:
            generation = self.generation
            snap = streamer.snapshot()
            offset = self.assemblyai_offsets.get(source, 0.0)
            initial_count = len(snap.get("final_words", []))
            for w in snap.get("final_words", []):
                st_time = (w.get("start") or 0.0) + offset
                end_time = (w.get("end") or 0.0) + offset
                token = w.get("word") or ""
                self.retired_words_assemblyai.append({
                    "source": source,
                    "word": token,
                    "start": st_time,
                    "end": end_time,
                    "confidence": w.get("confidence"),
                })

        def _do_retire():
            try:
                streamer.close()
            except Exception:
                pass
            final_snap = streamer.snapshot()
            with self.lock:
                if generation != self.generation:
                    return
                offset = self.assemblyai_offsets.get(source, 0.0)
                new_words = final_snap.get("final_words", [])[initial_count:]
                for w in new_words:
                    st_time = (w.get("start") or 0.0) + offset
                    end_time = (w.get("end") or 0.0) + offset
                    token = w.get("word") or ""
                    self.retired_words_assemblyai.append({
                        "source": source,
                        "word": token,
                        "start": st_time,
                        "end": end_time,
                        "confidence": w.get("confidence"),
                    })
                self.assemblyai_offsets[source] = offset + streamer.audio_seconds_sent()
        t = threading.Thread(target=_do_retire, daemon=True, name=f"assemblyai-close-{source}")
        t.start()
        return t

    def start_streams(self, sources: Dict[str, int]):
        with self.lock:
            session = get_active_session()
            if session and session.chrome is not None:
                return
            for source, sample_rate in sources.items():
                dg_key = os.environ.get("DEEPGRAM_API_KEY")
                if dg_key and source not in self.deepgram_streamers:
                    st = DeepgramStreamingClient(dg_key, sample_rate, on_event=log_event)
                    st.start()
                    self.deepgram_streamers[source] = st
                    self.deepgram_offsets.setdefault(source, 0.0)

                gl_key = os.environ.get("GLADIA_API_KEY")
                if gl_key and source not in self.gladia_streamers:
                    st = GladiaStreamingClient(api_key=gl_key, sample_rate=sample_rate, on_event=log_event)
                    st.start()
                    self.gladia_streamers[source] = st
                    self.gladia_offsets.setdefault(source, 0.0)

                aai_key = os.environ.get("ASSEMBLYAI_API_KEY")
                if aai_key and source not in self.assemblyai_streamers:
                    st = AssemblyAIStreamingClient(api_key=aai_key, sample_rate=sample_rate, on_event=log_event)
                    st.start()
                    self.assemblyai_streamers[source] = st
                    self.assemblyai_offsets.setdefault(source, 0.0)

    def dispatch_audio(self, source: str, chunk_bytes: bytes, sample_rate: int):
        """Dispatch audio chunk asynchronously to all active provider streamers."""
        with self.lock:
            session = get_active_session()
            if session and session.chrome is not None:
                return
            # 1. Deepgram streamer auto-start / dispatch
            dg = self.deepgram_streamers.get(source)
            if dg is None:
                dg_key = os.environ.get("DEEPGRAM_API_KEY")
                if dg_key:
                    st = DeepgramStreamingClient(dg_key, sample_rate, on_event=log_event)
                    st.start()
                    self.deepgram_streamers[source] = st
                    self.deepgram_offsets.setdefault(source, 0.0)
                    dg = st
            if dg:
                dg.send_pcm16(chunk_bytes)

            # 2. Gladia streamer auto-start / dispatch
            gl = self.gladia_streamers.get(source)
            if gl is None:
                gl_key = os.environ.get("GLADIA_API_KEY")
                if gl_key:
                    st = GladiaStreamingClient(api_key=gl_key, sample_rate=sample_rate, on_event=log_event)
                    st.start()
                    self.gladia_streamers[source] = st
                    self.gladia_offsets.setdefault(source, 0.0)
                    gl = st
            if gl:
                gl.send_pcm16(chunk_bytes)

            # 3. AssemblyAI streamer auto-start / dispatch
            aai = self.assemblyai_streamers.get(source)
            if aai is None:
                aai_key = os.environ.get("ASSEMBLYAI_API_KEY")
                if aai_key:
                    st = AssemblyAIStreamingClient(api_key=aai_key, sample_rate=sample_rate, on_event=log_event)
                    st.start()
                    self.assemblyai_streamers[source] = st
                    self.assemblyai_offsets.setdefault(source, 0.0)
                    aai = st
            if aai:
                aai.send_pcm16(chunk_bytes)

    def collect_raw_words(self, provider: str) -> List[Dict[str, Any]]:
        with self.lock:
            if provider == "deepgram":
                words = list(self.retired_words_deepgram)
                for src, streamer in self.deepgram_streamers.items():
                    snap = streamer.snapshot()
                    off = self.deepgram_offsets.get(src, 0.0)
                    for w in snap["final_words"]:
                        words.append({
                            "source": src,
                            "word": w["word"],
                            "start": (w.get("start") or 0.0) + off,
                            "end": (w.get("end") or 0.0) + off,
                            "confidence": w.get("confidence"),
                        })
                words.sort(key=lambda x: (x.get("start") or 0.0))
                return words
            elif provider == "gladia":
                words = list(self.retired_words_gladia)
                for src, streamer in self.gladia_streamers.items():
                    snap = streamer.snapshot()
                    off = self.gladia_offsets.get(src, 0.0)
                    for w in snap["final_words"]:
                        words.append({
                            "source": src,
                            "word": w["word"],
                            "start": (w.get("start") or 0.0) + off,
                            "end": (w.get("end") or 0.0) + off,
                            "confidence": w.get("confidence"),
                        })
                words.sort(key=lambda x: (x.get("start") or 0.0))
                return words
            elif provider == "assemblyai":
                words = list(self.retired_words_assemblyai)
                for src, streamer in self.assemblyai_streamers.items():
                    snap = streamer.snapshot()
                    off = self.assemblyai_offsets.get(src, 0.0)
                    for w in snap["final_words"]:
                        words.append({
                            "source": src,
                            "word": w["word"],
                            "start": (w.get("start") or 0.0) + off,
                            "end": (w.get("end") or 0.0) + off,
                            "confidence": w.get("confidence"),
                        })
                words.sort(key=lambda x: (x.get("start") or 0.0))
                return words
            return []

    def get_interim_text(self) -> Dict[str, str]:
        with self.lock:
            res = {}
            for src, streamer in self.deepgram_streamers.items():
                snap = streamer.snapshot()
                if snap.get("interim"):
                    res[src] = snap["interim"]
            return res

    def stop_all(self, block: bool = True):
        threads = []
        with self.lock:
            for src, s in list(self.deepgram_streamers.items()):
                t = self._retire_deepgram_streamer(src, s)
                if t:
                    threads.append(t)
            self.deepgram_streamers.clear()

            for src, s in list(self.gladia_streamers.items()):
                t = self._retire_gladia_streamer(src, s)
                if t:
                    threads.append(t)
            self.gladia_streamers.clear()

            for src, s in list(self.assemblyai_streamers.items()):
                t = self._retire_assemblyai_streamer(src, s)
                if t:
                    threads.append(t)
            self.assemblyai_streamers.clear()

        if block:
            for t in threads:
                t.join(timeout=2.0)

    def reset(self):
        with self.lock:
            self.stop_all()
            self.generation += 1
            self.deepgram_offsets.clear()
            self.gladia_offsets.clear()
            self.assemblyai_offsets.clear()
            self.retired_words_deepgram.clear()
            self.retired_words_gladia.clear()
            self.retired_words_assemblyai.clear()
            self.seen_word_keys.clear()
            self.reconnect_counts = {"deepgram": 0, "gladia": 0, "assemblyai": 0}


# ---------------------------------------------------------------------------
# Global Session & Provider State
# ---------------------------------------------------------------------------
_GLOBAL_LOCK = threading.Lock()
_LESSON_CONTROL_LOCK = threading.RLock()
_ACTIVE_SESSION: Optional[ActiveLessonSession] = None
_CLOSED_CAPTURES: collections.OrderedDict[str, ActiveLessonSession] = collections.OrderedDict()
_PROVIDER_MANAGER = ProviderManager()


def get_active_session() -> Optional[ActiveLessonSession]:
    with _GLOBAL_LOCK:
        return _ACTIVE_SESSION


def set_active_session(session: Optional[ActiveLessonSession]):
    global _ACTIVE_SESSION
    with _GLOBAL_LOCK:
        previous = _ACTIVE_SESSION
        _ACTIVE_SESSION = session
    if not os.environ.get("ESL_TEACHING_TOKEN"):
        return
    if session is not None and session is not previous:
        _save_teaching_session(session)
    elif session is None and previous is not None and previous.state == "ended":
        _save_teaching_session(previous, final=True)


def assemble_live_words(dg_words, gl_words, aai_words, captured_clock):
    newest = max((word.get("end") or 0.0 for word in dg_words), default=0.0)
    return build_consensus_words(
        dg_words,
        gl_words,
        aai_words=aai_words,
        gladia_active=bool(os.environ.get("GLADIA_API_KEY")),
        assemblyai_active=bool(os.environ.get("ASSEMBLYAI_API_KEY")),
        audio_clock=max(captured_clock, newest),
    )


def _teaching_record(session, include_words=False):
    root = os.environ.get("ESL_TEACHING_AUDIO_ROOT", "audio")
    record = teaching_transcript.lesson_info(session, root)
    if record is not None:
        record["audio_clock_s"] = session.get_audio_clock()
        record["transcription_engine"] = session.transcription_engine
    if record is not None and include_words and session.chrome is not None:
        with session.lock:
            record["segments"] = session.chrome.snapshot()
        record["words"] = []
        return record
    if record is not None and include_words:
        manager = get_provider_manager()
        with manager.lock:
            dg, gladia, assembly = (
                manager.collect_raw_words(provider) for provider in ("deepgram", "gladia", "assemblyai")
            )
        record["words"] = assemble_live_words(
            dg, gladia, assembly, float("inf") if session.state == "ended" else session.get_audio_clock()
        )
    return record


def _save_teaching_session(session, final=False):
    try:
        record = _teaching_record(session, include_words=final)
        if record is not None:
            teaching_transcript.write_session_file(os.environ.get("ESL_TEACHING_AUDIO_ROOT", "audio"), record)
    except Exception as exc:
        log_event("teaching_snapshot_write_error", error_type=type(exc).__name__)


def get_provider_manager() -> ProviderManager:
    return _PROVIDER_MANAGER


def capture_from_event(payload, closed=False):
    lesson_id = payload.get("lesson_id")
    if not isinstance(lesson_id, str):
        return None
    with _GLOBAL_LOCK:
        session = _CLOSED_CAPTURES.get(lesson_id) if closed else _ACTIVE_SESSION
    if session is not None and AudioIngestionHandler._matches(
        session, str(payload.get("owner") or ""), payload.get("lesson_id"), payload.get("generation")
    ):
        return session
    return None


def abandon_disconnected_capture(timeout=25):
    session = get_active_session()
    if not session or not session.require_ownership or perf_counter() - session.last_client_seen < timeout:
        return
    # Do not block normal provider work on a boundary already being processed.
    if not _LESSON_CONTROL_LOCK.acquire(blocking=False):
        return
    try:
        if session is get_active_session() and perf_counter() - session.last_client_seen >= timeout:
            finish_active_lesson(session.lesson_dir, timeout=2, client_error="Recorder connection lost")
    finally:
        _LESSON_CONTROL_LOCK.release()


def publish_chrome_transcript(session, *, final=False):
    with session.lock:
        segments = session.chrome.snapshot()
        metadata = {
            "engine": chrome_stt.LOCAL, "quality": "command", "process_locally": True,
            "native_punctuation": session.native_punctuation, "timing": chrome_stt.TIMING,
            "diagnostics": {source: dict(row) for source, row in session.chrome.health.items()},
            "unconfirmed": list(session.chrome.unconfirmed),
        }
        clock = session.get_audio_clock()
        observed_ns = time.time_ns()
    result = transcript_persistence.publish_transcript_snapshot(
        session.lesson_dir, lesson_id=session.lesson_id, segments=segments,
        source_variant=chrome_stt.LOCAL, audio_clock_s=clock, transcription=metadata, final=final,
        observed_ns=observed_ns,
        transcript_text="[Approximate result times on the recording clock]\n" +
        transcript_persistence.format_transcript(chrome_stt.turns(segments)),
    )
    return result


def _publish_final_transcript(session):
    if session.chrome is not None:
        result = publish_chrome_transcript(session, final=True)
        transcript_persistence.export_canonical_files(session.lesson_dir, result["snapshot"])
        return
    manager = get_provider_manager()
    with manager.lock:
        dg, gl, aai = (manager.collect_raw_words(provider) for provider in ("deepgram", "gladia", "assemblyai"))
    previous = transcript_persistence.read_committed_revision(session.lesson_dir)
    dg = dg or previous.get("words", [])
    gl = gl or previous.get("words_gladia", [])
    aai = aai or previous.get("words_assemblyai", [])
    words = assemble_live_words(dg, gl, aai, float("inf"))
    words = words or previous.get("words_consensus", []) or dg
    turns = lesson_turns.group_turns(words, hard_gap_s=8.0)
    segments = transcript_persistence.assign_segment_ids(turns, previous.get("segments", []))
    text = transcript_persistence.format_transcript(turns)
    committed = transcript_persistence.publish_transcript_snapshot(
        session.lesson_dir, raw_dg=dg, consensus_words=words, raw_gl=gl, raw_aai=aai,
        transcript_text=text, segments=segments, lesson_id=session.lesson_id,
        audio_clock_s=session.get_audio_clock(), final=True,
    )
    transcript_persistence.export_canonical_files(session.lesson_dir, committed["snapshot"])


def finish_active_lesson(expected_dir=None, **close_options):
    with _LESSON_CONTROL_LOCK:
        session = get_active_session()
        if expected_dir and (not session or session.lesson_dir != expected_dir):
            return None
        result = session.close(**close_options) if session else None
        get_provider_manager().stop_all()
        if session is not None:
            if session.require_ownership:
                try:
                    _publish_final_transcript(session)
                except Exception as exc:
                    session.transcript_save_error = str(exc)
                    result["transcript_save_error"] = True
                    session.last_finalization_result = result
                    session.write_manifest()
                    log_event("final_transcript_save_error", error_type=type(exc).__name__)
            session.monitor_finalized.set()
            with _GLOBAL_LOCK:
                _CLOSED_CAPTURES[session.lesson_id] = session
                if len(_CLOSED_CAPTURES) > 8:
                    _CLOSED_CAPTURES.popitem(last=False)
        set_active_session(None)
        return result


# ---------------------------------------------------------------------------
# HTTP Audio Ingestion Server
# ---------------------------------------------------------------------------
class AudioIngestionHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy HTTP request logging to stderr
        pass

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Content-Length, X-Track-Id, X-Seq, X-Sample-Rate, X-Timestamp, X-Lesson-Id, X-Capture-Generation, X-Capture-Owner, Authorization",
        )
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        if self.path == "/local-recognition.js" and chrome_stt.enabled() and self.client_address[0] in {"127.0.0.1", "::1"}:
            body = (chrome_stt.ROOT / "recognition.js").read_bytes()
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path in ("/health", "/healthz"):
            self._send_json(200, {"status": "ok", "time": datetime.now(timezone.utc).isoformat()})
            return

        if self.path in {"/teaching/status", "/teaching/snapshot"}:
            token = os.environ.get("ESL_TEACHING_TOKEN")
            authorization = self.headers.get("Authorization", "")
            if not token or self.client_address[0] not in {"127.0.0.1", "::1"} or not hmac.compare_digest(
                authorization.encode(), f"Bearer {token}".encode()
            ):
                self._send_json(404, {"error": "Not Found"})
                return
            session = get_active_session()
            record = None
            if session and session.state in {"recording", "paused"}:
                record = _teaching_record(session, include_words=self.path == "/teaching/snapshot")
                if get_active_session() is not session or session.state == "ended":
                    record = None
            self._send_json(200, {"lesson": record})
            return

        if self.path == "/status":
            if not self._authorized_capture():
                self._send_json(403, {"ok": False, "error": "Capture authorization required"})
                return
            session = get_active_session()
            pm = get_provider_manager()
            if not session:
                self._send_json(200, {"active": False, "lesson_state": "idle"})
                return

            status_payload = {
                "active": True,
                "lesson_dir": session.lesson_dir,
                "student": session.student,
                "lesson_state": session.state,
                "capture_mode": session.capture_mode,
                "transcription_engine": session.transcription_engine,
                "audio_clock_s": round(session.get_audio_clock(), 2),
                "reconnect_counts": pm.reconnect_counts,
                "tracks": {
                    src: {
                        "sample_rate": t.sample_rate,
                        "samples_received": t.samples_received,
                        "samples_written": t.recorder.bytes_written // 2,
                        "last_seq": t.last_seq,
                        "dropped_chunks": t.dropped_chunks,
                        "duplicate_chunks": t.duplicate_chunks,
                    }
                    for src, t in session.tracks.items()
                },
            }
            self._send_json(200, status_payload)
            return

        self._send_json(404, {"error": "Not Found"})

    def _authorized_capture(self):
        authorization = self.headers.get("Authorization", "")
        return self.client_address[0] in {"127.0.0.1", "::1"} and hmac.compare_digest(
            authorization.encode(), f"Bearer {get_capture_token()}".encode()
        )

    def _ack(self, session, **fields):
        self._send_json(200, {
            "ok": True, "lesson_id": session.lesson_id, "generation": session.generation,
            "lesson_dir": session.lesson_dir, "state": session.state, **fields,
            "transcription_engine": session.transcription_engine,
        })

    def do_POST(self):
        if not self._authorized_capture():
            self._send_json(403, {"ok": False, "error": "Capture authorization required"})
            return
        try:
            limit = 1024 * 1024 if self.path == "/chunk" else 256 * 1024
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= limit:
                raise ValueError
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError
            body = {} if self.path == "/chunk" else json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, OSError):
            self._send_json(400, {"ok": False, "error": "Invalid capture request"})
            return

        owner = self.headers.get("X-Capture-Owner") or body.get("owner")
        if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_-]{24,100}", owner):
            self._send_json(400, {"ok": False, "error": "Capture owner required"})
            return

        if self.path == "/lesson/local":
            self._capture_local(owner, body)
            return

        with _LESSON_CONTROL_LOCK:
            if self.path == "/lesson/start":
                self._start_capture(owner, body)
                return
            lesson_id = self.headers.get("X-Lesson-Id") or body.get("lesson_id")
            generation = self.headers.get("X-Capture-Generation") or body.get("generation")
            control = self.path in {"/lesson/pause", "/lesson/resume", "/lesson/end"}
            seq = body.get("control_seq")
            if control and (type(seq) is not int or not 1 <= seq <= MAX_CONTROL_SEQUENCE):
                self._send_json(400, {"ok": False, "error": "Invalid control sequence"})
                return
            session = get_active_session()
            if self.path == "/lesson/end":
                closed = capture_from_event(
                    {"owner": owner, "lesson_id": lesson_id, "generation": generation}, closed=True
                )
                if closed:
                    # Recover an End acknowledgement (including lease closure)
                    # without touching the ended capture or the current lesson.
                    if self._stale_control(closed, seq):
                        self._send_json(409, {"ok": False, "error": "Stale capture control"})
                    else:
                        self._send_json(200, {**closed.last_finalization_result, "control_seq": seq})
                    return
            if not self._matches(session, owner, lesson_id, generation):
                self._send_json(409, {"ok": False, "error": "Stale or unrelated capture"})
                return
            session.last_client_seen = perf_counter()
            if self.path == "/chunk":
                self._capture_chunk(session, raw)
            elif self.path == "/lesson/heartbeat":
                self._ack(session)
            elif control:
                self._capture_control(session, seq, body)
            else:
                self._send_json(404, {"ok": False, "error": "Unknown capture operation"})

    @staticmethod
    def _matches(session, owner, lesson_id, generation):
        return (
            session is not None and session.lesson_id == lesson_id
            and str(session.generation) == str(generation)
            and hmac.compare_digest(session.owner_id, owner)
        )

    def _start_capture(self, owner, body):
        engine = body.get("transcription_engine", chrome_stt.CLOUD)
        native = body.get("native_punctuation", False)
        if (engine not in (chrome_stt.CLOUD, chrome_stt.LOCAL) or type(native) is not bool
                or (engine == chrome_stt.LOCAL and not chrome_stt.enabled())):
            self._send_json(400, {"ok": False, "error": "Transcription engine is unavailable"})
            return
        session = get_active_session()
        if session:
            if (session.owner_id == owner and session.state == "recording"
                    and session.transcription_engine == engine and session.native_punctuation == native):
                session.last_client_seen = perf_counter()
                self._ack(session, idempotent=True)
            else:
                self._send_json(409, {"ok": False, "error": "Another recorder owns the active lesson"})
            return
        if any(closed.owner_id == owner for closed in _CLOSED_CAPTURES.values()):
            self._send_json(409, {"ok": False, "error": "This capture has already ended"})
            return

        sources = body.get("sources")
        if not isinstance(sources, dict) or not sources or any(
            source not in CAPTURE_TRACKS or type(rate) is not int or not 8000 <= rate <= 192000
            for source, rate in sources.items()
        ):
            self._send_json(400, {"ok": False, "error": "Invalid microphone configuration"})
            return
        student = lesson_library.clean_student_name(str(body.get("student") or "")[:160])
        mode = body.get("capture_mode") or "audio_worklet"
        if mode not in ("audio_worklet", "script_processor"):
            self._send_json(400, {"ok": False, "error": "Invalid capture mode"})
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join("audio", f"{lesson_library.slugify_student(student) or 'lesson'}_{stamp}")
        folder = base
        suffix = 1
        try:
            while True:
                try:
                    os.makedirs(folder)
                    break
                except FileExistsError:
                    folder = f"{base}_{suffix}"
                    suffix += 1
            session = ActiveLessonSession(folder, student=student, capture_mode=mode, owner_id=owner,
                                          transcription_engine=engine, native_punctuation=native)
            for source, rate in sources.items():
                session.add_track(source, rate)
            lesson_library.write_lesson_meta(folder, student=student, recorded=datetime.now().strftime("%Y-%m-%d %H:%M"),
                                             transcription_engine=engine, native_punctuation=native)
        except (ValueError, OSError) as exc:
            if session is not None:
                session.close(client_error="Unable to start capture")
            log_event("capture_start_failed", error_type=type(exc).__name__)
            self._send_json(500, {"ok": False, "error": "Unable to initialize audio storage"})
            return
        manager = get_provider_manager()
        manager.reset()
        set_active_session(session)
        if session.chrome is None:
            manager.start_streams(sources)
        self._ack(session)

    def _capture_chunk(self, session, raw):
        source = self.headers.get("X-Track-Id")
        try:
            seq = int(self.headers.get("X-Seq", ""))
            rate = int(self.headers.get("X-Sample-Rate", ""))
            if source not in session.tracks or not 0 <= seq < MAX_CAPTURE_SEQUENCES or not raw or len(raw) % 2:
                raise ValueError
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid audio chunk"})
            return

        track = session.tracks[source]
        if rate != track.sample_rate or (seq < track.max_seq and seq in track.missing_seqs):
            self._send_json(409, {"ok": False, "error": "Sample rate changed or audio arrived out of order"})
            return
        status, ok = session.write_chunk(source, seq, raw, rate)
        if not ok:
            self._send_json(503 if status in {"recorder_error", "writer_busy"} else 409, {"ok": False, "error": status})
            return
        if status == "accepted" and session.chrome is None:
            get_provider_manager().dispatch_audio(source, raw, rate)
        self._ack(session, status=status, seq=seq, track=source, samples=len(raw) // 2)

    def _capture_local(self, owner, body):
        session = get_active_session()
        if (not self._matches(session, owner, body.get("lesson_id"), body.get("generation"))
                or session.chrome is None):
            self._send_json(409, {"ok": False, "error": "Chrome result is outside its capture window"})
            return
        marks = (chrome_stt.punctuation_marks(body.get("text"))
                 if body.get("kind") == "final" and not session.native_punctuation else [])
        # Keep model inference and transcript fsync off the audio/control lock.
        with _LESSON_CONTROL_LOCK:
            if get_active_session() is not session:
                status, result, changed = 409, {"ok": False, "error": "Stale or unrelated capture"}, False
            else:
                status, result, changed = self._accept_chrome_event(session, body, marks)
        if status != 200:
            self._send_json(status, result)
            return
        if changed or session.transcript_save_error:
            try:
                publish_chrome_transcript(session)
                session.transcript_save_error = ""
            except (OSError, ValueError) as exc:
                session.transcript_save_error = "Chrome transcript could not be saved"
                log_event("chrome_transcript_save_error", error_type=type(exc).__name__)
                self._send_json(503, {"ok": False, "error": session.transcript_save_error})
                return
        self._ack(session)

    def _accept_chrome_event(self, session, body, marks):
        chrome = session.chrome
        kind = body.get("kind")
        if (chrome is None or type(body.get("epoch")) is not int or body["epoch"] != chrome.epoch
                or (session.state != "recording" and not (kind == "boundary" and session.state == "paused"))):
            return 409, {"ok": False, "error": "Chrome result is outside its capture window"}, False
        if kind == "boundary":
            seq = body.get("control_seq")
            if type(seq) is not int or not session.control_seq < seq <= MAX_CONTROL_SEQUENCE or body.get("action") not in ("pause", "end"):
                return 409, {"ok": False, "error": "Stale transcription boundary"}, False
            with session.lock, session.paid_dispatch_lock:
                chrome.fenced = True
                if body["action"] == "end":
                    session.paid_dispatch_closed = True
            return 200, {}, False
        if kind == "interim" and chrome.fenced:
            return 200, {}, False
        source = body.get("source")
        if source not in CAPTURE_TRACKS or source not in session.tracks:
            return 400, {"ok": False, "error": "Invalid Chrome track"}, False
        try:
            with session.lock:
                changed = chrome.receive({**body, "native": session.native_punctuation}, session.get_audio_clock(source), marks)
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}, False
        return 200, {}, changed

    def _stale_control(self, session, seq):
        return seq < session.control_seq or (seq == session.control_seq and self.path != session.control_action)

    def _capture_control(self, session, seq, body):
        if self._stale_control(session, seq):
            self._send_json(409, {"ok": False, "error": "Stale capture control"})
            return
        if seq == session.control_seq and session.control_ack is not None:
            self._send_json(200, session.control_ack)
            return
        # Fence older commands even while this boundary waits for PCM. The
        # same command can retry a rejected boundary using its original sequence.
        session.control_seq = seq
        session.control_action = self.path
        session.control_ack = None
        if self.path == "/lesson/resume":
            status, result = 200, session.resume()
        else:
            status, result = self._capture_boundary(session, body)
        if result["ok"]:
            if session.chrome is not None and self.path in ("/lesson/pause", "/lesson/resume"):
                with session.lock, session.paid_dispatch_lock:
                    session.chrome.reset_drafts()
                    session.chrome.epoch = seq
                    session.chrome.fenced = self.path == "/lesson/pause"
            result = {**result, "control_seq": seq}
            session.control_ack = result
        self._send_json(status, result)

    def _capture_boundary(self, session, body):
        counts = body.get("expected_seqs")
        client_drops = body.get("client_dropped_seqs", {})
        if (
            not isinstance(counts, dict) or set(counts) != set(session.tracks)
            or any(type(n) is not int or not 0 <= n <= MAX_CAPTURE_SEQUENCES for n in counts.values())
            or not isinstance(client_drops, dict)
            or any(
                src not in counts or not isinstance(seqs, list)
                or any(type(n) is not int or not 0 <= n < counts[src] for n in seqs)
                for src, seqs in client_drops.items()
            )
        ):
            return 400, {"ok": False, "error": "Invalid track boundary"}
        comparison = session._build_pause_summary(counts)
        unreceived = any(comparison["missing_seqs"].values())
        if any(counts[src] < track.max_seq + 1 for src, track in session.tracks.items()):
            return 409, {"ok": False, "error": "Stale track boundary"}
        if unreceived and body.get("allow_incomplete") is not True:
            return 409, {"ok": False, "error": "Audio still outstanding", "missing_seqs": comparison["missing_seqs"]}
        if self.path == "/lesson/pause":
            return 200, session.pause(expected_seqs=counts, timeout=2)
        return 200, finish_active_lesson(
            session.lesson_dir, expected_seqs=counts, client_dropped_seqs=client_drops,
            timeout=2, client_error="Capture interrupted" if body.get("interrupted") is True else "",
        )


class AudioIngestionServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


_SERVER_LOCK = threading.Lock()
_SERVER_INSTANCE: Optional[AudioIngestionServer] = None
_SERVER_THREAD: Optional[threading.Thread] = None


def ensure_ingestion_server(host: str = INGESTION_HOST, port: int = INGESTION_PORT) -> AudioIngestionServer:
    """Singleton guard ensuring exactly one background HTTP ingestion daemon runs per process."""
    global _SERVER_INSTANCE, _SERVER_THREAD
    with _SERVER_LOCK:
        if _SERVER_INSTANCE is not None:
            return _SERVER_INSTANCE

        try:
            server = AudioIngestionServer((host, port), AudioIngestionHandler)
            thread = threading.Thread(
                target=server.serve_forever, daemon=True, name="audio-ingestion-daemon"
            )
            thread.start()
            _SERVER_INSTANCE = server
            _SERVER_THREAD = thread
            log_event("ingestion_server_started", host=host, port=port)
            return server
        except Exception as e:
            log_event("ingestion_server_start_error", host=host, port=port, error=str(e))
            raise

def stop_ingestion_server():
    """Cleanly stop the ingestion daemon server if running."""
    global _SERVER_INSTANCE, _SERVER_THREAD
    with _SERVER_LOCK:
        if _SERVER_INSTANCE is not None:
            try:
                _SERVER_INSTANCE.shutdown()
                _SERVER_INSTANCE.server_close()
            except Exception:
                pass
            _SERVER_INSTANCE = None
            _SERVER_THREAD = None
