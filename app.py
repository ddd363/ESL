"""Lesson Transcriber.

Live lesson transcription with two microphones (teacher + student), a single
timestamped transcript that autosaves during class, and an optional
post-lesson high-accuracy pass through Replicate (whisper-diarization).
"""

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

import base64
import collections
import concurrent.futures
import hashlib
import html
import json
import math
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from time import perf_counter
try:
    import httpx
except ImportError:
    httpx = None
try:
    import replicate
except ImportError:
    replicate = None
try:
    import streamlit as st
    import streamlit.components.v1 as components
    _HAS_STREAMLIT = True
except ImportError:
    st = None
    components = None
    _HAS_STREAMLIT = False

import lesson_audio
import lesson_library
import lesson_turns
import live_runtime
import chrome_stt
import live_workspace
if _HAS_STREAMLIT:
    import monitor_ui
import transcript_persistence
from feedback_retrospective import (
    atomic_save_feedback,
    create_retrospective_snapshot,
    format_inspection_json,
    format_inspection_markdown,
    load_lesson_feedback,
    merge_retrospective_result,
    resolve_lesson_words,
)
from assemblyai_stream import AssemblyAIStreamingClient
from deepgram_stream import DeepgramStreamingClient
from gladia_stream import GladiaStreamingClient
from live_consensus import build_consensus_words, normalize_token
from live_sentences import (
    in_feedback_window,
    index_words_to_sentences,
    low_confidence_words,
    newest_word_end,
    settled_sentences,
    split_sentences,
    update_feedback_windows,
)
from deepseek_consensus import (
    DEEPSEEK_UTTERANCE_MODEL,
    build_utterance_candidates_payload,
    make_utterance_key,
    run_deepseek_utterance_job,
)

if _HAS_STREAMLIT and st:
    st.set_page_config(
        page_title="Lesson Transcriber",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

try:
    import websocket
except Exception:
    websocket = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
AUDIO_DIR = "audio"
APP_EVENT_LOG = os.environ.get("ESL_EVENT_LOG", os.path.join(AUDIO_DIR, "events.log"))
LEGACY_AUDIO_EXTS = {".wav", ".m4a"}
LESSON_AUDIO_EXTS = lesson_library.LESSON_AUDIO_EXTS
SOURCE_LABELS = {"student": "Student", "teacher": "Teacher"}
AUTOSAVE_INTERVAL_S = 5.0
# Silence *within one speaker* that ends their turn. Turns are grouped per
# microphone (see lesson_turns), so these are the only things that end one —
# the gap used to be near-dead, because any word from the other mic broke the
# turn first. The ordinary gap applies only once a sentence has closed; a
# learner pausing mid-thought keeps their turn until the hard gap.
TURN_GAP_SECONDS = 2.0
TURN_HARD_GAP_SECONDS = 8.0
TURN_MAX_SECONDS = 60.0
REPLICATE_TIMEOUT_S = 1800
LIVE_SETTLE_SECONDS = 3.0        # how far behind the newest word before a sentence is trusted
# Only single-word utterances are skipped - "Yes." / "Yeah." / "Yep." are 47% of
# the student's "sentences" and cannot carry a grammar error. At 5 this hid 81%
# of the transcript, so the counter reported work with nothing on screen to show
# for it. Set to 1 to underline literally every sentence.
LIVE_MIN_WORDS = 2
LIVE_LOW_CONFIDENCE = 0.7        # below this a word is flagged to the model as unreliable
LIVE_FEEDBACK_MAX_INFLIGHT = 3
LIVE_FEEDBACK_MAX_CALLS_PER_LESSON = 400
LIVE_FEEDBACK_CONTEXT_TURNS = 2
LIVE_FEEDBACK_TIMEOUT_S = 45     # DeepSeek is occasionally very slow to first byte
LIVE_FEEDBACK_MAX_ATTEMPTS = 3   # a timeout is transient; keep the sentence grey and retry
LIVE_FEEDBACK_MAX_TOKENS = 300
LIVE_FEEDBACK_SOURCE = "student"

DEEPGRAM_RESTART_MIN_INTERVAL_S = 1.0
DEEPGRAM_SEND_STALL_S = 4.0      # a write in flight this long means a wedged socket
DEEPGRAM_DEFAULT_MODEL = os.environ.get("DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_DEFAULT_LANGUAGE = os.environ.get("DEEPGRAM_LANGUAGE", "en")
DEEPGRAM_KEYTERMS = tuple(
    term.strip() for term in os.environ.get("DEEPGRAM_KEYTERMS", "").split(",") if term.strip()
)
DEEPGRAM_SMART_FORMAT = os.environ.get("DEEPGRAM_SMART_FORMAT", "false").lower() == "true"
DEEPGRAM_FILLER_WORDS = os.environ.get("DEEPGRAM_FILLER_WORDS", "true").lower() == "true"
DEEPGRAM_ENDPOINTING_MS = int(os.environ.get("DEEPGRAM_ENDPOINTING_MS", "400"))

GLADIA_RESTART_MIN_INTERVAL_S = 1.0
GLADIA_SEND_STALL_S = 4.0

ASSEMBLYAI_RESTART_MIN_INTERVAL_S = 1.0
ASSEMBLYAI_SEND_STALL_S = 4.0

RECORDER_COMPONENT_DIR = os.path.join(
    os.path.dirname(__file__), "components", "audio_recorder"
)
audio_recorder_component = (
    components.declare_component("audio_recorder", path=RECORDER_COMPONENT_DIR)
    if components is not None
    else None
)
# Keep executors alive and bounded across Streamlit reruns.
BACKGROUND_EXECUTOR = live_runtime.POST_LESSON_EXECUTOR
LIVE_FEEDBACK_EXECUTOR = live_runtime.EXECUTOR

MIME_EXTENSIONS = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
}


def log_event(event, **fields):
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    try:
        with open(APP_EVENT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _format_clock(seconds):
    if not isinstance(seconds, (int, float)) or seconds < 0:
        seconds = 0
    total = int(seconds)
    h, remainder = divmod(total, 3600)
    m, s = divmod(remainder, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Deepgram live streaming (one websocket per microphone source)
# ---------------------------------------------------------------------------
class DeepgramStreamingClient:
    def __init__(
        self,
        api_key,
        sample_rate,
        model=DEEPGRAM_DEFAULT_MODEL,
        language=DEEPGRAM_DEFAULT_LANGUAGE,
        keyterms=DEEPGRAM_KEYTERMS,
        smart_format=DEEPGRAM_SMART_FORMAT,
        filler_words=DEEPGRAM_FILLER_WORDS,
        endpointing=DEEPGRAM_ENDPOINTING_MS,
    ):
        self.api_key = api_key
        self.sample_rate = int(sample_rate) if sample_rate else 16000
        self.model = model
        self.language = language
        self.keyterms = tuple(keyterms)
        self.smart_format = bool(smart_format)
        self.filler_words = bool(filler_words)
        self.endpointing = int(endpointing)
        self.ws = None
        self.thread = None
        self.keepalive_thread = None
        self.stop_event = threading.Event()
        self.connected_event = threading.Event()
        self.lock = threading.Lock()
        self.pending_chunks = collections.deque(maxlen=600)
        self.queue_lock = threading.Lock()
        self.queue_event = threading.Event()
        self.started_at = perf_counter()
        self.last_audio_sent_at = self.started_at
        self.disconnected_since = None
        self.final_words = []
        self.interim_text = ""
        self.error = None
        self.send_in_flight_since = None
        self.bytes_sent_total = 0
        self.bytes_enqueued_total = 0
        self.chunks_received = 0
        self.sender_thread = None
        self.transcript_events_received = 0
        # Signalled when Deepgram delivers the first is_final=True frame after
        # CloseStream is sent, confirming all final transcripts have arrived.
        self.final_flush_event = threading.Event()

    def _build_url(self):
        params = [
            ("model", self.model),
            ("language", self.language),
            ("encoding", "linear16"),
            ("sample_rate", str(self.sample_rate)),
            ("channels", "1"),
            ("interim_results", "true"),
            ("punctuate", "true"),
            ("smart_format", str(self.smart_format).lower()),
            ("filler_words", str(self.filler_words).lower()),
            ("endpointing", str(self.endpointing)),
        ]
        params.extend(("keyterm", term) for term in self.keyterms)
        return "wss://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)

    def _on_open(self, _ws):
        with self.lock:
            self.error = None
            self.disconnected_since = None
        self.connected_event.set()
        self._flush_pending_chunks()
        log_event("deepgram_stream_open", sample_rate=self.sample_rate, model=self.model)

    def _on_error(self, _ws, err):
        self.error = str(err)
        with self.lock:
            if self.disconnected_since is None:
                self.disconnected_since = perf_counter()
        self.connected_event.clear()
        log_event("deepgram_stream_error", error=self.error)

    def _on_close(self, _ws, status_code, message):
        with self.lock:
            if self.disconnected_since is None:
                self.disconnected_since = perf_counter()
        self.connected_event.clear()
        self.stop_event.set()
        log_event("deepgram_stream_close", status_code=status_code, message=message)

    def _flush_pending_chunks(self):
        """Wake the sender; it drains whatever is queued."""
        self.queue_event.set()

    def _send_keepalive_if_idle(self, now):
        """KeepAlive frames hold the socket open through lesson pauses."""
        with self.lock:
            idle_s = now - self.last_audio_sent_at
            ws_app = self.ws
        if idle_s < 3.0 or not ws_app:
            return
        try:
            self.send_in_flight_since = perf_counter()
            ws_app.send(json.dumps({"type": "KeepAlive"}))
            self.send_in_flight_since = None
            with self.lock:
                self.last_audio_sent_at = now
        except Exception as e:
            self.send_in_flight_since = None
            self.error = str(e)
            with self.lock:
                if self.disconnected_since is None:
                    self.disconnected_since = perf_counter()
            self.connected_event.clear()
            log_event("deepgram_keepalive_error", error=self.error)

    def _start_keepalive(self):
        if self.keepalive_thread and self.keepalive_thread.is_alive():
            return

        def _loop():
            while not self.stop_event.is_set():
                time.sleep(0.5)
                if self.stop_event.is_set():
                    break
                if not self.connected_event.is_set():
                    continue
                self._send_keepalive_if_idle(perf_counter())

        self.keepalive_thread = threading.Thread(
            target=_loop, daemon=True, name="deepgram-keepalive"
        )
        self.keepalive_thread.start()

    def _on_message(self, _ws, message):
        try:
            payload = json.loads(message)
        except Exception:
            return
        if not isinstance(payload, dict) or payload.get("type") != "Results":
            return
        self.transcript_events_received += 1
        is_final = bool(payload.get("is_final"))
        speech_final = bool(payload.get("speech_final"))
        if is_final:
            self.final_flush_event.set()
        alternatives = (payload.get("channel") or {}).get("alternatives") or []
        if not alternatives:
            return
        alt = alternatives[0]
        transcript = (alt.get("transcript") or "").strip()
        if is_final:
            records = []
            for item in alt.get("words") or []:
                if not isinstance(item, dict):
                    continue
                token = (item.get("punctuated_word") or item.get("word") or "").strip()
                if not token:
                    continue
                records.append({
                    "word": token,
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "confidence": item.get("confidence"),
                    "is_final": True,
                    "speech_final": speech_final,
                })
            with self.lock:
                if records:
                    self.final_words.extend(records)
                self.interim_text = ""
        elif transcript:
            with self.lock:
                self.interim_text = transcript

    def start(self):
        if websocket is None:
            self.error = "websocket_client_missing"
            log_event("deepgram_stream_unavailable", reason=self.error)
            return
        headers = [f"Authorization: Token {self.api_key}"]
        self.ws = websocket.WebSocketApp(
            self._build_url(),
            header=headers,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        ws_app = self.ws
        self.thread = threading.Thread(
            target=lambda: ws_app.run_forever(ping_interval=15, ping_timeout=8),
            daemon=True,
        )
        self.thread.start()
        self.sender_thread = threading.Thread(
            target=self._sender_loop, daemon=True, name="deepgram-sender"
        )
        self.sender_thread.start()
        self._start_keepalive()

    @property
    def is_active(self):
        # Read without the lock: a send that has been in flight far longer than
        # any healthy write means the socket is wedged, and the caller needs to
        # learn that even though connected_event still says "connected".
        stalled_since = self.send_in_flight_since
        if stalled_since is not None and perf_counter() - stalled_since > DEEPGRAM_SEND_STALL_S:
            return False
        with self.lock:
            return (
                self.ws is not None
                and self.connected_event.is_set()
                and self.error is None
                and not self.stop_event.is_set()
            )

    @property
    def is_connecting(self):
        with self.lock:
            return (
                self.ws is not None
                and not self.connected_event.is_set()
                and self.thread is not None
                and self.thread.is_alive()
                and not self.stop_event.is_set()
            )

    def send_pcm16(self, chunk_bytes):
        """Hand audio to the sender thread. Called from the Streamlit script
        thread, so it must never block and never touch the socket.

        websocket send() is a blocking write with no send timeout. On a
        half-open TCP connection - a Wi-Fi switch, a sleeping laptop, Deepgram
        going quiet - it stalls for the OS retransmit timeout, minutes at worst.
        Doing that inline froze the whole app, and doing it while holding
        self.lock froze every render behind it too, because snapshot() wants the
        same lock twice a second.
        """
        if not chunk_bytes or self.stop_event.is_set():
            return
        with self.queue_lock:
            self.pending_chunks.append(chunk_bytes)
            self.bytes_enqueued_total += len(chunk_bytes)
        self.queue_event.set()

    def _sender_loop(self):
        while not self.stop_event.is_set():
            self.queue_event.wait(0.25)
            self.queue_event.clear()
            if self.stop_event.is_set():
                break
            ws_app = self.ws
            if not ws_app or not self.connected_event.is_set():
                continue
            while not self.stop_event.is_set():
                with self.queue_lock:
                    if not self.pending_chunks:
                        break
                    chunk_bytes = self.pending_chunks.popleft()
                # Sent outside every lock, so a stalled write blocks nothing else.
                self.send_in_flight_since = perf_counter()
                try:
                    ws_app.send(chunk_bytes, opcode=2)
                except Exception as e:
                    self.send_in_flight_since = None
                    with self.lock:
                        self.error = str(e)
                        if self.disconnected_since is None:
                            self.disconnected_since = perf_counter()
                    self.connected_event.clear()
                    log_event("deepgram_stream_send_error", error=str(e))
                    break
                self.send_in_flight_since = None
                with self.lock:
                    self.last_audio_sent_at = perf_counter()
                    self.bytes_sent_total += len(chunk_bytes)

    def audio_seconds_sent(self):
        """Audio time this stream covered, for the next stream's timestamp offset.

        Counts what was captured, not what the socket accepted: if a stalled
        connection loses queued chunks, the lesson clock must not shift.
        """
        captured = max(self.bytes_enqueued_total, self.bytes_sent_total)
        return captured / (2.0 * self.sample_rate) if self.sample_rate else 0.0

    def snapshot(self):
        with self.lock:
            return {
                "final_words": list(self.final_words),
                "interim": (self.interim_text or "").strip(),
                "error": self.error,
                "bytes_sent_total": self.bytes_sent_total,
                "chunks_received": self.chunks_received,
                "transcript_events_received": self.transcript_events_received,
                "sample_rate": self.sample_rate,
            }

    def close(self):
        self.stop_event.set()
        self.connected_event.clear()
        try:
            if self.ws:
                try:
                    self.ws.send(json.dumps({"type": "CloseStream"}))
                except Exception:
                    pass
                # Wait briefly for the final is_final frame so the last words
                # spoken before End are not lost.
                self.final_flush_event.wait(timeout=3.0)
                try:
                    self.ws.close()
                except Exception:
                    pass
        finally:
            self.queue_event.set()
            if self.sender_thread and self.sender_thread.is_alive():
                self.sender_thread.join(timeout=0.5)
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=1.2)
            if self.keepalive_thread and self.keepalive_thread.is_alive():
                self.keepalive_thread.join(timeout=1.2)
            log_event("deepgram_stream_stopped", bytes_sent_total=self.bytes_sent_total)


# ---------------------------------------------------------------------------
# Lesson stream management
# ---------------------------------------------------------------------------
def start_deepgram_stream(source, sample_rate):
    api_key = os.environ.get("DEEPGRAM_API_KEY")
    if not api_key:
        return
    streamers = st.session_state.deepgram_streamers
    existing = streamers.get(source)
    if existing and (existing.is_active or existing.is_connecting):
        return
    if existing:
        # Already dead by the check above, so never wait on its socket here.
        _retire_streamer(source, existing, block=False)
    try:
        streamer = DeepgramStreamingClient(api_key=api_key, sample_rate=sample_rate or 16000)
        streamer.start()
        streamers[source] = streamer
        st.session_state.source_offsets.setdefault(source, 0.0)
        st.session_state.deepgram_last_restart_at = perf_counter()
        log_event("deepgram_stream_start", source=source, sample_rate=sample_rate)
    except Exception as e:
        streamers.pop(source, None)
        log_event("deepgram_stream_start_error", source=source, error=str(e))


def _retire_streamer(source, streamer, block=True):
    """Persist a retired stream without mutating Streamlit state off-thread."""
    def _store_snapshot():
        snap = streamer.snapshot()
        offset = st.session_state.source_offsets.get(source, 0.0)
        for word in snap["final_words"]:
            w_dict = {
                "source": source,
                "word": word["word"],
                "start": (word.get("start") or 0.0) + offset,
                "end": (word.get("end") or 0.0) + offset,
                "confidence": word.get("confidence"),
            }
            st.session_state.setdefault("lesson_words_deepgram", []).append(w_dict)
            st.session_state.lesson_words.append(w_dict)
        st.session_state.source_offsets[source] = offset + streamer.audio_seconds_sent()

    if not block:
        _store_snapshot()
        threading.Thread(target=lambda: streamer.close(), daemon=True,
                         name=f"deepgram-close-{source}").start()
        return

    try:
        streamer.close()
    except Exception:
        pass
    _store_snapshot()


def restart_dead_stream(source, sample_rate):
    now = perf_counter()
    last_restart = st.session_state.get("deepgram_last_restart_at")
    if last_restart is not None and now - last_restart < DEEPGRAM_RESTART_MIN_INTERVAL_S:
        return
    streamer = st.session_state.deepgram_streamers.pop(source, None)
    if streamer:
        log_event("deepgram_stream_restart", source=source, last_error=streamer.error)
        _retire_streamer(source, streamer, block=False)
    start_deepgram_stream(source, sample_rate)


def start_gladia_stream(source, sample_rate):
    api_key = os.environ.get("GLADIA_API_KEY")
    if not api_key:
        return
    streamers = st.session_state.setdefault("gladia_streamers", {})
    existing = streamers.get(source)
    if existing and (existing.is_active or existing.is_connecting):
        return
    if existing:
        _retire_gladia_streamer(source, existing, block=False)
    try:
        streamer = GladiaStreamingClient(
            api_key=api_key, sample_rate=sample_rate or 16000, on_event=log_event
        )
        streamer.start()
        streamers[source] = streamer
        st.session_state.setdefault("gladia_source_offsets", {}).setdefault(source, 0.0)
        st.session_state.gladia_last_restart_at = perf_counter()
        log_event("gladia_stream_start", source=source, sample_rate=sample_rate)
    except Exception as e:
        streamers.pop(source, None)
        log_event("gladia_stream_start_error", source=source, error=str(e))


def _retire_gladia_streamer(source, streamer, block=True):
    """Persist a retired Gladia stream without mutating Streamlit state off-thread."""
    def _store_snapshot():
        snap = streamer.snapshot()
        offsets = st.session_state.setdefault("gladia_source_offsets", {})
        offset = offsets.get(source, 0.0)
        for word in snap["final_words"]:
            st.session_state.setdefault("lesson_words_gladia", []).append({
                "source": source,
                "word": word["word"],
                "start": (word.get("start") or 0.0) + offset,
                "end": (word.get("end") or 0.0) + offset,
                "confidence": word.get("confidence"),
            })
        offsets[source] = offset + streamer.audio_seconds_sent()

    if not block:
        _store_snapshot()
        threading.Thread(target=lambda: streamer.close(), daemon=True,
                         name=f"gladia-close-{source}").start()
        return

    try:
        streamer.close()
    except Exception:
        pass
    _store_snapshot()


def restart_dead_gladia_stream(source, sample_rate):
    now = perf_counter()
    last_restart = st.session_state.get("gladia_last_restart_at")
    if last_restart is not None and now - last_restart < GLADIA_RESTART_MIN_INTERVAL_S:
        return
    streamers = st.session_state.setdefault("gladia_streamers", {})
    streamer = streamers.pop(source, None)
    if streamer:
        log_event("gladia_stream_restart", source=source, last_error=streamer.error)
        _retire_gladia_streamer(source, streamer, block=False)
    start_gladia_stream(source, sample_rate)


def start_assemblyai_stream(source, sample_rate):
    api_key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not api_key:
        return
    streamers = st.session_state.setdefault("assemblyai_streamers", {})
    existing = streamers.get(source)
    if existing and (existing.is_active or existing.is_connecting):
        return
    if existing:
        _retire_assemblyai_streamer(source, existing, block=False)
    try:
        streamer = AssemblyAIStreamingClient(
            api_key=api_key, sample_rate=sample_rate or 16000, on_event=log_event
        )
        streamer.start()
        streamers[source] = streamer
        st.session_state.setdefault("assemblyai_source_offsets", {}).setdefault(source, 0.0)
        st.session_state.assemblyai_last_restart_at = perf_counter()
        log_event("assemblyai_stream_start", source=source, sample_rate=sample_rate)
    except Exception as e:
        streamers.pop(source, None)
        log_event("assemblyai_stream_start_error", source=source, error=str(e))


def _retire_assemblyai_streamer(source, streamer, block=True):
    """Persist a retired AssemblyAI stream without mutating Streamlit state off-thread."""
    def _store_snapshot():
        snap = streamer.snapshot()
        offsets = st.session_state.setdefault("assemblyai_source_offsets", {})
        offset = offsets.get(source, 0.0)
        for word in snap["final_words"]:
            st.session_state.setdefault("lesson_words_assemblyai", []).append({
                "source": source,
                "word": word["word"],
                "start": (word.get("start") or 0.0) + offset,
                "end": (word.get("end") or 0.0) + offset,
                "confidence": word.get("confidence"),
                "is_final": word.get("is_final", True),
                "word_is_final": word.get("word_is_final", True),
                "turn_order": word.get("turn_order"),
            })
        offsets[source] = offset + streamer.audio_seconds_sent()

    if not block:
        _store_snapshot()
        threading.Thread(target=lambda: streamer.close(), daemon=True,
                         name=f"assemblyai-close-{source}").start()
        return

    try:
        streamer.close()
    except Exception:
        pass
    _store_snapshot()


def restart_dead_assemblyai_stream(source, sample_rate):
    now = perf_counter()
    last_restart = st.session_state.get("assemblyai_last_restart_at")
    if last_restart is not None and now - last_restart < ASSEMBLYAI_RESTART_MIN_INTERVAL_S:
        return
    streamers = st.session_state.setdefault("assemblyai_streamers", {})
    streamer = streamers.pop(source, None)
    if streamer:
        log_event("assemblyai_stream_restart", source=source, last_error=streamer.error)
        _retire_assemblyai_streamer(source, streamer, block=False)
    start_assemblyai_stream(source, sample_rate)


def end_all_streams(autosave=True):
    dg_streamers = st.session_state.deepgram_streamers
    for source in list(dg_streamers):
        _retire_streamer(source, dg_streamers.pop(source), block=True)
    gl_streamers = st.session_state.get("gladia_streamers") or {}
    for source in list(gl_streamers):
        _retire_gladia_streamer(source, gl_streamers.pop(source), block=True)
    aai_streamers = st.session_state.get("assemblyai_streamers") or {}
    for source in list(aai_streamers):
        _retire_assemblyai_streamer(source, aai_streamers.pop(source), block=True)
    close_lesson_recorders()
    if autosave:
        autosave_lesson(force=True)


def handle_audio_chunk(payload):
    source = payload.get("source") or "student"
    if source not in SOURCE_LABELS:
        source = "student"
    pcm16_base64 = payload.get("pcm16_base64")
    sample_rate = payload.get("sample_rate") or 48000
    seq = payload.get("seq", 0)
    if not pcm16_base64:
        return
    try:
        chunk_bytes = base64.b64decode(pcm16_base64)
    except Exception as e:
        log_event("deepgram_chunk_decode_error", source=source, error=str(e))
        return

    session = live_runtime.get_active_session()
    if session and session.state == "recording":
        session.write_chunk(source, seq, chunk_bytes, sample_rate)
        live_runtime.get_provider_manager().dispatch_audio(source, chunk_bytes, sample_rate)


# ---------------------------------------------------------------------------
# Transcript assembly, timestamps, autosave
# ---------------------------------------------------------------------------
def collect_raw_deepgram_words():
    """All finalized Deepgram words so far: retired streams + live streams, sorted."""
    session = live_runtime.get_active_session()
    if st.session_state.get("lesson_loaded") or (
        session is not None and session.lesson_dir != st.session_state.get("lesson_dir")
    ):
        return list(st.session_state.get("lesson_words_deepgram", st.session_state.get("lesson_words", [])))
    words = live_runtime.get_provider_manager().collect_raw_words("deepgram")
    if not words:
        words = list(st.session_state.get("lesson_words_deepgram", []))
    if not words and st.session_state.get("lesson_words"):
        words = list(st.session_state.get("lesson_words", []))
    words.sort(key=lambda w: (w.get("start") or 0.0))
    return words


def collect_raw_gladia_words():
    """All finalized Gladia words so far: retired streams + live streams, sorted."""
    session = live_runtime.get_active_session()
    if st.session_state.get("lesson_loaded") or (
        session is not None and session.lesson_dir != st.session_state.get("lesson_dir")
    ):
        return list(st.session_state.get("lesson_words_gladia", []))
    words = live_runtime.get_provider_manager().collect_raw_words("gladia")
    if not words:
        words = list(st.session_state.get("lesson_words_gladia", []))
    words.sort(key=lambda w: (w.get("start") or 0.0))
    return words


def collect_raw_assemblyai_words():
    """All finalized AssemblyAI words so far: retired streams + live streams, sorted."""
    session = live_runtime.get_active_session()
    if st.session_state.get("lesson_loaded") or (
        session is not None and session.lesson_dir != st.session_state.get("lesson_dir")
    ):
        return list(st.session_state.get("lesson_words_assemblyai", []))
    words = live_runtime.get_provider_manager().collect_raw_words("assemblyai")
    if not words:
        words = list(st.session_state.get("lesson_words_assemblyai", []))
    words.sort(key=lambda w: (w.get("start") or 0.0))
    return words


def get_captured_audio_clock():
    """Current audio position in seconds, advancing continuously based on sample count."""
    if st.session_state.get("lesson_state") == "ended":
        return float("inf")
    session = live_runtime.get_active_session()
    if session:
        return session.get_audio_clock()
    recorders = st.session_state.get("lesson_recorders") or {}
    if recorders:
        return max((r.seconds_captured for r in recorders.values() if hasattr(r, "seconds_captured")), default=0.0)
    return 0.0


def collect_raw_transcript_snapshot():
    """Return detached ASR words and stable segment references for one lesson."""
    observed_ns = time.time_ns()
    lesson_dir = st.session_state.get("lesson_dir")
    session = live_runtime.get_active_session()
    local_capture = session and session.lesson_dir == lesson_dir and session.chrome is not None
    is_local_folder = False
    if local_capture:
        with session.lock:
            segments = session.chrome.snapshot()
            audio_clock = session.get_audio_clock()
            interim = session.chrome.interim() if session.state == "recording" else {}
        saved = {}
    else:
        is_local_folder = lesson_dir and lesson_library.read_lesson_meta(lesson_dir).get("transcription_engine") == chrome_stt.LOCAL
        saved = transcript_persistence.read_committed_revision(lesson_dir) if is_local_folder else {}
        segments = saved.get("segments", [])
        audio_clock = saved.get("audio_clock_s") or 0
        interim = {}
    if local_capture or is_local_folder:
        turns = chrome_stt.turns(segments)
        return {
            "raw_dg": [], "raw_gl": [], "raw_aai": [], "audio_clock": audio_clock,
            "consensus_words": [], "turns": turns, "interim": interim, "segments": segments,
            "revision": hashlib.sha256(json.dumps(segments, ensure_ascii=False).encode()).hexdigest(),
            "observed_ns": observed_ns, "source_variant": chrome_stt.LOCAL,
        }
    manager = live_runtime.get_provider_manager()
    with manager.lock:
        raw_dg = collect_raw_deepgram_words()
        raw_gl = collect_raw_gladia_words()
        raw_aai = collect_raw_assemblyai_words()
        recording = st.session_state.get("lesson_state") == "recording"
        interim = interim_by_source() if recording and (not session or session.lesson_dir == lesson_dir) else {}
    audio_clock = get_captured_audio_clock()
    if st.session_state.get("lesson_loaded"):
        consensus_words = list(st.session_state.get("lesson_words") or raw_dg)
    else:
        consensus_words = live_runtime.assemble_live_words(raw_dg, raw_gl, raw_aai, audio_clock)

    turns = group_turns(consensus_words or raw_dg)
    lesson_key = (lesson_dir, session.lesson_id if session and session.lesson_dir == lesson_dir else None)
    previous_key, previous = st.session_state.get("canonical_transcript_segments") or (None, [])
    if previous_key != lesson_key:
        previous = transcript_persistence.read_committed_revision(lesson_dir).get("segments", [])
    segments = transcript_persistence.assign_segment_ids(turns, previous)
    st.session_state.canonical_transcript_segments = (lesson_key, segments)
    for turn, segment in zip(turns, segments):
        turn["segment_id"] = segment["id"]
    revision = hashlib.sha256(json.dumps(turns, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "raw_dg": raw_dg, "raw_gl": raw_gl, "raw_aai": raw_aai,
        "audio_clock": audio_clock, "consensus_words": consensus_words,
        "turns": turns, "interim": interim, "segments": segments, "revision": revision,
        "observed_ns": observed_ns,
    }


def collect_lesson_words():
    """All finalized consensus words so far across active providers."""
    # When a saved lesson is loaded from disk, lesson_words contains loaded words
    if st.session_state.get("lesson_loaded") and st.session_state.get("lesson_words"):
        return list(st.session_state.lesson_words)

    dg_words = collect_raw_deepgram_words()
    gl_words = collect_raw_gladia_words()
    aai_words = collect_raw_assemblyai_words()
    return live_runtime.assemble_live_words(dg_words, gl_words, aai_words, get_captured_audio_clock())


def group_turns(words):
    """Group each speaker's words into timestamped turns.

    Grouped per microphone: both record at once, so a merged timeline
    interleaves simultaneous speech and breaking on speaker change shredded
    whole sentences into single words. See lesson_turns for the detail.
    """
    return lesson_turns.group_turns(
        words, TURN_GAP_SECONDS, TURN_MAX_SECONDS, TURN_HARD_GAP_SECONDS
    )


def interim_by_source():
    return live_runtime.get_provider_manager().get_interim_text()


def build_transcript_text(turns):
    lines = []
    for turn in turns:
        label = SOURCE_LABELS.get(turn["source"], str(turn["source"]).title())
        lines.append(f"[{_format_clock(turn['start'])}] {label}: {turn['text']}")
    return "\n\n".join(lines)


def lesson_transcript_path(lesson_dir):
    return os.path.join(lesson_dir, "transcript.txt")


def sync_transcript_to_obsidian(lesson_dir, text):
    try:
        meta = lesson_library.read_lesson_meta(lesson_dir)
        student = meta.get("student")
        recorded = meta.get("recorded")
        if not student or not recorded:
            return
        
        # parse recorded date and format as DD-MM-YYYY HH-MM
        try:
            dt = datetime.strptime(recorded, "%Y-%m-%d %H:%M")
            date_str = dt.strftime("%d-%m-%Y %H-%M")
        except ValueError:
            # Fallback if format doesn't match
            date_str = recorded.replace(":", "-")
            
        obsidian_dir = lesson_library.OBSIDIAN_STUDENTS_DIR
        student_dir = os.path.join(obsidian_dir, student)
        transcriptions_dir = os.path.join(student_dir, "transcriptions")
        os.makedirs(transcriptions_dir, exist_ok=True)
        
        filename = f"{date_str} {student}.md"
        filepath = os.path.join(transcriptions_dir, filename)

        # Content preservation & overwrite safety guards
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as ef:
                    existing_text = ef.read()
            except Exception:
                existing_text = ""
                
            if existing_text:
                existing_words = len(re.findall(r"\b\w+\b", existing_text))
                new_words = len(re.findall(r"\b\w+\b", text))
                
                existing_has_student = "Student:" in existing_text or "[Student]" in existing_text
                existing_has_teacher = "Teacher:" in existing_text or "[Teacher]" in existing_text
                new_has_student = "Student:" in text or "[Student]" in text
                new_has_teacher = "Teacher:" in text or "[Teacher]" in text

                is_incomplete = False
                reason = ""

                # 1. Shrunk content guard: if existing file has substantial content,
                # reject an overwrite that loses more than 25% of the words
                if existing_words >= 30 and new_words < existing_words * 0.75:
                    is_incomplete = True
                    reason = f"word_count_shrunk ({new_words} vs existing {existing_words})"

                # 2. Speaker loss guard: if existing transcript had both speakers,
                # reject an overwrite that completely dropped one speaker
                elif existing_has_student and existing_has_teacher and (not new_has_student or not new_has_teacher):
                    is_incomplete = True
                    missing = "Teacher" if not new_has_teacher else "Student"
                    reason = f"missing_speaker_{missing}"

                # 3. Empty content guard
                elif new_words < 10 and existing_words >= 20:
                    is_incomplete = True
                    reason = "new_content_empty"

                if is_incomplete:
                    log_event(
                        "obsidian_sync_overwrite_rejected",
                        filepath=filepath,
                        reason=reason,
                        existing_words=existing_words,
                        new_words=new_words,
                    )
                    # Never destroy the original! Save the incomplete version as a sidecar
                    stem, ext = os.path.splitext(filename)
                    stamp = datetime.now().strftime("%H%M%S")
                    sidecar_name = f"{stem} (partial {stamp}){ext}"
                    sidecar_path = os.path.join(transcriptions_dir, sidecar_name)
                    with open(sidecar_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    return

                # Even when overwrite is allowed (e.g. transcript is growing normally),
                # always preserve a backup of the existing file in .backups/
                try:
                    backup_dir = os.path.join(transcriptions_dir, ".backups")
                    os.makedirs(backup_dir, exist_ok=True)
                    backup_path = os.path.join(backup_dir, f"{filename}.bak")
                    if existing_text != text:
                        with open(backup_path, "w", encoding="utf-8") as bf:
                            bf.write(existing_text)
                except Exception as be:
                    log_event("obsidian_backup_error", error=str(be))
        
        transcript_persistence.atomic_write_text(filepath, text)
    except Exception as e:
        log_event("obsidian_sync_error", lesson_dir=lesson_dir, error=str(e))
        return False
    return True


def autosave_lesson(force=False, snapshot=None):
    lesson_dir = st.session_state.get("lesson_dir")
    if not lesson_dir:
        return
    now = perf_counter()
    last = st.session_state.get("autosave_last_at")
    if not force and last is not None and now - last < AUTOSAVE_INTERVAL_S:
        return
    session = live_runtime.get_active_session()
    if session and session.lesson_dir != lesson_dir:
        return
    snapshot = snapshot or collect_raw_transcript_snapshot()
    local = snapshot.get("source_variant") == chrome_stt.LOCAL
    if not local and not snapshot["consensus_words"] and not snapshot["raw_dg"]:
        return

    try:
        result = {"snapshot": transcript_persistence.read_committed_revision(lesson_dir), "skipped": False} if local else transcript_persistence.publish_transcript_snapshot(
            lesson_dir, raw_dg=snapshot["raw_dg"], consensus_words=snapshot["consensus_words"],
            raw_gl=snapshot["raw_gl"], raw_aai=snapshot["raw_aai"],
            transcript_text=transcript_persistence.format_transcript(snapshot["turns"]),
            lesson_id=session.lesson_id if session else "",
            segments=snapshot.get("segments", []), audio_clock_s=snapshot.get("audio_clock"),
            observed_ns=snapshot.get("observed_ns"),
        )
        if result["skipped"] or not result["snapshot"]:
            return
        st.session_state.autosave_last_at = now
        st.session_state.autosave_last_clock = datetime.now().strftime("%H:%M:%S")
        st.session_state.transcript_save_error = ""
    except Exception as exc:
        st.session_state.transcript_save_error = "Canonical transcript save failed."
        log_event("autosave_error", error_type=type(exc).__name__, lesson_dir=lesson_dir)
        return

    try:
        transcript_persistence.export_canonical_files(lesson_dir, result["snapshot"], sync=sync_transcript_to_obsidian)
        feedback = st.session_state.get("live_feedback") or {}
        if feedback:
            transcript_persistence.atomic_write_json(os.path.join(lesson_dir, "live_feedback.json"), {
                "version": 2, "feedback": feedback, "windows": st.session_state.get("live_feedback_windows") or [],
            })
        refined = st.session_state.get("deepseek_utterances") or {}
        if refined:
            transcript_persistence.atomic_write_json(os.path.join(lesson_dir, "deepseek_utterances.json"), {
                "version": 1, "utterances": refined,
            })
            refined_turns = [dict(turn, text=refined.get(
                make_utterance_key(turn["source"], turn["start"], turn["end"], turn["text"]), turn["text"]
            )) for turn in snapshot["turns"]]
            transcript_persistence.atomic_write_text(
                os.path.join(lesson_dir, "transcript_refined.txt"),
                f"Variant: legacy DeepSeek refinement\nSource canonical revision: {result['revision']}\n\n"
                + transcript_persistence.format_transcript(refined_turns),
            )
    except Exception as exc:
        st.session_state.transcript_save_error = "Transcript saved. An export failed."
        log_event("transcript_export_error", error_type=type(exc).__name__, lesson_dir=lesson_dir)


def ensure_lesson_dir(reason):
    """The open lesson's folder, creating a recovery one if it went missing.

    A Streamlit session recycled mid-lesson comes back with lesson_dir unset
    while audio is still arriving. That audio is real and unrepeatable, so it
    gets a folder rather than being dropped.
    """
    lesson_dir = st.session_state.get("lesson_dir")
    if lesson_dir:
        return lesson_dir
    active_session = live_runtime.get_active_session()
    if active_session and active_session.lesson_dir and os.path.isdir(active_session.lesson_dir):
        st.session_state.lesson_dir = active_session.lesson_dir
        return active_session.lesson_dir
    lesson_dir = os.path.join(
        AUDIO_DIR, f"recovered_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    st.session_state.lesson_dir = lesson_dir
    log_event("lesson_dir_recovered", lesson_dir=lesson_dir, reason=reason)
    return lesson_dir


# ---------------------------------------------------------------------------
# Continuous recording
#
# Kept deliberately independent of the Deepgram streamers: a socket that drops,
# restarts, or never connects must not cost the lesson its recording. The only
# thing that stops a recorder is the lesson ending.
# ---------------------------------------------------------------------------
def record_audio_chunk(source, chunk_bytes, sample_rate):
    """Tee the incoming PCM to this microphone's file on disk."""
    recorders = st.session_state.lesson_recorders
    recorder = recorders.get(source)
    if recorder is None:
        lesson_dir = ensure_lesson_dir("audio_chunk")
        try:
            recorder = lesson_audio.TrackRecorder(
                lesson_dir, source, sample_rate, on_event=log_event
            )
        except Exception as e:
            log_event("lesson_recorder_start_error", source=source, error=str(e))
            return
        recorders[source] = recorder
    recorder.write(chunk_bytes)


def close_lesson_recorders():
    recorders = st.session_state.get("lesson_recorders") or {}
    for source in list(recorders):
        try:
            recorders.pop(source).close()
        except Exception as e:
            log_event("lesson_recorder_close_error", source=source, error=str(e))


def lesson_recording_status():
    """(seconds, megabytes) captured so far, for the status bar."""
    session = live_runtime.get_active_session()
    if session and session.tracks:
        seconds = session.get_audio_clock()
        megabytes = sum(
            os.path.getsize(t.recorder.path) for t in session.tracks.values() if os.path.exists(t.recorder.path)
        ) / (1024.0 * 1024.0)
        return seconds, megabytes
    recorders = st.session_state.get("lesson_recorders") or {}
    if not recorders:
        return None
    seconds = max((r.seconds_captured for r in recorders.values()), default=0.0)
    megabytes = sum(
        os.path.getsize(r.path) for r in recorders.values() if os.path.exists(r.path)
    ) / (1024.0 * 1024.0)
    return seconds, megabytes


def save_lesson_audio(audio_payload, lesson_dir=None):
    """Write the whole-lesson compressed audio delivered by the recorder.

    This is the only moment the browser ever hands the recording over, so it is
    never dropped for want of somewhere to put it. A Streamlit session that was
    recycled mid-lesson comes back with lesson_dir unset; the audio is still
    real, so it goes to a recovery folder instead of being discarded.
    """
    if not isinstance(audio_payload, dict) or not audio_payload:
        return []
    lesson_dir = lesson_dir or ensure_lesson_dir("lesson_ended_audio")
    saved = []
    os.makedirs(lesson_dir, exist_ok=True)
    for source, entry in audio_payload.items():
        if source not in SOURCE_LABELS or not isinstance(entry, dict):
            continue
        b64 = entry.get("b64")
        if not b64:
            continue
        mime = (entry.get("mime") or "audio/webm").split(";")[0].strip().lower()
        ext = MIME_EXTENSIONS.get(mime, ".webm")
        path = os.path.join(lesson_dir, f"{source}{ext}")
        try:
            transcript_persistence.atomic_write_bytes(path, base64.b64decode(b64, validate=True))
            saved.append(path)
            log_event("lesson_audio_saved", path=path, bytes=os.path.getsize(path))
        except Exception as e:
            log_event("lesson_audio_save_error", source=source, error=str(e))
    return saved


def new_lesson_dir(student=None):
    """A fresh folder for a lesson, named for the student and the date.

    The folder name is for browsing; lesson.json inside it is what the app
    reads back, so renaming a folder never loses whose lesson it was. With no
    student chosen the old lesson_<stamp> naming still applies — picking a name
    is a convenience, never a precondition for recording.
    """
    os.makedirs(AUDIO_DIR, exist_ok=True)
    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    slug = lesson_library.slugify_student(student)
    base = f"{slug}_{stamp}" if slug else f"lesson_{stamp}"
    lesson_dir = os.path.join(AUDIO_DIR, base)
    suffix = 1
    while os.path.exists(lesson_dir):
        lesson_dir = os.path.join(AUDIO_DIR, f"{base}_{suffix}")
        suffix += 1
    os.makedirs(lesson_dir, exist_ok=True)
    try:
        lesson_library.write_lesson_meta(
            lesson_dir,
            student=lesson_library.clean_student_name(student),
            recorded=now.strftime("%Y-%m-%d %H:%M"),
        )
    except Exception as e:
        log_event("lesson_meta_write_error", lesson_dir=lesson_dir, error=str(e))
    return lesson_dir


def list_lesson_audio():
    """Student audio from every lesson folder (newest first), then legacy files.

    Error analysis runs on the student file only, so teacher files stay on
    disk but are not offered for upload. Any folder under audio/ counts as a
    lesson, not only the recorder's lesson_* ones: a lesson recorded elsewhere
    is dropped in under whatever name it arrived with.
    """
    if not os.path.isdir(AUDIO_DIR):
        return []
    active = live_runtime.get_active_session()
    active_dir = os.path.realpath(active.lesson_dir) if active else None
    lesson_files = [
        entry["tracks"]["student"]
        for entry in lesson_library.list_lessons(AUDIO_DIR)
        if entry["tracks"].get("student") and os.path.realpath(entry["dir"]) != active_dir
    ]
    legacy_files = []
    for name in os.listdir(AUDIO_DIR):
        path = os.path.join(AUDIO_DIR, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in LEGACY_AUDIO_EXTS:
            legacy_files.append(path)
    legacy_files.sort(key=os.path.getmtime, reverse=True)
    return lesson_files + legacy_files


def lesson_dir_for_audio(audio_path):
    """The lesson folder an audio file belongs to, or None for a loose file."""
    if not audio_path:
        return None
    parent = os.path.dirname(os.path.abspath(audio_path))
    if parent == os.path.abspath(AUDIO_DIR):
        return None
    return os.path.dirname(audio_path)


# ---------------------------------------------------------------------------
# Replicate (post-lesson accurate STUDENT transcript for error analysis)
#
# Only the student file is sent. It is a single speaker, so no diarization —
# plain Whisper large-v3, the most accurate open transcription model on
# Replicate. Per-segment probabilities are kept and shown so uncertain
# transcription is never mistaken for a student error.
# ---------------------------------------------------------------------------
REPLICATE_WHISPER_MODEL = (
    "openai/whisper:8099696689d249cf8b122d833c36ac3f75505c666a395ca40ef26f68e7d3d16e"
)


def _extract_replicate_segments(output):
    if isinstance(output, dict):
        segments = output.get("segments")
        if isinstance(segments, list):
            return segments
    elif isinstance(output, list):
        return output
    return []


def _segment_probability(seg):
    """Whisper reports avg_logprob per segment; exp() maps it to ~probability."""
    for key in ("confidence", "probability"):
        value = seg.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    avg_logprob = seg.get("avg_logprob")
    if isinstance(avg_logprob, (int, float)):
        return math.exp(avg_logprob)
    return None


def build_student_transcript(output):
    """Timestamped single-speaker transcript, confidence on every segment.

    This is one ASR viewpoint for downstream LLM synthesis, so probabilities
    are included everywhere — no thresholding or flagging here.
    """
    lines = []
    probabilities = []
    for seg in _extract_replicate_segments(output):
        if not isinstance(seg, dict):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        stamp = _format_clock(seg.get("start", 0.0))
        prob = _segment_probability(seg)
        if prob is None:
            lines.append(f"[{stamp}] {text}")
            continue
        probabilities.append(prob)
        lines.append(f"[{stamp}] (confidence {prob:.2f}) {text}")
    if not lines:
        return ""
    header = [
        "Student transcript — Replicate openai/whisper large-v3 (single speaker)",
        "Confidence values are ASR certainty (exp of segment avg_logprob), not language correctness.",
    ]
    if probabilities:
        header.append(
            f"Segments: {len(probabilities)} — average confidence {sum(probabilities) / len(probabilities):.2f}"
        )
    return "\n".join(header) + "\n\n" + "\n\n".join(lines)


def run_replicate_transcription(audio_path):
    replicate_token = os.environ.get("REPLICATE_API_TOKEN")
    if not replicate_token:
        raise RuntimeError("REPLICATE_API_TOKEN not set. Add it to the environment and retry.")
    log_event("replicate_call_attempt", model_id=REPLICATE_WHISPER_MODEL, audio_path=audio_path)
    # Whisper large-v3 on a whole lesson can run for many minutes; the SDK's
    # default read timeout is far shorter, so pin it to REPLICATE_TIMEOUT_S.
    # A short connect timeout still fails fast on a dead network.
    client_kwargs = {"api_token": replicate_token}
    if httpx is not None:
        client_kwargs["timeout"] = httpx.Timeout(REPLICATE_TIMEOUT_S, connect=10.0)
    client = replicate.Client(**client_kwargs)
    try:
        with open(audio_path, "rb") as f:
            output = client.run(
                REPLICATE_WHISPER_MODEL,
                input={
                    # This pinned version runs Whisper large-v3 (its only model).
                    "audio": f,
                    "language": "en",
                    "transcription": "plain text",
                    # Reduces Whisper's repetition/hallucination loops on
                    # silence-heavy single-mic audio — fewer false errors.
                    "condition_on_previous_text": False,
                },
            )
    except Exception as e:
        message = str(e)
        log_event("replicate_call_error", error=message, error_type=type(e).__name__)
        if "Invalid token" in message or "status: 401" in message:
            raise RuntimeError(
                "Replicate authentication failed. Set a valid REPLICATE_API_TOKEN."
            ) from e
        raise RuntimeError(f"Replicate transcription failed: {message}") from e
    transcript = build_student_transcript(output)
    if not transcript:
        raise RuntimeError("Replicate returned no usable segments.")
    log_event("replicate_success", segments_count=len(_extract_replicate_segments(output)))
    return output, transcript


# ---------------------------------------------------------------------------
# Deepgram pre-recorded (transcribing a lesson that was never streamed live)
#
# A lesson recorded elsewhere, or one whose live socket dropped, has audio but
# no words.json. The batch API runs the same nova-3 model over the saved files
# and writes exactly the words.json/transcript.txt the live path writes, so
# from here on a loaded lesson is indistinguishable from a recorded one: same
# transcript pane, same confidence viewpoint, same synthesis bundle.
#
# Both microphones are sent, unlike the Whisper pass — speaker separation comes
# from the files themselves, so the teacher side survives.
# ---------------------------------------------------------------------------
DEEPGRAM_PRERECORDED_URL = "https://api.deepgram.com/v1/listen"
DEEPGRAM_PRERECORDED_TIMEOUT_S = int(
    os.environ.get("DEEPGRAM_PRERECORDED_TIMEOUT_S", "1800")
)
AUDIO_MIME_TYPES = {ext: mime for mime, ext in MIME_EXTENSIONS.items()}


def deepgram_prerecorded_params():
    """The live socket's recognition settings, minus the streaming-only ones."""
    params = [
        ("model", DEEPGRAM_DEFAULT_MODEL),
        ("language", DEEPGRAM_DEFAULT_LANGUAGE),
        ("punctuate", "true"),
        ("smart_format", str(DEEPGRAM_SMART_FORMAT).lower()),
    ]
    params.extend(("keyterm", term) for term in DEEPGRAM_KEYTERMS)
    return params


def run_deepgram_prerecorded(audio_path, source):
    """POST one microphone's file to Deepgram; return (raw_reply, words)."""
    api_key = os.environ.get("DEEPGRAM_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY not set. Add it to the environment and retry.")
    ext = os.path.splitext(audio_path)[1].lower()
    content_type = AUDIO_MIME_TYPES.get(ext, "application/octet-stream")
    log_event(
        "deepgram_prerecorded_attempt",
        audio_path=audio_path,
        source=source,
        bytes=os.path.getsize(audio_path),
        model=DEEPGRAM_DEFAULT_MODEL,
    )
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    try:
        if httpx is not None:
            response = httpx.post(
                DEEPGRAM_PRERECORDED_URL,
                params=deepgram_prerecorded_params(),
                headers={"Authorization": f"Token {api_key}", "Content-Type": content_type},
                content=audio_bytes,
                timeout=httpx.Timeout(DEEPGRAM_PRERECORDED_TIMEOUT_S, connect=10.0),
            )
            status_code = response.status_code
            response_text = response.text
            payload = response.json() if status_code == 200 else {}
        else:
            query = urllib.parse.urlencode(deepgram_prerecorded_params())
            req = urllib.request.Request(
                f"{DEEPGRAM_PRERECORDED_URL}?{query}",
                data=audio_bytes,
                headers={"Authorization": f"Token {api_key}", "Content-Type": content_type},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=DEEPGRAM_PRERECORDED_TIMEOUT_S) as resp:
                status_code = resp.status
                response_text = resp.read().decode("utf-8")
                payload = json.loads(response_text) if status_code == 200 else {}
    except Exception as e:
        log_event("deepgram_prerecorded_error", source=source, error=str(e))
        raise RuntimeError(f"Deepgram request failed for the {source} track: {e}") from e
    if status_code == 401:
        raise RuntimeError("Deepgram authentication failed. Set a valid DEEPGRAM_API_KEY.")
    if status_code >= 400:
        detail = response_text[:300]
        log_event(
            "deepgram_prerecorded_http_error",
            source=source, status=status_code, detail=detail,
        )
        raise RuntimeError(
            f"Deepgram returned {status_code} for the {source} track: {detail}"
        )
    words = lesson_library.words_from_prerecorded(payload, source)
    log_event("deepgram_prerecorded_success", source=source, words=len(words))
    return payload, words


def write_prerecorded_lesson(lesson_dir, words, raw_by_source):
    """Keep batch output separate from the canonical recording."""
    os.makedirs(lesson_dir, exist_ok=True)
    revision = uuid.uuid4().hex
    payload = {"version": 2, "variant": "deepgram_batch", "revision": revision, "words": words}
    text = f"Variant: Deepgram batch\nRevision: {revision}\n\n" + transcript_persistence.format_transcript(group_turns(words))
    transcript_persistence.atomic_write_json(os.path.join(lesson_dir, "words_batch.json"), payload)
    transcript_persistence.atomic_write_text(os.path.join(lesson_dir, "transcript_batch.txt"), text)
    # Older consumers expect these names on an uploaded lesson with no
    # transcript. Preserve existing canonical/legacy files on a re-run.
    for name, write, value in (
        ("words.json", transcript_persistence.atomic_write_json, payload),
        ("transcript.txt", transcript_persistence.atomic_write_text, text),
    ):
        path = os.path.join(lesson_dir, name)
        if not os.path.exists(path):
            write(path, value)
    for source, raw in raw_by_source.items():
        transcript_persistence.atomic_write_json(os.path.join(lesson_dir, f"{source}.batch.deepgram.json"), raw)
    return revision


def run_gladia_prerecorded(audio_path, source):
    """POST one microphone's file to Gladia; return words."""
    api_key = os.environ.get("GLADIA_API_KEY")
    if not api_key:
        raise RuntimeError("GLADIA_API_KEY not set.")
    headers = {"x-gladia-key": api_key}
    
    ext = os.path.splitext(audio_path)[1].lower()
    content_type = AUDIO_MIME_TYPES.get(ext, "audio/wav")
    with open(audio_path, "rb") as f:
        files = {"audio": (os.path.basename(audio_path), f, content_type)}
        response = httpx.post("https://api.gladia.io/v2/upload", headers=headers, files=files, timeout=120.0)
    response.raise_for_status()
    audio_url = response.json()["audio_url"]
    
    payload = {
        "audio_url": audio_url,
        "diarization": False,
        "language_config": {"languages": ["en"]},
    }
    response = httpx.post("https://api.gladia.io/v2/transcription", headers=headers, json=payload, timeout=60.0)
    response.raise_for_status()
    result_url = response.json()["result_url"]
    
    import time
    while True:
        res = httpx.get(result_url, headers=headers, timeout=60.0)
        res.raise_for_status()
        data = res.json()
        if data.get("status") == "done":
            break
        if data.get("status") == "error":
            raise RuntimeError(f"Gladia failed: {data}")
        time.sleep(2.0)
        
    words = []
    if "result" in data and "transcription" in data["result"]:
        for utt in data["result"]["transcription"].get("utterances", []):
            for w in utt.get("words", []):
                words.append({
                    "word": w["word"],
                    "start": w["start"],
                    "end": w["end"],
                    "confidence": w.get("confidence", 1.0),
                    "source": source
                })
    return words


def run_assemblyai_prerecorded(audio_path, source):
    """POST one microphone's file to AssemblyAI; return words."""
    api_key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY not set.")
    headers = {"authorization": api_key}
    
    with open(audio_path, "rb") as f:
        response = httpx.post("https://api.assemblyai.com/v2/upload", headers=headers, content=f.read(), timeout=120.0)
    response.raise_for_status()
    upload_url = response.json()["upload_url"]
    
    response = httpx.post("https://api.assemblyai.com/v2/transcript", headers=headers, json={"audio_url": upload_url, "language_code": "en"}, timeout=60.0)
    response.raise_for_status()
    transcript_id = response.json()["id"]
    
    poll_url = f"https://api.assemblyai.com/v2/transcript/{transcript_id}"
    import time
    while True:
        res = httpx.get(poll_url, headers=headers, timeout=60.0)
        res.raise_for_status()
        data = res.json()
        if data["status"] == "completed":
            break
        if data["status"] == "error":
            raise RuntimeError(f"AssemblyAI failed: {data.get('error')}")
        time.sleep(2.0)
        
    words = []
    for w in data.get("words", []):
        words.append({
            "word": w["text"],
            "start": w["start"] / 1000.0,
            "end": w["end"] / 1000.0,
            "confidence": w.get("confidence", 1.0),
            "source": source
        })
    return words


def run_deepgram_batch_job(lesson_dir, tracks, cancelled=None):
    """Background job body; returns a plain dict for the polling loop.

    Runs off the script thread, so it touches no session_state — the poller
    reopens the lesson from the files written here.
    """
    try:
        words_by_source = {}
        raw_by_source = {}
        for source in ("student", "teacher"):
            if cancelled and cancelled.is_set():
                return {"ok": False, "error": "Cancelled"}
            path = tracks.get(source)
            if not path or not os.path.exists(path):
                continue
            payload, words = run_deepgram_prerecorded(path, source)
            words_by_source[source] = words
            raw_by_source[source] = payload
        if not words_by_source:
            return {"ok": False, "lesson_dir": lesson_dir,
                    "error": "No audio tracks found for this lesson."}
        words = lesson_library.merge_words(*words_by_source.values())
        if not words:
            return {"ok": False, "lesson_dir": lesson_dir,
                    "error": "Deepgram returned no words for this lesson's audio."}
        if cancelled and cancelled.is_set():
            return {"ok": False, "error": "Cancelled"}
        revision = write_prerecorded_lesson(lesson_dir, words, raw_by_source)
        return {
            "ok": True,
            "lesson_dir": lesson_dir, "words": words, "revision": revision,
            "counts": {source: len(w) for source, w in words_by_source.items()},
        }
    except Exception as e:
        return {"ok": False, "lesson_dir": lesson_dir, "error": str(e)}


def _update_job_status(lesson_dir, msg, job_id=None):
    try:
        name = f"status-{job_id}.txt" if job_id else "status.txt"
        transcript_persistence.atomic_write_text(os.path.join(lesson_dir, name), msg)
    except OSError:
        pass


def run_full_pipeline_job(lesson_dir, tracks, cancelled=None, job_id=None):
    try:
        def status(message):
            _update_job_status(lesson_dir, message, job_id)

        status("Step 1/5: Running Deepgram batch transcription…")
        dg_res = run_deepgram_batch_job(lesson_dir, tracks, cancelled)
        if not dg_res.get("ok"):
            return {"ok": False, "error": dg_res.get("error")}

        dg_words = dg_res["words"]
        gl_words = []
        aai_words = []
        for source in ("student", "teacher"):
            path = tracks.get(source)
            if not path or not os.path.exists(path):
                continue
            for index, name, worker, words in (
                (2, "Gladia", run_gladia_prerecorded, gl_words),
                (3, "AssemblyAI", run_assemblyai_prerecorded, aai_words),
            ):
                if cancelled and cancelled.is_set():
                    return {"ok": False, "error": "Cancelled"}
                status(f"Step {index}/5: Running {name} batch transcription for {source}…")
                try:
                    words.extend(worker(path, source))
                except Exception as exc:
                    log_event("pipeline_provider_error", provider=name, error_type=type(exc).__name__)

        status("Step 4/5: Generating multi-provider consensus…")
        consensus = build_consensus_words(
            dg_words=dg_words, gl_words=gl_words, aai_words=aai_words, source="student",
            gladia_active=bool(gl_words), assemblyai_active=bool(aai_words),
            audio_clock=max((w.get("end", 0.0) for w in dg_words), default=0.0) + 10,
        )
        revision = job_id or uuid.uuid4().hex
        metadata = {"version": 2, "variant": "full_pipeline", "revision": revision, "batch_revision": dg_res["revision"]}
        views = {"deepgram_live": dg_words, "gladia_live": gl_words, "assemblyai_live": aai_words, "live_consensus": consensus}
        transcript_persistence.atomic_write_json(os.path.join(lesson_dir, "words_full_pipeline.json"), {
            **metadata, "words": consensus, "viewpoints": views,
        })
        transcript_persistence.atomic_write_text(os.path.join(lesson_dir, "transcript_full_pipeline.txt"),
            f"Variant: Full pipeline consensus\nRevision: {revision}\n\n" + transcript_persistence.format_transcript(group_turns(consensus)))
        selected = tracks.get("student") or tracks.get("teacher")
        if selected:
            if cancelled and cancelled.is_set():
                return {"ok": False, "error": "Cancelled"}
            status("Step 5/5: Running DeepSeek synthesis…")
            result = run_deepseek_job(lesson_dir, selected, views=views, source_revision=revision, cancelled=cancelled)
            if not result.get("ok"):
                return {"ok": False, "error": result.get("error") or "DeepSeek failed"}
        status("Complete.")
        return {"ok": True, "lesson_dir": lesson_dir, "audio_path": selected, "revision": revision}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# LLM synthesis viewpoints
#
# The live Deepgram transcript and the post-lesson Whisper transcript are
# independent ASR viewpoints on the same lesson. They are exported with full
# confidence data (word-level for Deepgram, segment-level for Whisper) so an
# external LLM can compare them and reconstruct what the student really said.
# ---------------------------------------------------------------------------
def load_lesson_words(lesson_dir):
    return resolve_lesson_words(lesson_dir)


def build_deepgram_confidence_transcript(words):
    """Deepgram viewpoint as text: turns with per-word confidence inline."""
    turns = group_turns(words)
    if not turns:
        return ""
    lines = [
        "Live lesson transcript — Deepgram nova-3 streaming (word-level confidence)",
        "Speakers come from separate microphones. Confidence values are ASR certainty, not language correctness.",
        "Format: word(confidence)",
    ]
    body = []
    for turn in turns:
        label = SOURCE_LABELS.get(turn["source"], str(turn["source"]).title())
        rendered = []
        for word in turn["words"]:
            conf = word.get("confidence")
            if isinstance(conf, (int, float)):
                rendered.append(f"{word['word']}({conf:.2f})")
            else:
                rendered.append(str(word["word"]))
        body.append(f"[{_format_clock(turn['start'])}] {label}: {' '.join(rendered)}")
    return "\n".join(lines) + "\n\n" + "\n\n".join(body)


def build_synthesis_bundle(lesson_dir, audio_path, views=None):
    """One JSON with every available ASR viewpoint, ready to hand to an LLM."""
    viewpoints = []
    captured = transcript_persistence.load_committed_transcript_snapshot(lesson_dir) if lesson_dir else {}
    provided = views is not None
    views = views or {}
    dg_words = views.get("deepgram_live", []) if provided else captured.get("words", [])
    if dg_words:
        viewpoints.append({
            "id": "deepgram_live",
            "service": "Deepgram nova-3 (live streaming)",
            "granularity": "word",
            "speakers": "student and teacher, separated by microphone",
            "turns": [
                {
                    "speaker": SOURCE_LABELS.get(turn["source"], str(turn["source"])),
                    "start": turn["start"],
                    "end": turn["end"],
                    "text": turn["text"],
                    "words": [
                        {
                            "word": w["word"],
                            "start": w.get("start"),
                            "end": w.get("end"),
                            "confidence": w.get("confidence"),
                        }
                        for w in turn["words"]
                    ],
                }
                for turn in group_turns(dg_words)
            ],
        })

    # 2. Raw Gladia viewpoint (words_gladia.json)
    if lesson_dir:
        gl_words = views.get("gladia_live", []) if provided else captured.get("words_gladia", [])
        if gl_words:
            try:
                if gl_words:
                    viewpoints.append({
                        "id": "gladia_live",
                        "service": "Gladia solaria-1 (live streaming)",
                        "granularity": "word",
                        "speakers": "student and teacher, separated by microphone",
                        "turns": [
                            {
                                "speaker": SOURCE_LABELS.get(turn["source"], str(turn["source"])),
                                "start": turn["start"],
                                "end": turn["end"],
                                "text": turn["text"],
                                "words": [
                                    {
                                        "word": w["word"],
                                        "start": w.get("start"),
                                        "end": w.get("end"),
                                        "confidence": w.get("confidence"),
                                    }
                                    for w in turn["words"]
                                ],
                            }
                            for turn in group_turns(gl_words)
                        ],
                    })
            except Exception:
                pass

    # 3. Raw AssemblyAI viewpoint (words_assemblyai.json)
    if lesson_dir:
        aai_words = views.get("assemblyai_live", []) if provided else captured.get("words_assemblyai", [])
        if aai_words:
            try:
                if aai_words:
                    viewpoints.append({
                        "id": "assemblyai_live",
                        "service": "AssemblyAI universal-3-5-pro (live streaming)",
                        "granularity": "word",
                        "speakers": "student and teacher, separated by microphone",
                        "turns": [
                            {
                                "speaker": SOURCE_LABELS.get(turn["source"], str(turn["source"])),
                                "start": turn["start"],
                                "end": turn["end"],
                                "text": turn["text"],
                                "words": [
                                    {
                                        "word": w["word"],
                                        "start": w.get("start"),
                                        "end": w.get("end"),
                                        "confidence": w.get("confidence"),
                                    }
                                    for w in turn["words"]
                                ],
                            }
                            for turn in group_turns(aai_words)
                        ],
                    })
            except Exception:
                pass

    # 4. Derived Live Consensus viewpoint (words_consensus.json)
    if lesson_dir:
        con_words = views.get("live_consensus", []) if provided else captured.get("words_consensus", [])
        if con_words:
            try:
                if con_words:
                    viewpoints.append({
                        "id": "live_consensus",
                        "service": "Multi-provider live consensus reconciliation",
                        "granularity": "word",
                        "speakers": "student and teacher, separated by microphone",
                        "turns": [
                            {
                                "speaker": SOURCE_LABELS.get(turn["source"], str(turn["source"])),
                                "start": turn["start"],
                                "end": turn["end"],
                                "text": turn["text"],
                                "words": [
                                    {
                                        "word": w["word"],
                                        "start": w.get("start"),
                                        "end": w.get("end"),
                                        "status": w.get("status"),
                                        "evidence": w.get("evidence"),
                                    }
                                    for w in turn["words"]
                                ],
                            }
                            for turn in group_turns(con_words)
                        ],
                    })
            except Exception:
                pass

    # 4. Replicate Whisper viewpoint
    replicate_output = None
    if audio_path and os.path.exists(replicate_json_path(audio_path)):
        try:
            with open(replicate_json_path(audio_path), "r", encoding="utf-8") as f:
                replicate_output = json.load(f)
        except Exception:
            replicate_output = None
    if replicate_output is not None:
        segments = []
        for seg in _extract_replicate_segments(replicate_output):
            if not isinstance(seg, dict):
                continue
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            segments.append({
                "start": seg.get("start"),
                "end": seg.get("end"),
                "text": text,
                "probability": _segment_probability(seg),
                "avg_logprob": seg.get("avg_logprob"),
                "no_speech_prob": seg.get("no_speech_prob"),
                "compression_ratio": seg.get("compression_ratio"),
            })
        viewpoints.append({
            "id": "whisper_large_v3",
            "service": "Replicate openai/whisper large-v3 (post-lesson)",
            "granularity": "segment",
            "speakers": "student only (student microphone file)",
            "segments": segments,
        })
    if not viewpoints:
        return None
    return {
        "lesson": os.path.basename(lesson_dir) if lesson_dir else None,
        "generated": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Independent ASR viewpoints on the same ESL lesson. Compare them to "
            "reconstruct what the student actually said before doing error analysis. "
            "Confidence/probability values are ASR certainty, not language correctness."
        ),
        "viewpoints": viewpoints,
    }


def build_bundle_text(bundle, deepgram_text, whisper_text):
    """Plain-text rendering of the combined bundle: a header plus each ASR
    viewpoint in its human-readable, confidence-annotated form. The pieces are
    the same renderers shown/downloaded individually, joined into one file."""
    header = [
        f"Combined ASR bundle — lesson {bundle.get('lesson') or '(unknown)'}",
        f"Generated: {bundle.get('generated', '')}",
        (bundle.get("purpose") or "").strip(),
    ]
    sections = [line for line in header if line]
    if deepgram_text:
        sections.append("=" * 70 + "\n" + deepgram_text)
    if whisper_text:
        sections.append("=" * 70 + "\n" + whisper_text)
    return "\n\n".join(sections) + "\n"


def replicate_transcript_path(audio_path):
    return f"{os.path.splitext(audio_path)[0]}.replicate.txt"


def replicate_json_path(audio_path):
    return f"{os.path.splitext(audio_path)[0]}.replicate.json"


def run_replicate_job(audio_path):
    """Background job body; returns a plain dict for the polling loop."""
    try:
        output, transcript = run_replicate_transcription(audio_path)
        transcript_persistence.atomic_write_json(replicate_json_path(audio_path), output, indent=2, default=str)
        transcript_persistence.atomic_write_text(replicate_transcript_path(audio_path), transcript + "\n")
        return {"ok": True, "audio_path": audio_path, "transcript": transcript}
    except Exception as e:
        return {"ok": False, "audio_path": audio_path, "error": str(e)}


# ---------------------------------------------------------------------------
# DeepSeek synthesis (reconcile the ASR viewpoints into one best transcript)
#
# The synthesis bundle (Deepgram word-level for both mics, Whisper
# segment-level for the student) is handed to DeepSeek, which weighs the
# viewpoints and reconstructs the single most likely verbatim transcript.
# Student turns are reconciled across both viewpoints; teacher turns exist
# only in Deepgram. Genuine student language errors are preserved on purpose —
# this transcript feeds error analysis, so the model resolves ASR uncertainty
# WITHOUT correcting the student's English.
# ---------------------------------------------------------------------------
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
# Full-lesson synthesis needs room for both reasoning and the transcript.
_DEEPSEEK_DEFAULT_MAX_TOKENS = "64000" if DEEPSEEK_MODEL == "deepseek-v4-pro" or "reasoner" in DEEPSEEK_MODEL else "8000"
DEEPSEEK_MAX_TOKENS = int(os.environ.get("DEEPSEEK_MAX_TOKENS", _DEEPSEEK_DEFAULT_MAX_TOKENS))

DEEPSEEK_SYSTEM_PROMPT = (
    "You reconstruct the single most accurate verbatim transcript of a recorded "
    "one-to-one ESL lesson between a Teacher and a Student.\n\n"
    "You are given independent automatic-speech-recognition (ASR) viewpoints of "
    "the same lesson as JSON:\n"
    "- 'deepgram_live': word-level, with a confidence per word, covering BOTH "
    "speakers (each on a separate microphone, so speaker labels are reliable).\n"
    "- 'gladia_live' (may be absent): word-level, with a confidence per word, "
    "covering BOTH speakers.\n"
    "- 'assemblyai_live' (may be absent): word-level, with a confidence per word, "
    "covering BOTH speakers.\n"
    "- 'live_consensus' (may be absent): deterministic real-time reconciliation "
    "between Deepgram and Gladia. Spans marked 'consensus' indicate both engines agreed "
    "on the word. Spans marked 'uncertain' indicate engine disagreement or disputed "
    "insertions/deletions and should NOT be treated as ground truth.\n\n"
    "Your job: merge these into one chronological transcript of what was really "
    "said. Where the viewpoints disagree on words, choose the reading best supported "
    "by the evidence (engine agreement, higher confidence/probability, acoustic plausibility). "
    "For teacher words, use 'deepgram_live' and 'gladia_live' to transcribe faithfully.\n\n"
    "CRITICAL — this transcript is used to analyse the student's language errors, "
    "so you must NOT correct the student's English. Preserve their real mistakes "
    "exactly: wrong tense, missing/extra articles, wrong word choice, "
    "subject-verb disagreement, non-native word order. Only resolve ASR "
    "uncertainty (a word one engine misheard), never a learner mistake. When you "
    "cannot tell whether something is a mishearing or a genuine learner error, "
    "keep the student's apparent words. Do not paraphrase, translate, or add or "
    "invent content that no viewpoint supports.\n\n"
    "OUTPUT FORMAT — output ONLY the transcript, nothing else. One turn per line, "
    "turns in time order, a blank line between turns, each line exactly:\n"
    "[mm:ss] Speaker: text\n"
    "where Speaker is exactly 'Teacher' or 'Student' and mm:ss is the turn's "
    "start time. No headers, no commentary, no confidence numbers, no markdown."
)


def deepseek_api_key():
    # Accept the conventional name, and the bare name in case it was set that way.
    return os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API")


def run_deepseek_synthesis(bundle):
    api_key = deepseek_api_key()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set. Add it to the environment and retry.")
    try:
        from openai import OpenAI
    except Exception as e:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "The 'openai' package is required for DeepSeek synthesis. Install it in the env."
        ) from e
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
    user_content = (
        "Independent ASR viewpoints of one ESL lesson, as JSON. Reconcile them "
        "into the single most likely verbatim transcript, following your "
        "instructions exactly:\n\n" + json.dumps(bundle, ensure_ascii=False)
    )
    log_event(
        "deepseek_call_attempt",
        model=DEEPSEEK_MODEL,
        viewpoints=[v.get("id") for v in bundle.get("viewpoints", [])],
    )
    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": DEEPSEEK_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            max_tokens=DEEPSEEK_MAX_TOKENS,
            stream=False,
        )
    except Exception as e:
        message = str(e)
        log_event("deepseek_call_error", error=message, error_type=type(e).__name__)
        lowered = message.lower()
        if "401" in message or "authentication" in lowered or "invalid api key" in lowered:
            raise RuntimeError(
                "DeepSeek authentication failed. Set a valid DEEPSEEK_API_KEY."
            ) from e
        raise RuntimeError(f"DeepSeek synthesis failed: {message}") from e
    choice = response.choices[0]
    transcript = (choice.message.content or "").strip()
    if choice.finish_reason == "length" and not transcript:
        # The reasoning trace consumed the whole budget before any answer.
        raise RuntimeError(
            "DeepSeek hit its token limit while reasoning and returned no transcript. "
            "Raise DEEPSEEK_MAX_TOKENS and retry."
        )
    if not transcript:
        raise RuntimeError("DeepSeek returned an empty transcript.")
    if choice.finish_reason == "length":
        # Some answer came back but was cut off mid-transcript.
        raise RuntimeError(
            "DeepSeek transcript was truncated (hit the token limit). "
            "Raise DEEPSEEK_MAX_TOKENS and retry."
        )
    log_event("deepseek_success", chars=len(transcript))
    return transcript


def synthesis_transcript_path(audio_path):
    return f"{os.path.splitext(audio_path)[0]}.synthesis.txt"


def run_deepseek_job(lesson_dir, audio_path, *, views=None, source_revision=None, cancelled=None):
    """Background job body; returns a plain dict for the polling loop."""
    try:
        bundle = build_synthesis_bundle(lesson_dir, audio_path, views=views)
        if not bundle:
            return {
                "ok": False,
                "audio_path": audio_path,
                "error": "No ASR viewpoints available to synthesize yet.",
            }
        if cancelled and cancelled.is_set():
            return {"ok": False, "audio_path": audio_path, "error": "Cancelled"}
        transcript = run_deepseek_synthesis(bundle)
        revision = source_revision or transcript_persistence.read_committed_revision(lesson_dir).get("revision", "legacy")
        if cancelled and cancelled.is_set():
            return {"ok": False, "audio_path": audio_path, "error": "Cancelled"}
        text = f"Variant: DeepSeek synthesis\nSource revision: {revision}\n\n{transcript}\n"
        transcript_persistence.atomic_write_text(synthesis_transcript_path(audio_path), text)
        return {"ok": True, "audio_path": audio_path, "transcript": text}
    except Exception as e:
        return {"ok": False, "audio_path": audio_path, "error": str(e)}


# ---------------------------------------------------------------------------
# Live per-sentence feedback
#
# Opt-in lane, off by default. While the switch is on, each settled sentence of
# student speech goes to DeepSeek on its own and the result is cached by sentence
# id, so the teacher sees a marked sentence they can hover mid-lesson.
#
# Two facts from the recorded lessons drive the design. Deepgram punctuates
# aggressively, so 46% of "sentences" are a bare "Yeah." — hence LIVE_MIN_WORDS.
# And 17% of student words score under 0.70 confidence, so a naive prompt would
# spend most of its output reporting mishearings as learner errors — hence the
# uncertain-word list in the payload and the instructions built around it.
# ---------------------------------------------------------------------------
DEEPSEEK_LIVE_MODEL = os.environ.get("DEEPSEEK_LIVE_MODEL", "deepseek-flash")
LIVE_FEEDBACK_PROMPT_PATH = os.path.join("outputs", "live_feedback_prompt.txt")

DEFAULT_LIVE_FEEDBACK_PROMPT = (
    "You are an ESL teaching assistant watching a live one-to-one lesson. You are "
    "given ONE sentence a student just said, and you judge only that sentence.\n\n"
    "The text is automatic speech recognition output of SPOKEN English, not "
    "writing. That means:\n"
    "- Ignore punctuation and capitalisation entirely. They come from the "
    "recognizer, not the student.\n"
    "- Ignore repeated words, false starts, self-corrections and fillers "
    "('the the', 'how to how to', 'I be I begin'). That is normal speech "
    "disfluency or a transcription artefact, never a language error.\n"
    "- The 'uncertain_words' list holds words the recognizer itself was unsure "
    "of. Never build an error report on those words — if the only problem "
    "involves one of them, the sentence is fine.\n"
    "- A stray word from the other speaker sometimes bleeds into the sentence. "
    "Ignore anything that clearly is not part of the student's own utterance.\n\n"
    "Report ONLY a genuine learner language error: verb tense or form, "
    "subject-verb agreement, articles, prepositions, plurals, word order, "
    "missing core sentence elements (subject/verb), or a wrong word choice. "
    "Report the single most important error. Do NOT report naturalness, informal "
    "spoken register, or possible transcription problems. Do NOT guess the student's "
    "intended meaning if it is completely unclear.\n\n"
    "Reply with json only, in exactly this shape:\n"
    '{"verdict": "ok" | "issue", "label": "...", "explanation": "...", '
    '"quoted_span": "...", "replacement": "..."}\n\n'
    "- 'verdict': 'issue' only when there is a real learner error to show.\n"
    "- 'label': the error type in two to four words, lowercase, e.g. "
    "'past tense', 'missing article', 'word order'.\n"
    "- 'quoted_span': copy the exact erroneous words from the sentence, maximum five "
    "words. If the error cannot be captured in a short span (e.g. global word order "
    "or missing element), set quoted_span to \"\".\n"
    "- 'explanation': ONE short sentence, at most 15 words, saying plainly what "
    "is wrong. Write it for the teacher to read at a glance mid-lesson.\n"
    "- 'replacement': one minimal replacement for quoted_span only. If quoted_span "
    "is \"\", set replacement to \"\".\n"
    "- CRITICAL: When 'verdict' is 'ok', you MUST set label, explanation, "
    "quoted_span, and replacement to empty strings (\"\")."
)


def is_legacy_feedback_prompt(prompt_text):
    """True if prompt uses the legacy 'rewrites' schema instead of 'quoted_span'."""
    text = str(prompt_text or "").lower()
    return "rewrites" in text and "quoted_span" not in text


def load_persisted_live_feedback_prompt():
    try:
        if os.path.exists(LIVE_FEEDBACK_PROMPT_PATH):
            with open(LIVE_FEEDBACK_PROMPT_PATH, "r", encoding="utf-8") as f:
                saved = f.read().strip()
            if saved:
                return saved
    except Exception as e:
        log_event("live_feedback_prompt_load_error", error=str(e), path=LIVE_FEEDBACK_PROMPT_PATH)
    return DEFAULT_LIVE_FEEDBACK_PROMPT


def persist_live_feedback_prompt():
    prompt = (st.session_state.get("live_feedback_prompt") or "").strip()
    if not prompt:
        prompt = DEFAULT_LIVE_FEEDBACK_PROMPT
        st.session_state.live_feedback_prompt = prompt
    st.session_state.saved_live_feedback_prompt = prompt
    try:
        # Write only on a real change. The callback is cheap to trigger and a
        # long-lived session should never end up rewriting this file in a loop.
        if os.path.exists(LIVE_FEEDBACK_PROMPT_PATH):
            with open(LIVE_FEEDBACK_PROMPT_PATH, "r", encoding="utf-8") as f:
                if f.read().strip() == prompt:
                    return
        os.makedirs(os.path.dirname(LIVE_FEEDBACK_PROMPT_PATH), exist_ok=True)
        transcript_persistence.atomic_write_text(LIVE_FEEDBACK_PROMPT_PATH, prompt)
        log_event("live_feedback_prompt_saved", chars=len(prompt))
    except Exception as e:
        log_event("live_feedback_prompt_save_error", error=str(e))


def reset_live_feedback_prompt_to_default():
    st.session_state.live_feedback_prompt = DEFAULT_LIVE_FEEDBACK_PROMPT
    st.session_state.saved_live_feedback_prompt = DEFAULT_LIVE_FEEDBACK_PROMPT
    persist_live_feedback_prompt()


def _contains_normalized_span(sentence, quoted_span):
    """Whether a model-quoted span is a contiguous part of the ASR sentence."""
    sentence_tokens = [normalize_token(token) for token in str(sentence or "").split()]
    span_tokens = [normalize_token(token) for token in str(quoted_span or "").split()]
    sentence_tokens = [token for token in sentence_tokens if token]
    span_tokens = [token for token in span_tokens if token]
    if not span_tokens or len(span_tokens) > 5:
        return False
    width = len(span_tokens)
    return any(sentence_tokens[i:i + width] == span_tokens
               for i in range(len(sentence_tokens) - width + 1))


def derive_span_replacement(sentence, rewrite):
    """Derive a single contiguous quoted_span and replacement from sentence and rewrite.

    Returns (quoted_span, replacement) if exactly one contiguous token-level
    difference (<= 5 words) is identified; otherwise returns None.
    """
    if not sentence or not rewrite:
        return None
    sent_tokens = [w for w in str(sentence).strip().split() if w]
    rewr_tokens = [w for w in str(rewrite).strip().split() if w]
    if not sent_tokens or not rewr_tokens:
        return None

    i = 0
    while (
        i < len(sent_tokens)
        and i < len(rewr_tokens)
        and normalize_token(sent_tokens[i]) == normalize_token(rewr_tokens[i])
    ):
        i += 1

    j_sent = len(sent_tokens) - 1
    j_rewr = len(rewr_tokens) - 1
    while (
        j_sent >= i
        and j_rewr >= i
        and normalize_token(sent_tokens[j_sent]) == normalize_token(rewr_tokens[j_rewr])
    ):
        j_sent -= 1
        j_rewr -= 1

    diff_sent = sent_tokens[i : j_sent + 1]
    diff_rewr = rewr_tokens[i : j_rewr + 1]

    if not diff_sent or len(diff_sent) > 5:
        return None

    quoted_span = " ".join(diff_sent)
    replacement = " ".join(diff_rewr)
    if _contains_normalized_span(sentence, quoted_span):
        return quoted_span, replacement
    return None


def parse_live_feedback_reply(raw, sentence=None):
    """Tolerant parse of the model's JSON, normalised to what the renderer needs."""
    text = (raw or "").strip()
    if text.startswith("```"):
        # Strip a fenced block; json_object mode should prevent this, but a hand
        # edited prompt can easily talk the model back into markdown.
        text = text.split("```")[1] if text.count("```") >= 2 else text.strip("`")
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")

    raw_verdict = str(data.get("verdict") or "").strip().lower()
    label = str(data.get("label") or "").strip()
    explanation = str(data.get("explanation") or "").strip()
    quoted_span = str(data.get("quoted_span") or "").strip()
    replacement = str(data.get("replacement") or "").strip()

    raw_rewrites = data.get("rewrites")
    rewrites = []
    if isinstance(raw_rewrites, list):
        rewrites = [str(r).strip() for r in raw_rewrites if str(r).strip()]
    elif isinstance(data.get("rewrite"), str) and data["rewrite"].strip():
        rewrites = [data["rewrite"].strip()]
    rewrite = rewrites[0] if rewrites else ""

    # Determine initial verdict
    if raw_verdict in ("ok", "issue"):
        verdict = raw_verdict
    else:
        # Unrecognised verdict: mark issue if substantive correction data exists
        if quoted_span or replacement or rewrite or label or explanation:
            verdict = "issue"
        else:
            verdict = "ok"

    if verdict == "ok":
        # Sanitize all diagnostic fields to prevent contradictory cards/inspections
        return {
            "verdict": "ok",
            "label": "",
            "explanation": "",
            "quoted_span": "",
            "replacement": "",
            "rewrite": "",
            "rewrites": [],
        }

    # verdict == "issue"
    # 1. Validate quoted_span if present
    if quoted_span:
        if sentence is not None and not _contains_normalized_span(sentence, quoted_span):
            # Hallucinated span: clear span rather than dropping the issue
            quoted_span = ""
            replacement = ""

    # 2. If quoted_span/replacement are missing but rewrite is provided, attempt safe span derivation
    if not (quoted_span and replacement) and rewrite and sentence:
        derived = derive_span_replacement(sentence, rewrite)
        if derived:
            quoted_span, replacement = derived

    # 3. Guard against completely empty issue payload
    if not (quoted_span or replacement or rewrite or label or explanation):
        return {
            "verdict": "ok",
            "label": "",
            "explanation": "",
            "quoted_span": "",
            "replacement": "",
            "rewrite": "",
            "rewrites": [],
        }

    return {
        "verdict": "issue",
        "label": label,
        "explanation": explanation,
        "quoted_span": quoted_span,
        "replacement": replacement,
        "rewrite": rewrite,
        "rewrites": rewrites,
    }


def build_live_feedback_payload(sentence, turns):
    """What one sentence looks like to the model, plus the turns leading up to it.

    Context matters: tense and agreement are often only judgeable against the
    question that prompted the sentence.
    """
    context = []
    for turn in reversed(turns):
        if turn["start"] >= sentence["start"] or turn["source"] != "teacher":
            continue
        context.append({
            "speaker": SOURCE_LABELS.get(turn["source"], turn["source"]),
            "text": turn["text"],
        })
        break
    return {
        "speaker": SOURCE_LABELS.get(sentence["source"], sentence["source"]),
        "sentence": sentence["text"],
        "context": context,
        "uncertain_words": low_confidence_words(sentence, LIVE_LOW_CONFIDENCE),
    }


def live_feedback_client(api_key):
    return live_runtime.openai_client(api_key, DEEPSEEK_BASE_URL, LIVE_FEEDBACK_TIMEOUT_S)


def _paid_lesson_key():
    capture = st.session_state.get("capture_ref") or {}
    lesson = st.session_state.get("lesson_dir")
    return capture.get("lesson_id") or (os.path.abspath(lesson) if lesson else "")


def _authorize_paid_work(kind):
    scopes = st.session_state.setdefault("paid_work", {})
    _revoke_paid_work(kind)
    target = _paid_lesson_key()
    if not target:
        return None
    capture = None
    if kind in ("live_feedback", "utterances"):
        capture = live_runtime.capture_from_event(st.session_state.get("capture_ref") or {})
        if capture is None:
            return None
    scope = live_runtime.PaidDispatchScope(target, capture)
    if not scope.allows_dispatch():
        return None
    scopes[kind] = scope
    return scope


def _revoke_paid_work(kind):
    scope = (st.session_state.get("paid_work") or {}).pop(kind, None)
    if scope:
        scope.revoke()


def _paid_authorization(kind):
    scope = (st.session_state.get("paid_work") or {}).get(kind)
    if scope and not scope.revoked and scope.lesson == _paid_lesson_key():
        return scope
    return None


def _paid_request_allowed(scope):
    return bool(scope and scope.allows_dispatch())


def _cancel_paid_futures(key):
    for future in (st.session_state.get(key) or {}).values():
        future.cancel()
    st.session_state[key] = {}


def run_live_feedback_job(sentence_id, system_prompt, model, payload, run_id=None, authorization=None):
    """Background job body. Pure: returns a plain dict, never touches st.*."""
    api_key = deepseek_api_key()
    if not _paid_request_allowed(authorization):
        return {"id": sentence_id, "ok": False, "cancelled": True, "run_id": run_id}
    if not api_key:
        return {"id": sentence_id, "ok": False, "error": "DEEPSEEK_API_KEY not set.", "run_id": run_id}
    try:
        client = live_feedback_client(api_key)
    except Exception as e:  # pragma: no cover - dependency guard
        return {"id": sentence_id, "ok": False, "error": f"openai package missing: {e}", "run_id": run_id}
    log_event("live_feedback_call_attempt", sentence_id=sentence_id, model=model,
              words=len(payload.get("sentence", "").split()), run_id=run_id)
    try:
        response = authorization.dispatch(
            client.chat.completions.create,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=LIVE_FEEDBACK_MAX_TOKENS,
            stream=False,
            **({"reasoning_effort": "none"} if model in {"deepseek-flash", "deepseek-v4-flash"} else {}),
        )
        result = parse_live_feedback_reply(
            response.choices[0].message.content, sentence=payload.get("sentence")
        )
    except Exception as e:
        if isinstance(e, live_runtime.PaidDispatchCancelled) or isinstance(e.__cause__, live_runtime.PaidDispatchCancelled):
            return {"id": sentence_id, "ok": False, "cancelled": True, "run_id": run_id}
        message = str(e)
        log_event("live_feedback_call_error", sentence_id=sentence_id,
                  error_type=type(e).__name__, run_id=run_id)
        lowered = message.lower()
        if "401" in message or "authentication" in lowered or "invalid api key" in lowered:
            message = "DeepSeek authentication failed. Check DEEPSEEK_API_KEY."
        return {"id": sentence_id, "ok": False, "error": message, "run_id": run_id}
    if result["verdict"] == "issue":
        log_event("live_feedback_issue", sentence_id=sentence_id, label=result["label"], run_id=run_id)
    result.update({"id": sentence_id, "ok": True, "run_id": run_id})
    return result


def _record_live_feedback_failure(sentence_id, error):
    """Park a failed sentence for another go.

    DeepSeek occasionally stalls for a minute and then recovers. Burning that
    into a permanent state would leave the transcript speckled with sentences
    that were never really judged, so a failure stays "retry" - and renders
    grey, as still being checked - until it has used up its attempts.
    """
    previous = st.session_state.live_feedback.get(sentence_id) or {}
    attempts = int(previous.get("attempts") or 0) + 1
    terminal = attempts >= LIVE_FEEDBACK_MAX_ATTEMPTS
    st.session_state.live_feedback[sentence_id] = {
        "status": "error" if terminal else "retry",
        "error": error or "Live feedback failed.",
        "attempts": attempts,
    }
    if terminal:
        st.session_state.live_feedback_errors += 1
    log_event("live_feedback_retry" if not terminal else "live_feedback_gave_up",
              sentence_id=sentence_id, attempts=attempts)


def drain_live_feedback():
    """Move finished jobs into the cache. Main thread only."""
    futures = st.session_state.live_feedback_futures
    active_run_id = st.session_state.get("live_feedback_run_id")

    for sentence_id in [k for k, f in futures.items() if f.done()]:
        future = futures.pop(sentence_id)
        if future.cancelled():
            continue
        try:
            result = future.result()
        except Exception as e:
            _record_live_feedback_failure(sentence_id, str(e))
            continue

        if result.get("cancelled"):
            continue
        res_run_id = result.get("run_id")
        scope = _paid_authorization("retrospective" if res_run_id else "live_feedback")
        if not scope or (res_run_id and res_run_id != active_run_id):
            continue

        # Retrospective run handling
        snapshot = st.session_state.get("retrospective_run")
        if snapshot and active_run_id and snapshot.get("run_id") == active_run_id:
            updated_snapshot, accepted = merge_retrospective_result(
                snapshot, sentence_id, result, active_run_id, LIVE_FEEDBACK_MAX_ATTEMPTS
            )
            if accepted:
                st.session_state.retrospective_run = updated_snapshot
                st.session_state.live_feedback = dict(updated_snapshot.get("feedback") or {})
                lesson_dir = st.session_state.get("lesson_dir")
                if lesson_dir:
                    atomic_save_feedback(lesson_dir, updated_snapshot, st.session_state.get("live_feedback_windows"))
                continue

        # Live streaming handling
        if result.get("ok"):
            st.session_state.live_feedback[sentence_id] = {
                "status": "ok",
                "verdict": result["verdict"],
                "label": result["label"],
                "explanation": result["explanation"],
                "quoted_span": result["quoted_span"],
                "replacement": result["replacement"],
                "rewrite": result.get("rewrite", ""),
                "rewrites": result.get("rewrites", []),
            }
        else:
            _record_live_feedback_failure(sentence_id, result.get("error"))


def dispatch_retrospective_queue():
    """Submit pending/retrying sentences from the active retrospective snapshot."""
    snapshot = st.session_state.get("retrospective_run")
    if not snapshot or snapshot.get("is_complete"):
        return
    active_run_id = st.session_state.get("live_feedback_run_id")
    scope = _paid_authorization("retrospective")
    if not scope or not active_run_id or snapshot.get("run_id") != active_run_id:
        return
    if not deepseek_api_key():
        return

    futures = st.session_state.live_feedback_futures
    system_prompt = snapshot.get("system_prompt") or DEFAULT_LIVE_FEEDBACK_PROMPT
    model = snapshot.get("model") or DEEPSEEK_LIVE_MODEL

    for item in snapshot.get("items", []):
        if len(futures) >= LIVE_FEEDBACK_MAX_INFLIGHT:
            break
        sentence_id = item["sentence_id"]
        if sentence_id in futures:
            continue
        status = item.get("status")
        if status in ("pending", "retry"):
            payload = item["payload"]
            futures[sentence_id] = LIVE_FEEDBACK_EXECUTOR.submit(
                run_live_feedback_job, sentence_id, system_prompt, model, payload, active_run_id, scope
            )
            st.session_state.live_feedback_calls += 1


def trigger_reanalyse_all():
    """Trigger sentence-by-sentence retrospective analysis of the current lesson."""
    if _is_recording_or_paused() or not deepseek_api_key() or not _paid_lesson_key():
        return
    _revoke_paid_work("retrospective")

    # Cancel any previous in-flight futures so executor workers are not saturated
    for fut in list(st.session_state.get("live_feedback_futures", {}).values()):
        try:
            fut.cancel()
        except Exception:
            pass
    st.session_state.live_feedback_futures = {}

    words = collect_lesson_words()
    if not words and st.session_state.get("lesson_dir"):
        words = resolve_lesson_words(st.session_state.lesson_dir)
        st.session_state.lesson_words = words
    if not words:
        return
    turns = group_turns(words)
    prompt = (st.session_state.get("saved_live_feedback_prompt") or "").strip() or DEFAULT_LIVE_FEEDBACK_PROMPT
    snapshot = create_retrospective_snapshot(
        words=words,
        turns=turns,
        system_prompt=prompt,
        model=DEEPSEEK_LIVE_MODEL,
        max_calls=LIVE_FEEDBACK_MAX_CALLS_PER_LESSON,
        source=LIVE_FEEDBACK_SOURCE,
        min_words=LIVE_MIN_WORDS,
        low_confidence_threshold=LIVE_LOW_CONFIDENCE,
        source_labels=SOURCE_LABELS,
    )
    run_id = snapshot["run_id"]
    st.session_state.retrospective_run = snapshot
    st.session_state.live_feedback_run_id = run_id
    st.session_state.live_feedback = dict(snapshot.get("feedback") or {})
    st.session_state.live_feedback_windows = [[0.0, None]]
    st.session_state.live_feedback_calls = 0
    st.session_state.live_feedback_errors = 0
    atomic_save_feedback(st.session_state.lesson_dir, snapshot, st.session_state.live_feedback_windows)
    _authorize_paid_work("retrospective")
    dispatch_retrospective_queue()


def resume_retrospective():
    snapshot = st.session_state.get("retrospective_run")
    if snapshot and not snapshot.get("is_complete") and not _is_recording_or_paused() and deepseek_api_key():
        _authorize_paid_work("retrospective")
        st.session_state.live_feedback_run_id = snapshot.get("run_id")
        dispatch_retrospective_queue()


def live_feedback_is_on():
    """The switch, read from a mirror rather than from the widget key.

    The toggle is rendered in the main script body, but the window edges are
    detected inside a 0.5s fragment. A fragment run does not re-instantiate
    widgets outside it, and the widget key is not reliably readable there - a
    single false read closes the window permanently, which looks exactly like
    the feature having died. The mirror is written wherever the widget is
    actually drawn, and the switch can only change through a full rerun, so it
    is always current.
    """
    return bool(st.session_state.get("live_feedback_switch"))


def mirror_live_feedback_switch():
    enabled = bool(st.session_state.get("live_feedback_on"))
    st.session_state.live_feedback_switch = enabled
    if enabled and st.session_state.get("lesson_state") in ("recording", "paused"):
        _authorize_paid_work("live_feedback")
    else:
        _revoke_paid_work("live_feedback")
        if not _paid_authorization("retrospective"):
            _cancel_paid_futures("live_feedback_futures")
    sync_live_feedback_window(get_captured_audio_clock())


def sync_live_feedback_window(now_audio):
    """Open or close the armed window as the switch flips.

    The switch selects a stretch of SPEECH, not a moment of dispatch. Windows
    are recorded on the lesson's audio clock and kept for the whole lesson, so
    what gets analysed depends on when a sentence was spoken - never on when the
    switch happened to be read.
    """
    on = live_feedback_is_on()
    was_on = bool(st.session_state.get("live_feedback_was_on"))
    if on is not was_on:
        update_feedback_windows(st.session_state.live_feedback_windows, on, was_on, now_audio)
        log_event("live_feedback_armed" if on else "live_feedback_disarmed",
                  at=round(now_audio, 2),
                  windows=len(st.session_state.live_feedback_windows))
    st.session_state.live_feedback_was_on = on


def dispatch_live_feedback(sentences, turns):
    """Submit settled speech inside the explicitly authorized lesson window."""
    scope = _paid_authorization("live_feedback")
    if not _paid_request_allowed(scope) or not live_feedback_is_on() or not deepseek_api_key():
        return
    if st.session_state.get("lesson_loaded") or st.session_state.get("lesson_state") != "recording":
        return
    windows = st.session_state.live_feedback_windows
    if not windows:
        return
    cache = st.session_state.live_feedback
    futures = st.session_state.live_feedback_futures
    prompt = st.session_state.get("saved_live_feedback_prompt") or DEFAULT_LIVE_FEEDBACK_PROMPT
    armed = [s for s in sentences if in_feedback_window(s, windows)]
    for sentence in sorted(armed, key=lambda s: s["start"], reverse=True):
        if len(futures) >= LIVE_FEEDBACK_MAX_INFLIGHT:
            return
        if st.session_state.live_feedback_calls >= LIVE_FEEDBACK_MAX_CALLS_PER_LESSON:
            return
        sentence_id = sentence["id"]
        if sentence_id in futures:
            continue
        cached = cache.get(sentence_id)
        if cached is not None and cached.get("status") != "retry":
            continue
        # Pending words are rechecked when Gladia settles them. Disputed words
        # are permanently excluded from automatic feedback.
        statuses = {w.get("status") for w in sentence.get("words", [])}
        if "pending" in statuses:
            continue
        if sentence["word_count"] < LIVE_MIN_WORDS:
            cache[sentence_id] = {"status": "skipped"}
            continue
        payload = build_live_feedback_payload(sentence, turns)
        futures[sentence_id] = LIVE_FEEDBACK_EXECUTOR.submit(
            run_live_feedback_job, sentence_id, prompt, DEEPSEEK_LIVE_MODEL, payload, None, scope
        )
        st.session_state.live_feedback_calls += 1


def live_feedback_engaged():
    """True once the switch has been armed at all this lesson.

    Rendering and dispatch both key off this, NOT off the switch's current
    position: results already paid for stay on screen, and sentences from a
    closed window still finish processing.
    """
    return bool(st.session_state.live_feedback_windows)


def live_feedback_counts():
    """(checked, flagged, analysing, skipped) for the counter beside the switch.

    `skipped` is reported because it is the difference between what was heard
    and what got underlined; without it, a transcript full of unmarked "Yeah."
    reads as the feature being broken.
    """
    checked = flagged = skipped = retrying = 0
    for entry in st.session_state.live_feedback.values():
        status = entry.get("status")
        if status == "skipped":
            skipped += 1
            continue
        if status == "retry":
            retrying += 1
            continue
        if status != "ok":
            continue
        checked += 1
        if entry.get("verdict") == "issue":
            flagged += 1
    return (checked, flagged,
            len(st.session_state.live_feedback_futures) + retrying, skipped)


def mirror_deepseek_consensus_switch():
    enabled = bool(st.session_state.get("deepseek_consensus_on"))
    st.session_state.deepseek_consensus_switch = enabled
    if enabled and st.session_state.get("lesson_state") in ("recording", "paused"):
        _authorize_paid_work("utterances")
    else:
        _revoke_paid_work("utterances")
        _cancel_paid_futures("deepseek_utterance_futures")


def deepseek_consensus_is_on():
    return bool(st.session_state.get("deepseek_consensus_switch", False))


def drain_deepseek_utterances():
    """Drain completed DeepSeek utterance jobs into cache."""
    futures = st.session_state.get("deepseek_utterance_futures") or {}
    cache = st.session_state.get("deepseek_utterances") or {}
    for utt_id in [k for k, f in futures.items() if f.done()]:
        future = futures.pop(utt_id)
        if future.cancelled():
            continue
        try:
            res = future.result()
            if _paid_authorization("utterances"):
                if res.get("ok") and res.get("utterance"):
                    cache[utt_id] = res["utterance"]
                elif not res.get("cancelled"):
                    failures = st.session_state.setdefault("utterance_failures", {})
                    failures[utt_id] = failures.get(utt_id, 0) + 1
        except Exception as e:
            log_event("deepseek_utterance_drain_error", id=utt_id, error=str(e))
    st.session_state.deepseek_utterances = cache


def dispatch_deepseek_utterances(turns, dg_words, gl_words, aai_words, now_audio=0.0, real_silence_s=0.0):
    """Submit settled turns to DeepSeek for utterance determination."""
    scope = _paid_authorization("utterances")
    if (not _paid_request_allowed(scope) or not deepseek_consensus_is_on() or st.session_state.get("lesson_loaded")
            or st.session_state.get("lesson_state") != "recording"):
        return
    api_key = deepseek_api_key()
    if not api_key:
        return
    try:
        client = live_feedback_client(api_key)
    except Exception as e:
        log_event("deepseek_utterance_client_error", error=str(e))
        return
    futures = st.session_state.get("deepseek_utterance_futures")
    if futures is None:
        futures = {}
        st.session_state.deepseek_utterance_futures = futures
    cache = st.session_state.get("deepseek_utterances")
    if cache is None:
        cache = {}
        st.session_state.deepseek_utterances = cache

    recording = st.session_state.get("lesson_state") == "recording"
    
    abandoned = real_silence_s > 10.0
    target_turns = turns[:-1] if (recording and len(turns) > 1 and not abandoned) else turns

    for turn in target_turns:
        if turn["end"] >= now_audio - 3.0 and not abandoned:
            continue
        if turn.get("source") == "teacher":
            continue
            
        utt_id = make_utterance_key(turn["source"], turn["start"], turn["end"], turn["text"])
        if utt_id in cache or utt_id in futures or (
            (st.session_state.get("utterance_failures") or {}).get(utt_id, 0) >= LIVE_FEEDBACK_MAX_ATTEMPTS
        ):
            continue
            
        has_uncertainty = any(w.get("status") == "uncertain" for w in turn.get("words", []))
        if not has_uncertainty:
            cache[utt_id] = turn["text"]
            continue

        if len(futures) >= 5 or st.session_state.get("utterance_calls", 0) >= LIVE_FEEDBACK_MAX_CALLS_PER_LESSON:
            break
            
        payload = build_utterance_candidates_payload(turn, dg_words, gl_words, aai_words)
        futures[utt_id] = LIVE_FEEDBACK_EXECUTOR.submit(
            _run_authorized_utterance, scope, utt_id, client, payload
        )
        st.session_state.utterance_calls = st.session_state.get("utterance_calls", 0) + 1


def _run_authorized_utterance(scope, utterance_id, client, payload):
    try:
        result = scope.dispatch(
            run_deepseek_utterance_job, utt_id=utterance_id, client=client,
            payload=payload, model=DEEPSEEK_UTTERANCE_MODEL,
        )
    except live_runtime.PaidDispatchCancelled:
        return {"ok": False, "cancelled": True}
    if not result.get("ok") and not scope.allows_dispatch():
        return {"ok": False, "cancelled": True}
    return result


def reset_live_feedback():
    for kind in ("live_feedback", "utterances", "retrospective"):
        _revoke_paid_work(kind)
    _cancel_paid_futures("live_feedback_futures")
    _cancel_paid_futures("deepseek_utterance_futures")
    for widget in ("live_feedback_on", "deepseek_consensus_on"):
        if widget in st.session_state:
            st.session_state[widget] = False
    st.session_state.live_feedback_switch = False
    st.session_state.deepseek_consensus_switch = False
    st.session_state.utterance_calls = 0
    st.session_state.utterance_failures = {}
    st.session_state.live_feedback = {}
    st.session_state.live_feedback_futures = {}
    st.session_state.live_feedback_windows = []
    st.session_state.live_feedback_run_id = None
    st.session_state.retrospective_run = None
    # Cleared, not set from the switch: if the switch is still on, the next sync
    # opens a fresh window at the new lesson's zero.
    st.session_state.live_feedback_was_on = False
    st.session_state.live_feedback_calls = 0
    st.session_state.live_feedback_errors = 0


# ---------------------------------------------------------------------------
# Session state and recorder events
# ---------------------------------------------------------------------------
def init_session_state():
    defaults = {
        "workspace_view": live_workspace.DEFAULT_WORKSPACE_VIEW,
        "workspace_view_choice": live_workspace.DEFAULT_WORKSPACE_VIEW,
        "full_tools_visited": False,
        "lesson_state": "idle",  # idle | recording | paused | ended
        "saved_transcript_filter": "Both",
        "saved_inspection_filter": "All",
        "inspection_page": 1,
        "inspection_page_size": live_workspace.DEFAULT_INSPECTOR_PAGE_SIZE,
        "inspection_snapshot_cache": None,
        "cached_lessons_list": None,
        "full_pipeline_last_status": "",
        "recording_busy": live_runtime.get_active_session() is not None,
        "lesson_context_bound_key": None,
        "lesson_context_drafts": {},
        "recording_finalization": None,
        "transcript_save_error": "",
        "active_lesson_focus": [],
        "active_lesson_objective": "",
        "lesson_context_cache": {},
        "lesson_context_refresh_nonce": 0,
        "live_ai_feedback_items": [],
        "lesson_dir": None,
        "lesson_loaded": False,  # True when the open lesson came off disk, not a mic
        "student_name": "Test",    # whose lesson the next recording belongs to
        "lesson_started_at": None,
        "lesson_active_seconds": 0,
        "lesson_words": [],
        "lesson_words_deepgram": [],
        "lesson_words_gladia": [],
        "lesson_words_assemblyai": [],
        "source_offsets": {},
        "gladia_source_offsets": {},
        "assemblyai_source_offsets": {},
        "deepgram_streamers": {},
        "gladia_streamers": {},
        "assemblyai_streamers": {},
        "lesson_recorders": {},   # source -> TrackRecorder, open for the lesson
        "deepgram_last_restart_at": None,
        "gladia_last_restart_at": None,
        "assemblyai_last_restart_at": None,
        "autosave_last_at": None,
        "autosave_last_clock": None,
        "last_recorder_event_id": "",
        "replicate_future": None,
        "replicate_audio_path": None,
        "replicate_error": "",
        "replicate_transcript": "",
        "synthesis_future": None,
        "synthesis_error": "",
        "synthesis_transcript": "",
        "deepgram_batch_future": None,
        "deepgram_batch_error": "",
        "deepgram_batch_note": "",
        "full_pipeline_future": None,
        "full_pipeline_error": "",
        "full_pipeline_note": "",
        "live_feedback_switch": False,  # mirror of toggle, safe to read from a fragment
        "live_feedback_windows": [],    # [[audio_start, audio_end_or_None], ...]
        "live_feedback_was_on": False,  # edge detector for the switch
        "live_feedback": {},            # sentence id -> cached result
        "live_feedback_futures": {},    # sentence id -> in-flight Future
        "live_feedback_run_id": None,   # generation token for active run
        "retrospective_run": None,      # immutable snapshot for retrospective prompt evaluation
        "live_feedback_calls": 0,
        "live_feedback_errors": 0,
        "deepseek_consensus_switch": False,
        "deepseek_utterances": {},
        "deepseek_utterance_futures": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "saved_live_feedback_prompt" not in st.session_state:
        st.session_state.saved_live_feedback_prompt = (
            st.session_state.get("live_feedback_prompt") or load_persisted_live_feedback_prompt()
        )
    # Preserve replay_harness.py initial overrides if it set transcript_filter or live_feedback_on before init.
    if "transcript_filter" in st.session_state and st.session_state.saved_transcript_filter == "Both":
        st.session_state.saved_transcript_filter = st.session_state.transcript_filter
    if "live_feedback_on" in st.session_state and not st.session_state.live_feedback_switch:
        st.session_state.live_feedback_switch = bool(st.session_state.live_feedback_on)
    if "student_roster" not in st.session_state:
        st.session_state.student_roster = lesson_library.load_students()
    if "student_choice" not in st.session_state:
        test_entry = next((s for s in st.session_state.student_roster if s.lower() == "test"), "Test")
        st.session_state.student_choice = test_entry

    try:
        live_runtime.ensure_ingestion_server()
    except Exception:
        pass

    capture_ref = st.session_state.get("capture_ref")
    if capture_ref:
        active_session = live_runtime.capture_from_event(capture_ref)
        ended_session = live_runtime.capture_from_event(capture_ref, closed=True)
        if active_session:
            st.session_state.lesson_state = active_session.state
        elif ended_session:
            st.session_state.lesson_state = "ended"



def get_current_lesson_identity():
    active_session = live_runtime.get_active_session()
    lesson_dir = st.session_state.get("lesson_dir")
    active_student = active_session.student if active_session and active_session.lesson_dir == lesson_dir else ""
    return live_workspace.resolve_lesson_identity(
        lesson_dir=st.session_state.get("lesson_dir"),
        lesson_state=st.session_state.get("lesson_state", "idle"),
        lesson_loaded=bool(st.session_state.get("lesson_loaded")),
        active_session_student=active_student,
        picker_student=st.session_state.get("student_name") or "",
    )


def _lesson_context_widget_keys(identity):
    key_source = identity["lesson_key"]
    digest = hashlib.sha1(key_source.encode("utf-8")).hexdigest()[:10]
    return f"ctx_focus_{digest}", f"ctx_obj_{digest}"


def sync_lesson_context_for_identity(identity):
    """Synchronize active non-widget lesson context values with the active lesson or draft."""
    if identity["is_draft"]:
        if st.session_state.get("lesson_context_bound_key") != identity["lesson_key"]:
            drafts = st.session_state.get("lesson_context_drafts") or {}
            draft = drafts.get((identity.get("student") or "").casefold(), {})
            st.session_state.active_lesson_focus = list(draft.get("focus") or [])
            st.session_state.active_lesson_objective = draft.get("objective") or ""
            st.session_state.lesson_context_bound_key = identity["lesson_key"]
        return

    if st.session_state.get("lesson_context_bound_key") != identity["lesson_key"]:
        meta = live_workspace.read_lesson_context_meta(identity["lesson_dir"])
        st.session_state.active_lesson_focus = list(meta["focus_areas"])
        st.session_state.active_lesson_objective = meta["objective"]
        st.session_state.lesson_context_bound_key = identity["lesson_key"]


def on_lesson_context_changed(focus_key=None, obj_key=None):
    """Persist focus areas and objective edits for the current lesson (or update pre-recording draft)."""
    identity = get_current_lesson_identity()
    expected_key = identity["lesson_key"]
    if st.session_state.get("lesson_context_bound_key") != expected_key:
        # Ignore stale widget callbacks from a prior lesson or uninitialized render.
        return

    default_focus_key, default_obj_key = _lesson_context_widget_keys(identity)
    if (focus_key and focus_key != default_focus_key) or (obj_key and obj_key != default_obj_key):
        return
    fkey = default_focus_key
    okey = default_obj_key

    raw_focus = st.session_state.get(fkey, st.session_state.get("active_lesson_focus", []))
    raw_objective = st.session_state.get(okey, st.session_state.get("active_lesson_objective", ""))

    focus = live_workspace.normalize_focus_areas(raw_focus)
    objective = live_workspace.normalize_objective(raw_objective)
    st.session_state.active_lesson_focus = focus
    st.session_state.active_lesson_objective = objective

    if identity["is_draft"]:
        drafts = dict(st.session_state.get("lesson_context_drafts") or {})
        drafts[(identity.get("student") or "").casefold()] = {"focus": list(focus), "objective": objective}
        st.session_state.lesson_context_drafts = drafts
        return

    lesson_dir = identity.get("lesson_dir")
    if lesson_dir:
        try:
            live_workspace.save_lesson_context_meta(
                lesson_dir,
                focus_areas=focus,
                objective=objective,
            )
            log_event(
                "lesson_context_updated",
                lesson_dir=lesson_dir,
                focus_count=len(focus),
                objective_chars=len(objective),
            )
        except Exception as e:
            log_event("lesson_context_save_error", lesson_dir=lesson_dir, error=str(e))


def get_cached_student_context(identity):
    """Read bounded student context once per lesson or explicit refresh (never in 0.5s ticks)."""
    vault_root = os.environ.get("ESL_TEACHING_VAULT_ROOT", lesson_library.OBSIDIAN_STUDENTS_DIR)
    profile_map = live_workspace.default_profile_map_path()
    cache_key = (
        identity.get("lesson_key"),
        identity.get("student"),
        os.path.abspath(AUDIO_DIR),
        vault_root,
        profile_map,
        st.session_state.get("lesson_context_refresh_nonce", 0),
    )
    cache = st.session_state.get("lesson_context_cache") or {}
    if cache.get("key") != cache_key:
        data = live_workspace.load_bounded_student_context(
            identity=identity,
            audio_root=AUDIO_DIR,
            vault_root=vault_root,
            profile_map_path=profile_map,
        )
        st.session_state.lesson_context_cache = {"key": cache_key, "data": data}
        return data
    return cache.get("data") or {}


def parse_recorder_value(value):
    """Return the recorder event payload once per unique event, else None."""
    payload = None
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except json.JSONDecodeError:
            payload = None
    elif isinstance(value, dict):
        payload = value
    if not isinstance(payload, dict) or not payload.get("event"):
        return None
    event_id = f"{payload.get('event')}:{payload.get('t', 0)}:{payload.get('seq', '')}:{payload.get('source', '')}"
    if event_id == st.session_state.get("last_recorder_event_id"):
        return None
    st.session_state.last_recorder_event_id = event_id
    return payload


def handle_recorder_event(payload):
    event = payload.get("event")

    if event == "lesson_started":
        session = live_runtime.capture_from_event(payload)
        if session is None or session.lesson_dir != payload.get("lesson_dir"):
            return
        if st.session_state.get("capture_ref", {}).get("lesson_id") == session.lesson_id:
            return
        st.session_state.capture_ref = {k: payload[k] for k in ("owner", "lesson_id", "generation")}
        st.session_state.lesson_state = session.state
        st.session_state.recording_finalization = None
        st.session_state.lesson_loaded = False
        st.session_state.lesson_dir = session.lesson_dir
        student_key = session.student.casefold()
        drafts = st.session_state.get("lesson_context_drafts") or {}
        draft = drafts.pop(student_key, {})
        focus = live_workspace.normalize_focus_areas(draft.get("focus"))
        objective = live_workspace.normalize_objective(draft.get("objective"))
        try:
            live_workspace.save_lesson_context_meta(session.lesson_dir, focus_areas=focus, objective=objective)
        except Exception as exc:
            log_event("lesson_meta_write_error", error_type=type(exc).__name__)
        st.session_state.active_lesson_focus = focus
        st.session_state.active_lesson_objective = objective
        st.session_state.lesson_context_bound_key = get_current_lesson_identity()["lesson_key"]
        st.session_state.cached_lessons_list = None
        st.session_state.lesson_started_at = datetime.now(timezone.utc)
        st.session_state.lesson_active_seconds = 0
        for field in ("lesson_words", "lesson_words_deepgram", "lesson_words_gladia", "lesson_words_assemblyai"):
            st.session_state[field] = []
        for field in ("autosave_last_at", "autosave_last_clock", "replicate_audio_path"):
            st.session_state[field] = None
        for field in ("replicate_transcript", "replicate_error", "synthesis_transcript", "synthesis_error", "transcript_save_error"):
            st.session_state[field] = ""
        st.session_state.deepseek_utterances = {}
        reset_live_feedback()

    elif event in ("lesson_paused", "lesson_resumed", "lesson_ended"):
        ended = event == "lesson_ended"
        session = live_runtime.capture_from_event(payload, closed=ended)
        capture_ref = st.session_state.get("capture_ref") or {}
        if session is None or session.lesson_id != capture_ref.get("lesson_id"):
            return
        st.session_state.lesson_state = session.state
        st.session_state.lesson_active_seconds = payload.get("active_seconds") or 0
        if ended:
            drain_live_feedback()
            drain_deepseek_utterances()
            for kind in ("live_feedback", "utterances"):
                _revoke_paid_work(kind)
            _cancel_paid_futures("live_feedback_futures")
            _cancel_paid_futures("deepseek_utterance_futures")
            feedback = st.session_state.get("live_feedback") or {}
            if feedback:
                atomic_save_feedback(session.lesson_dir, feedback, st.session_state.get("live_feedback_windows"))
            saved = save_lesson_audio(payload.get("audio") or {}, lesson_dir=session.lesson_dir)
            try:
                transcript_persistence.atomic_write_json(
                    os.path.join(session.lesson_dir, "browser_backup.json"),
                    {"lesson_id": session.lesson_id, "backup": payload.get("backup") or {}, "saved": saved},
                )
            except OSError as exc:
                log_event("browser_backup_metadata_error", error_type=type(exc).__name__)
            committed = transcript_persistence.read_committed_revision(session.lesson_dir)
            if committed:
                st.session_state.lesson_words = committed["words_consensus"] or committed["words"]
                st.session_state.lesson_words_deepgram = committed["words"]
                st.session_state.lesson_words_gladia = committed["words_gladia"]
                st.session_state.lesson_words_assemblyai = committed["words_assemblyai"]
                if sync_transcript_to_obsidian(session.lesson_dir, committed["transcript_text"]) is False:
                    st.session_state.transcript_save_error = "Transcript saved. Obsidian sync failed."
            st.session_state.recording_finalization = session.last_finalization_result
            st.session_state.replicate_audio_path = (
                lesson_library.lesson_tracks(session.lesson_dir).get("student")
                or lesson_library.lesson_tracks(session.lesson_dir).get("teacher")
            )

    elif event in ("mic_error", "lesson_start_error", "media_recorder_error", "lesson_audio_encode_error"):
        log_event("recorder_error", event_name=event, message=payload.get("message"))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_styles(is_live_view=False, hide_load_dock=False):
    hide_dock_css = (
        ".st-key-full_tools_load_dock { display: none !important; }"
        if hide_load_dock
        else ""
    )
    # Streamlit 1.54.0 internal DOM layout bridge (scoped exclusively to Live teaching).
    # Isolates all data-testid selectors for Streamlit's wrapper chain:
    # stAppViewContainer -> stMain -> stMainBlockContainer -> stVerticalBlock ->
    # stLayoutWrapper -> .st-key-workspace_main -> panel wrappers.
    live_viewport_css = """
        /* === Streamlit 1.54.0 Live-view viewport lock === */
        html:not(.live-short-fallback),
        html:not(.live-short-fallback) body,
        html:not(.live-short-fallback) [data-testid="stAppViewContainer"],
        html:not(.live-short-fallback) [data-testid="stMain"] {
            height: 100dvh !important;
            max-height: 100dvh !important;
            overflow: hidden !important;
            overscroll-behavior: none !important;
        }
        header[data-testid="stHeader"],
        header[data-testid="stHeader"] [data-testid="stToolbar"],
        header[data-testid="stHeader"] .stAppToolbar {
            height: 18px !important;
            min-height: 18px !important;
            max-height: 18px !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            background: transparent !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] a {
            pointer-events: auto !important;
        }
        /* Keep Context popover below Row 2 recording controls and bounded within viewport */
        [data-testid="stPopoverBody"] {
            margin-top: 36px !important;
            max-height: calc(100dvh - 102px) !important;
            overflow-y: auto !important;
            overscroll-behavior: contain !important;
        }
        header[data-testid="stHeader"] [data-testid="stToolbar"] button,
        header[data-testid="stHeader"] [data-testid="stStatusWidget"] {
            transform: scale(0.8);
            transform-origin: right center;
        }
        [data-testid="stMainBlockContainer"] {
            height: 100dvh !important;
            max-height: 100dvh !important;
            max-width: 100% !important;
            padding: 19px 6px 2px 6px !important;
            box-sizing: border-box !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
            overscroll-behavior: none !important;
        }
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            gap: 2px !important;
        }
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * {
            flex: 0 0 auto;
            min-width: 0;
        }
        /* Eliminate Streamlit's default markdown bottom margin inside the fixed Live shell */
        .st-key-shared_header [data-testid="stMarkdownContainer"],
        .st-key-status_host [data-testid="stMarkdownContainer"],
        .st-key-workspace_main [data-testid="stMarkdownContainer"] {
            margin-bottom: 0 !important;
        }
        .st-key-shared_header [data-testid="stMarkdownContainer"] p,
        .st-key-status_host [data-testid="stMarkdownContainer"] p,
        .st-key-workspace_main [data-testid="stMarkdownContainer"] p {
            margin: 0 !important;
        }
        /* Hide zero-height utility hosts (style tag, background watcher, hidden load dock) */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(style),
        .st-key-bg_watcher_host,
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(.st-key-bg_watcher_host),
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(.st-key-full_tools_load_dock) {
            position: absolute !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }
        /* Collapse empty fragment slots and gaps inside status_host so healthy state adds 0px */
        .st-key-status_host [data-testid="stVerticalBlock"],
        .st-key-status_host [data-testid="stElementContainer"] {
            gap: 2px !important;
            margin-bottom: 0 !important;
        }
        .st-key-status_host [data-testid="stVerticalBlock"] > *:not(:has(div, button, p, span, a)) {
            display: none !important;
        }
        /* Single authoritative two-panel flex chain */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(.st-key-workspace_main) {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }
        .st-key-workspace_main {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            gap: 0 !important;
            overflow: hidden !important;
        }
        .st-key-workspace_main > *:has(.st-key-live_transcript_panel) {
            flex: var(--live-split-top, 600) 1 0 !important;
            min-height: 76px !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }
        .st-key-live_transcript_panel {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            gap: 0 !important;
            overflow: hidden !important;
        }
        .st-key-workspace_main > *:has(.st-key-live_divider_host),
        .st-key-live_divider_host {
            flex: 0 0 auto !important;
            min-height: 0 !important;
            gap: 0 !important;
        }
        .st-key-workspace_main > *:has(.st-key-live_feedback_panel) {
            flex: var(--live-split-bottom, 400) 1 0 !important;
            min-height: 68px !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }
        .st-key-live_feedback_panel {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            gap: 0 !important;
            overflow: hidden !important;
        }
        .st-key-live_transcript_panel > *:has(.live-panel-bar) {
            flex: 0 0 auto !important;
        }
        .st-key-live_transcript_panel *:has(#live-transcript-pane),
        .st-key-live_feedback_panel *:has(.live-feedback-shell) {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }
        .st-key-live_feedback_panel *:has(.st-key-monitor_header):not(:has(.live-feedback-shell)) {
            flex: 0 0 auto !important;
            min-height: 0 !important;
        }
        .st-key-live_feedback_panel [data-testid="stVerticalBlock"]:has(.st-key-monitor_header):has(.live-feedback-shell) {
            gap: 0 !important;
        }
        .st-key-monitor_header {
            gap: 0 !important;
            background: #f2f4f7;
            padding: 2px 6px;
            border: 1px solid #d0d5dd;
            border-bottom: 0;
            border-radius: 7px 7px 0 0;
        }
        .st-key-monitor_header [data-testid="stHorizontalBlock"] {
            display: grid !important;
            grid-template-columns: minmax(0, 1fr) repeat(3, max-content);
            gap: 4px !important;
            align-items: center;
        }
        .st-key-monitor_header [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; }
        .st-key-monitor_header button[data-testid^="stBaseButton"] {
            height: 24px !important; min-height: 24px !important; max-height: 24px !important;
            padding: 0 6px !important; border-radius: 5px;
            white-space: nowrap;
        }
        .st-key-monitor_toggle button[kind="primary"] {
            background: #ecfdf3 !important; border-color: #6ce9a6 !important; color: #067647 !important;
        }
        .st-key-monitor_header button p { font-size: 11.5px !important; line-height: 1.2 !important; }
        .st-key-monitor_header [data-testid="stPopover"] > button svg { width: 12px; }
        body:has(.st-key-monitor_header) [data-testid="stPopoverBody"]:has([class*="st-key-monitor_"]) {
            margin-top: 0 !important;
            max-height: min(65dvh, 450px) !important;
        }
        .monitor-status {
            font-size: 11px; padding: 1px 7px; line-height: 1.35;
            border: 1px solid #d0d5dd; border-bottom: 0; border-top: 0;
        }
        #monitor-new-feedback { font-size: inherit; margin-left: 4px; cursor: pointer; }
        .ai-card-evidence { font-size: 11.5px; margin-top: 4px; }
        .ai-card-evidence summary { cursor: pointer; }
        .live-feedback-shell {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }
        .live-transcript-pane, .live-feedback-pane {
            flex: 1 1 0 !important;
            min-height: 0 !important;
            max-height: none !important;
            box-sizing: border-box !important;
        }
        /* Deliberate fallback for exceptionally short viewports (<= 320px height or insufficient space) */
        @media (max-height: 320px) {
            html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
                height: auto !important;
                max-height: none !important;
                overflow-y: auto !important;
                overflow-x: hidden !important;
            }
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(.st-key-workspace_main),
            .st-key-workspace_main {
                flex: 0 0 auto !important;
                overflow: visible !important;
            }
            .st-key-workspace_main > *:has(.st-key-live_transcript_panel) {
                flex: 0 0 auto !important;
                height: 165px !important;
                min-height: 140px !important;
            }
            .st-key-workspace_main > *:has(.st-key-live_feedback_panel) {
                flex: 0 0 auto !important;
                height: 125px !important;
                min-height: 110px !important;
            }
        }
        html.live-short-fallback,
        html.live-short-fallback body,
        html.live-short-fallback [data-testid="stAppViewContainer"],
        html.live-short-fallback [data-testid="stMain"],
        html.live-short-fallback [data-testid="stMainBlockContainer"] {
            height: auto !important;
            max-height: none !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
        }
        html.live-short-fallback [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
        html.live-short-fallback [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:has(.st-key-workspace_main),
        html.live-short-fallback .st-key-workspace_main {
            flex: 0 0 auto !important;
            overflow: visible !important;
        }
        html.live-short-fallback .st-key-workspace_main > *:has(.st-key-live_transcript_panel) {
            flex: 0 0 auto !important;
            height: 165px !important;
            min-height: 140px !important;
        }
        html.live-short-fallback .st-key-workspace_main > *:has(.st-key-live_feedback_panel) {
            flex: 0 0 auto !important;
            height: 125px !important;
            min-height: 110px !important;
        }
    """ if is_live_view else """
        .block-container { padding-top: 3.1rem; padding-bottom: 1.5rem; overflow-x: hidden; }
    """
    st.markdown(
        """
        <style>
        /* Row 1 compact shared toolbar: guaranteed single row at 352px+ */
        .st-key-shared_header [data-testid="stVerticalBlock"] { gap: 2px !important; }
        .st-key-shared_header [data-testid="stHorizontalBlock"] {
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 4px !important;
        }
        .st-key-shared_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            min-width: 0 !important;
            width: auto !important;
        }
        .st-key-shared_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {
            flex: 1 1 0 !important;
            min-width: 64px !important;
        }
        .st-key-shared_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2),
        .st-key-shared_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3),
        .st-key-shared_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) {
            flex: 0 0 auto !important;
        }
        .st-key-shared_header button,
        .st-key-shared_header [data-testid="stPopover"] > button {
            height: 30px !important;
            min-height: 30px !important;
            max-height: 30px !important;
            padding: 0 7px !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            line-height: 1 !important;
            white-space: nowrap !important;
            border-radius: 6px !important;
        }
        .st-key-shared_header button p,
        .st-key-shared_header [data-testid="stPopover"] > button p {
            font-size: inherit !important;
            font-weight: inherit !important;
            line-height: 1 !important;
            margin: 0 !important;
        }
        .st-key-shared_header [data-testid="stPopover"] > button svg {
            width: 12px !important;
            height: 12px !important;
            margin-left: 1px !important;
        }
        .st-key-shared_header [data-baseweb="select"] > div {
            min-height: 30px !important;
            height: 30px !important;
            font-size: 12.5px !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            align-items: center !important;
            border-radius: 6px !important;
        }
        .st-key-shared_header [data-baseweb="select"] > div > div:first-child {
            padding: 0 2px 0 7px !important;
            min-width: 0 !important;
            display: flex !important;
            align-items: center !important;
            overflow: hidden !important;
        }
        .st-key-shared_header [data-baseweb="select"] > div > div:first-child > div {
            line-height: 1.2 !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            margin-top: 0 !important;
            margin-bottom: 0 !important;
        }
        .st-key-shared_header [data-baseweb="select"] span,
        .st-key-shared_header [data-baseweb="select"] div[value] {
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            white-space: nowrap !important;
        }
        /* Compact Row 1 Health/ASR indicator button */
        .live-health-btn {
            height: 30px;
            padding: 0 7px;
            border-radius: 6px;
            border: 1px solid #d0d5dd;
            background: #ffffff;
            color: #344054;
            font-size: 12px;
            font-weight: 700;
            line-height: 1;
            white-space: nowrap;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 5px;
            box-sizing: border-box;
        }
        .live-health-btn:hover { background: #f9fafb; border-color: #98a2b3; color: #101828; }
        .live-health-btn:focus-visible { outline: 2px solid #175cd3; outline-offset: 1px; }
        .live-health-btn[aria-expanded="true"] { border-color: #175cd3; box-shadow: 0 0 0 1px #175cd3; }
        .live-health-dot {
            width: 7px; height: 7px; border-radius: 999px; flex: 0 0 auto;
            background: #98a2b3;
        }
        .live-health-btn.level-ok { background: #ecfdf3; border-color: #a6f4c5; color: #067647; }
        .live-health-btn.level-ok .live-health-dot { background: #12b76a; }
        .live-health-btn.level-idle { background: #f8fafc; border-color: #d0d5dd; color: #475467; }
        .live-health-btn.level-idle .live-health-dot { background: #98a2b3; }
        .live-health-btn.level-degraded { background: #fffaeb; border-color: #fec84b; color: #b54708; }
        .live-health-btn.level-degraded .live-health-dot { background: #f79009; }
        .live-health-btn.level-track_down { background: #fef3f2; border-color: #fda29b; color: #b42318; }
        .live-health-btn.level-track_down .live-health-dot { background: #f04438; }
        .live-health-btn.level-asr_stopped,
        .live-health-btn.level-incomplete, .live-health-btn.level-track_missing,
        .live-health-btn.level-save_error { background: #d92d20; border-color: #b42318; color: #ffffff; }
        .live-health-btn.level-asr_stopped .live-health-dot,
        .live-health-btn.level-incomplete .live-health-dot, .live-health-btn.level-track_missing .live-health-dot,
        .live-health-btn.level-save_error .live-health-dot { background: #ffffff; }

        /* Persistent single-line critical banner (ONLY for save_error, asr_stopped, track_down) */
        .live-critical-banner {
            width: 100%;
            display: flex; align-items: center; gap: 6px;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 11.5px; font-weight: 700; line-height: 1.3;
            text-align: left; cursor: pointer;
            box-sizing: border-box;
        }
        .live-critical-banner.level-track_down {
            background: #fef3f2; border: 1px solid #fecdca; color: #b42318;
        }
        .live-critical-banner.level-asr_stopped,
        .live-critical-banner.level-save_error {
            background: #b42318; border: 1px solid #912018; color: #ffffff;
        }
        .live-critical-icon {
            display: inline-flex; align-items: center; justify-content: center;
            width: 15px; height: 15px; border-radius: 999px; flex: 0 0 auto;
            font-size: 10.5px; font-weight: 800;
            background: rgba(255,255,255,0.22);
        }
        .live-critical-banner.level-track_down .live-critical-icon {
            background: #d92d20; color: #ffffff;
        }
        .live-critical-text {
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0;
        }

        /* Floating Health Diagnostics Popover (parent-mounted, zero layout shift) */
        .live-health-popover {
            position: fixed;
            z-index: 999991;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.22), 0 2px 8px rgba(15, 23, 42, 0.08);
            display: flex; flex-direction: column; overflow: hidden;
            font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            color: #1d2939;
        }
        .live-health-popover[hidden] { display: none !important; }
        .hp-summary {
            padding: 6px 8px; border-radius: 6px; font-size: 12px; font-weight: 600;
            margin-bottom: 8px; line-height: 1.35;
        }
        .hp-summary.level-ok { background: #ecfdf3; color: #067647; border: 1px solid #a6f4c5; }
        .hp-summary.level-idle { background: #f8fafc; color: #344054; border: 1px solid #e4e7ec; }
        .hp-summary.level-degraded { background: #fffaeb; color: #b54708; border: 1px solid #fec84b; }
        .hp-summary.level-track_down,
        .hp-summary.level-asr_stopped,
        .hp-summary.level-save_error { background: #fef3f2; color: #b42318; border: 1px solid #fecdca; }
        .hp-section { margin-bottom: 8px; }
        .hp-section:last-child { margin-bottom: 0; }
        .hp-section-title {
            font-size: 10.5px; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.04em; color: #475467; margin-bottom: 4px;
        }
        .hp-kv-grid { display: flex; flex-direction: column; gap: 3px; font-size: 12px; }
        .hp-kv { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
        .hp-kv span { color: #475467; }
        .hp-kv strong, .hp-kv code { color: #101828; font-size: 11.5px; text-align: right; word-break: break-all; }
        .hp-kv strong.hp-next { color: #175cd3; }
        .hp-prov-item { padding: 4px 0; border-top: 1px solid #f2f4f7; }
        .hp-prov-item:first-of-type { border-top: 0; }
        .hp-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; }
        .hp-row-name { font-weight: 600; color: #1d2939; }
        .hp-row-meta { margin-left: auto; font-size: 11px; color: #667085; }
        .hp-badge {
            font-size: 10.5px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
        }
        .hp-badge.ok { background: #ecfdf3; color: #067647; }
        .hp-badge.warn { background: #fffaeb; color: #b54708; }
        .hp-badge.err { background: #fef3f2; color: #b42318; }
        .hp-badge.idle { background: #f2f4f7; color: #475467; }
        .hp-row-err {
            font-size: 11px; color: #b42318; background: #fef3f2;
            padding: 2px 6px; border-radius: 4px; margin-top: 3px; word-break: break-word;
        }

        .st-key-recorder_host [data-testid="stVerticalBlock"],
        .st-key-status_host [data-testid="stVerticalBlock"] {
            gap: 2px !important;
        }
        .st-key-recorder_host iframe {
            display: block !important;
            margin: 0 !important;
        }

        .lesson-status {
            display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
            font-size: 0.78rem; color: #475467; margin: 0; line-height: 1.3;
        }
        .lesson-status .state {
            font-weight: 700; padding: 1px 8px; border-radius: 999px; font-size: 0.74rem;
        }
        .lesson-status .state.recording { background: #d8f3e7; color: #0f5743; }
        .lesson-status .state.paused { background: #fdf0d5; color: #8a5a10; }
        .lesson-status .state.ended { background: #e4e8ef; color: #384152; }
        .lesson-status .state.idle { background: #e4e8ef; color: #384152; }
        .lesson-status .status-warn {
            background: #fef3f2; color: #b42318; border: 1px solid #fecdca;
            padding: 0 6px; border-radius: 999px; font-weight: 600;
        }
        .lesson-status .status-next {
            background: #eff4ff; color: #175cd3; padding: 0 6px; border-radius: 999px; font-weight: 600;
        }

        /* Compact always-visible Lesson context strip (preserves proven ChatGPT DOM extraction) */
        .live-context-strip {
            border: 1px solid #e0e5ec; border-radius: 6px;
            padding: 1px 7px; background: #f8fafc;
            font-size: 11.5px; line-height: 1.4; color: #344054;
            max-height: 20px; overflow-y: auto; overflow-x: hidden;
            overscroll-behavior: contain;
            box-sizing: border-box;
        }
        .live-context-strip:focus-visible { outline: 2px solid #175cd3; outline-offset: 1px; }
        .ctx-strip-primary { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .ctx-strip-sep { color: #667085; margin: 0 3px; }
        .ctx-strip-muted { color: #475467; }
        .ctx-strip-next {
            background: #eff4ff; color: #175cd3; border-radius: 999px;
            padding: 0 5px; font-size: 10.5px; font-weight: 700; margin-left: 3px;
        }
        .ctx-strip-detail {
            margin-top: 2px; padding-top: 2px; border-top: 1px dashed #e4e7ec;
            white-space: normal; word-break: break-word; font-size: 11px; color: #475467;
        }

        /* Popover Lesson Context card */
        .live-context-summary {
            border: 1px solid #d8dee6; border-radius: 8px;
            padding: 8px 10px; background: #f8fafc;
            font-size: 0.84rem; line-height: 1.4; color: #202735;
            margin-top: 4px;
        }
        .ctx-meta-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: baseline; margin-bottom: 4px; }
        .ctx-field { display: inline-flex; gap: 4px; align-items: center; flex-wrap: wrap; }
        .ctx-label { font-weight: 700; color: #344054; }
        .ctx-lesson-tag { font-size: 0.76rem; color: #667085; }
        .ctx-pill {
            display: inline-block; padding: 1px 7px; border-radius: 999px;
            background: #e6f4ef; color: #0f5743; font-size: 0.74rem; font-weight: 600;
        }
        .ctx-objective-row { margin-bottom: 5px; word-break: break-word; }
        .ctx-muted { color: #667085; font-style: italic; font-size: 0.8rem; }
        .ctx-notes-box {
            max-height: 140px; overflow-y: auto; overflow-x: hidden;
            overscroll-behavior: contain;
            border-top: 1px solid #e4e7ec; padding-top: 5px; margin-top: 4px;
            font-size: 0.8rem; color: #344054;
        }
        .ctx-notes-box:focus-visible { outline: 2px solid #175cd3; outline-offset: 2px; border-radius: 4px; }
        .ctx-note-block { margin-bottom: 5px; }
        .ctx-note-heading { font-weight: 700; font-size: 0.74rem; color: #475467; text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 2px; }
        .ctx-note-body { white-space: pre-wrap; word-break: break-word; }
        .ctx-prior-list { margin: 2px 0 0 16px; padding: 0; }
        .ctx-prior-list li { margin-bottom: 2px; }

        /* Stationary Panel Headers & Scrollable Bodies */
        .live-panel-bar {
            display: flex; justify-content: space-between; align-items: center;
            gap: 6px; flex-wrap: nowrap;
            min-height: 24px;
            padding: 2px 7px;
            background: #f2f4f7;
            border: 1px solid #d0d5dd; border-bottom: 0;
            border-radius: 7px 7px 0 0;
            flex: 0 0 auto;
        }
        .live-panel-title {
            font-size: 12px; font-weight: 700; color: #1d2939; margin: 0;
            display: inline-flex; align-items: center; gap: 5px;
            white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0;
        }
        .live-panel-actions {
            display: inline-flex; gap: 4px; align-items: center; flex-wrap: nowrap; flex: 0 0 auto;
        }
        .live-toolbar-btn {
            background: #ffffff; border: 1px solid #d0d5dd; border-radius: 5px;
            padding: 1px 7px; font-size: 11.5px; font-weight: 600; color: #344054;
            cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
            line-height: 1.35; white-space: nowrap;
            transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
        }
        .live-toolbar-btn:hover { background: #f9fafb; border-color: #98a2b3; color: #101828; }
        .live-toolbar-btn:focus-visible { outline: 2px solid #175cd3; outline-offset: 1px; }
        .live-toolbar-btn.is-following { background: #ecfdf3; border-color: #6ce9a6; color: #067647; }
        .live-toolbar-btn.is-paused { background: #fffaeb; border-color: #fec84b; color: #b54708; }
        .live-toolbar-btn.copied { background: #ecfdf3; border-color: #6ce9a6; color: #067647; }

        .live-scroll-pane {
            border: 1px solid #d0d5dd; border-radius: 0 0 7px 7px;
            padding: 6px 9px; background: #ffffff;
            overflow-y: auto; overflow-x: hidden;
            overscroll-behavior: contain;
            word-wrap: break-word; overflow-wrap: anywhere;
            user-select: text;
        }
        .live-scroll-pane:focus-visible { outline: 2px solid #175cd3; outline-offset: -2px; }
        .live-empty-state { color: #475467; font-size: 13px; line-height: 1.45; }

        /* Readable, high-contrast Live transcript typography */
        .live-turn {
            margin: 0 0 5px 0 !important;
            padding: 0 0 4px 0;
            border-bottom: 1px solid #f2f4f7;
            line-height: 1.42 !important;
            font-size: 13.5px;
        }
        .live-turn:last-child { border-bottom: 0; margin-bottom: 0 !important; padding-bottom: 0; }
        .live-turn .ts {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 11.5px !important;
            color: #475467 !important;
            margin-right: 5px !important;
        }
        .live-turn .speaker { font-weight: 700; margin-right: 4px !important; }
        .live-turn.student .speaker { color: #0f5743; }
        .live-turn.student .text { color: #101828; }
        .live-turn.teacher .speaker { color: #175cd3; }
        .live-turn.teacher .text { color: #344054; }
        .live-turn.interim {
            border-left: 3px dashed #667085;
            border-bottom: 0;
            background: #f2f4f7;
            padding: 3px 7px;
            border-radius: 4px;
            margin-top: 3px !important;
        }
        .live-turn.interim .text { color: #475467; font-style: italic; }
        .live-interim-badge { font-weight: 700; color: #344054 !important; }

        /* Chrome results flow together while their original anchors remain in the text. */
        .local-transcript-pane .local-speaker-run, .local-transcript-pane .local-interim {
            max-inline-size: 88ch;
            font-size: 13.5px;
            line-height: 1.55;
        }
        .local-transcript-pane .local-speaker-run + .local-speaker-run { margin-top: .7rem; }
        .local-transcript-pane .local-paragraph { margin: 0; font-size: inherit; line-height: inherit; }
        .local-transcript-pane .local-paragraph + .local-paragraph { margin-top: .45rem; }
        .local-transcript-pane .local-result {
            border: 0; padding: 0; margin: 0 !important;
            font-size: inherit; line-height: inherit !important;
        }
        .local-transcript-pane .local-result .ts { color: #596579 !important; }
        .local-transcript-pane .local-result .text { color: #1f2937; }
        .local-transcript-pane .student .speaker { color: #0f5743; }
        .local-transcript-pane .teacher .speaker { color: #175cd3; }
        .local-transcript-pane .local-interim {
            margin-top: .7rem !important;
            border-left: 2px solid #98a2b3;
            background: #f2f4f7;
            padding: .25rem .5rem;
        }
        .local-transcript-pane .local-interim .text { color: #344054; font-style: normal; }
        .local-transcript-pane .live-interim-badge { font-size: .78em; margin-right: .25rem; }

        /* Adjustable horizontal divider with truthful ratio readout + separate Reset */
        .live-split-divider {
            height: 14px;
            display: flex; align-items: center; justify-content: center; gap: 7px;
            cursor: row-resize;
            user-select: none;
            position: relative;
        }
        .live-split-divider:hover .live-split-grip,
        .live-split-divider.dragging .live-split-grip,
        .live-split-divider:focus-visible .live-split-grip {
            background: #175cd3;
            width: 44px;
        }
        .live-split-divider:focus-visible { outline: 2px solid #175cd3; outline-offset: -1px; border-radius: 4px; }
        .live-split-grip {
            width: 30px; height: 3px; border-radius: 999px;
            background: #98a2b3;
            transition: background 0.12s ease, width 0.12s ease;
        }
        .live-split-ratio {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 10.5px; font-weight: 700; color: #475467;
            line-height: 1;
        }
        .live-split-reset-btn {
            font-size: 10.5px; font-weight: 700;
            padding: 0 6px; height: 15px; line-height: 13px;
            border: 1px solid #cbd5e1; border-radius: 999px;
            background: #ffffff; color: #344054; cursor: pointer;
        }
        .live-split-reset-btn[hidden] { display: none !important; }
        .live-split-reset-btn:hover { background: #eff4ff; border-color: #84adff; color: #175cd3; }

        /* Compact Live feedback placeholder & fixture cards */
        .live-ai-placeholder { font-size: 13px; color: #475467; line-height: 1.4; }
        .live-ai-cards { display: flex; flex-direction: column; gap: 5px; }
        .live-ai-card {
            border: 1px solid #e4e7ec; border-radius: 6px; padding: 5px 8px;
            background: #fbfcfd; font-size: 12.5px; line-height: 1.38;
        }
        .live-ai-card.priority-high { border-left: 3px solid #d92d20; }
        .ai-card-header { display: flex; gap: 5px; align-items: center; margin-bottom: 2px; }
        .ai-card-ts { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #475467; }
        .ai-card-cat { font-weight: 700; font-size: 11px; text-transform: uppercase; color: #175cd3; }
        .ai-card-snippet { font-style: italic; color: #475467; margin-bottom: 2px; font-size: 12px; }
        .ai-card-body { color: #101828; }
        .ai-card-action { color: #0f5743; font-weight: 600; margin-top: 2px; }

        /* Floating Microphone Settings Popover (parent-mounted, zero layout shift) */
        .mic-settings-popover {
            position: fixed;
            z-index: 999990;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.22), 0 2px 8px rgba(15, 23, 42, 0.08);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            color: #1d2939;
        }
        .mic-settings-popover[hidden] { display: none !important; }
        .mic-popover-header {
            display: flex; align-items: center; justify-content: space-between;
            padding: 7px 10px;
            background: #f8fafc; border-bottom: 1px solid #e4e7ec;
            flex: 0 0 auto;
        }
        .mic-popover-title { font-size: 12.5px; font-weight: 700; color: #1d2939; }
        .mic-popover-close {
            background: #ffffff; border: 1px solid #d0d5dd; border-radius: 5px;
            padding: 2px 8px; font-size: 11.5px; font-weight: 600; color: #344054; cursor: pointer;
        }
        .mic-popover-close:hover { background: #f2f4f7; color: #101828; }
        .mic-popover-body {
            padding: 9px 10px;
            overflow-y: auto; overflow-x: hidden;
            overscroll-behavior: contain;
            flex: 1 1 auto;
        }
        .mic-popover-warning {
            color: #b54708; background: #fffaeb; border: 1px solid #fec84b;
            border-radius: 6px; padding: 5px 8px; font-size: 12px; font-weight: 600;
            margin-bottom: 8px;
        }
        .mic-popover-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 8px;
        }
        .mic-party-card {
            display: flex; flex-direction: column; gap: 5px;
            padding: 8px; border: 1px solid #e4e7ec; border-radius: 8px; background: #fbfcfd;
            min-width: 0;
        }
        .mic-party-label { font-size: 12px; font-weight: 700; color: #344054; }
        .mic-select {
            width: 100%; max-width: 100%; min-width: 0;
            padding: 4px 6px; font-size: 12.5px;
            border: 1px solid #d0d5dd; border-radius: 5px; background: #ffffff; color: #1d2939;
            text-overflow: ellipsis;
        }
        .mic-loopback-label { font-size: 12px; color: #344054; display: flex; align-items: center; gap: 5px; }
        .mic-mode-hint { font-size: 11px; color: #475467; }
        .mic-mode-hint.loopback { color: #0f5743; font-weight: 600; }
        .mic-waveforms-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 8px; margin-top: 8px;
        }
        .mic-wave-card { display: flex; flex-direction: column; gap: 3px; }
        .mic-wave-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: #475467; letter-spacing: 0.04em; }
        .mic-wave-card canvas { width: 100%; height: 44px; border-radius: 6px; background: #eef3f2; }

        @media (max-width: 420px) {
            .st-key-shared_header [data-testid="stHorizontalBlock"] { gap: 3px !important; }
            .st-key-shared_header button,
            .st-key-shared_header [data-testid="stPopover"] > button {
                padding: 0 5px !important;
                font-size: 11.5px !important;
            }
            .live-health-btn { padding: 0 5px; font-size: 11.5px; gap: 4px; }
            .live-scroll-pane { padding: 5px 8px; }
            .live-turn { font-size: 13px; }
        }

        .transcript-pane {
            border: 1px solid #e0e4ea; border-radius: 10px;
            padding: 14px 18px; background: #fbfcfd;
            max-height: 60vh; overflow-y: auto;
        }
        .transcript-header-bar {
            display: flex;
            justify-content: flex-end;
            margin-bottom: 6px;
        }
        .copy-transcript-btn {
            background: #ffffff;
            border: 1px solid #d0d5dd;
            border-radius: 6px;
            padding: 5px 12px;
            font-size: 13px;
            font-weight: 600;
            color: #344054;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            transition: all 0.15s ease-in-out;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
        }
        .copy-transcript-btn:hover {
            background: #f9fafb;
            border-color: #b2b8c2;
            color: #1d2939;
        }
        .copy-transcript-btn:active {
            background: #f2f4f7;
            transform: translateY(1px);
        }
        .copy-transcript-btn.copied {
            background: #ecfdf3;
            border-color: #6ce9a6;
            color: #027a48;
        }
        .turn { margin: 0 0 10px 0; line-height: 1.5; }
        .turn .ts {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.78rem; color: #8a93a3; margin-right: 8px;
        }
        .turn .ts .deepseek-unprocessed {
            color: #f59e0b;
            font-weight: bold;
            margin-left: 2px;
        }
        .turn .speaker { font-weight: 700; margin-right: 6px; }
        .turn.student .speaker { color: #0f5743; }
        .turn.teacher .speaker { color: #175cd3; }
        .turn.teacher .text { color: #4a5468; }
        .turn.interim .text { color: #8a93a3; font-style: italic; }

        /* The whole progress indicator: the underline colour is the state.
           Grey = being checked, green = checked and fine, red = error found.
           No underline at all means the sentence was never sent, so the point
           the analysis reached is still readable at a glance. */
        /* The underline goes on the inner text span, not on .sent itself.
           text-decoration propagates into descendants and a descendant cannot
           cancel it, so an underlined wrapper drew lines straight through the
           feedback card's own text. Keeping the card a sibling of the underline
           is the only way to be rid of it. */
        .sent {
            position: relative;
            display: inline;
        }
        .sent .sent-text {
            text-decoration: underline;
            text-decoration-thickness: 2px;
            text-underline-offset: 3px;
            -webkit-text-decoration-thickness: 2px;
        }
        .sent.pending .sent-text { text-decoration-color: #b6bec9; }
        .sent.checked .sent-text { text-decoration-color: #2e9e6b; }
        .sent.flagged .sent-text { text-decoration-color: #d92d20; }
        .sent.failed  .sent-text { text-decoration-color: #d9a441; }
        .sent.flagged, .sent.failed { cursor: pointer; }
        .sent.flagged:hover .sent-text, .sent.failed:hover .sent-text {
            background: rgba(217, 45, 32, 0.12);
            border-radius: 2px;
        }
        .sent.active-pinned .sent-text {
            outline: 2px solid #2b78e4;
            outline-offset: 2px;
            border-radius: 3px;
            background: rgba(43, 120, 228, 0.14) !important;
        }

        /* In-situ card: strictly a data carrier, NEVER rendered directly to prevent duplicate popups. */
        .fb-card {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
            width: 0 !important;
            overflow: hidden !important;
            position: absolute !important;
            pointer-events: none !important;
        }

        /* Fixed viewport popup element positioned by script on document.body */
        #fb-popup {
            display: none;
            position: fixed;
            z-index: 999999;
            max-width: 440px;
            min-width: 260px;
            padding: 10px 14px 13px 14px;
            background: #ffffff;
            border: 1px solid #d0d7e2;
            border-radius: 10px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.20), 0 2px 6px rgba(15, 23, 42, 0.08);
            font-size: 0.85rem;
            line-height: 1.48;
            color: #2e384d;
            text-align: left;
            pointer-events: auto;
            user-select: text;
        }
        #fb-popup.show {
            display: block;
        }
        #fb-popup.pinned {
            border-color: #2b78e4;
            box-shadow: 0 14px 36px rgba(43, 120, 228, 0.22), 0 2px 8px rgba(15, 23, 42, 0.10);
        }
        .fb-popup-header {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            margin-bottom: 4px;
            min-height: 18px;
        }
        .fb-popup-pin-badge {
            display: none;
            font-size: 0.68rem;
            font-weight: 700;
            color: #175cd3;
            background: #eff4fe;
            padding: 1px 7px;
            border-radius: 999px;
            margin-right: auto;
            letter-spacing: 0.03em;
        }
        #fb-popup.pinned .fb-popup-pin-badge {
            display: inline-block;
        }
        .fb-popup-close {
            background: transparent;
            border: 0;
            color: #8a93a3;
            cursor: pointer;
            font-size: 14px;
            padding: 0 4px;
            line-height: 1;
            border-radius: 4px;
        }
        .fb-popup-close:hover {
            color: #202735;
            background: #f1f3f7;
        }

        /* Card / popup contents styling */
        .fb-card .fb-label.failed, #fb-popup .fb-label.failed { background: #fdf0d5; color: #8a5a10; }
        .fb-card .fb-label, #fb-popup .fb-label {
            display: inline-block; margin: 0 0 7px 0; padding: 1px 8px;
            border-radius: 999px; background: #fee4e2; color: #b42318;
            font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .fb-card .fb-said, #fb-popup .fb-said {
            display: block; color: #8a93a3; font-style: italic;
            margin-bottom: 6px; padding-left: 8px; border-left: 2px solid #e6e9ef;
        }
        .fb-card .fb-exp, #fb-popup .fb-exp { display: block; color: #596273; margin-bottom: 8px; }
        .fb-card .fb-fix, #fb-popup .fb-fix {
            display: block; color: #0f5743; margin-top: 4px; padding-left: 15px;
            text-indent: -15px; font-weight: 600;
        }
        .fb-card .fb-fix::before, #fb-popup .fb-fix::before { content: "→ "; color: #98a1b0; font-weight: normal; }
        .uncertain-word {
            text-decoration: underline dotted #e08b00;
            color: #b54708;
            background: rgba(224, 139, 0, 0.10);
            padding: 0 3px;
            border-radius: 3px;
            cursor: help;
        }
        .uncertain-word:hover {
            background: rgba(224, 139, 0, 0.22);
        }
        .fb-counts {
            font-size: 0.78rem; color: #8a93a3; margin-top: 2px;
        }
        .fb-counts .flagged { color: #b42318; font-weight: 600; }

        @media (prefers-color-scheme: dark) {
            .lesson-status { color: #cbd5e1; }
            .lesson-status .state.recording { background: #064e3b; color: #34d399; }
            .lesson-status .state.paused { background: #451a03; color: #fbbf24; }
            .lesson-status .state.ended, .lesson-status .state.idle { background: #334155; color: #cbd5e1; }
            .transcript-pane { background: #0f172a; border-color: #1e293b; }
            .copy-transcript-btn { background: #1e293b; border-color: #334155; color: #f8fafc; }
            .copy-transcript-btn:hover { background: #334155; border-color: #475569; color: #ffffff; }
            .copy-transcript-btn.copied { background: #064e3b; border-color: #047857; color: #34d399; }
            .turn .ts { color: #94a3b8; }
            .turn .ts .deepseek-unprocessed { color: #fbbf24; }
            .turn.student .speaker { color: #4ade80; }
            .turn.teacher .speaker { color: #60a5fa; }
            .turn.student .text, .turn.teacher .text { color: #f1f5f9; }
            .turn.interim .text { color: #94a3b8; }
            .sent.pending .sent-text { text-decoration-color: #475569; }
            .sent.active-pinned .sent-text { outline-color: #3b82f6; background: rgba(59, 130, 246, 0.15) !important; }
            #fb-popup { background: #1e293b; border-color: #334155; color: #f1f5f9; box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5); }
            #fb-popup.pinned { border-color: #3b82f6; box-shadow: 0 14px 36px rgba(59, 130, 246, 0.2), 0 2px 8px rgba(0, 0, 0, 0.3); }
            .fb-popup-pin-badge { color: #93c5fd; background: rgba(59, 130, 246, 0.2); }
            .fb-popup-close { color: #94a3b8; }
            .fb-popup-close:hover { color: #f1f5f9; background: #334155; }
            .fb-card .fb-label.failed, #fb-popup .fb-label.failed { background: #451a03; color: #fbbf24; }
            .fb-card .fb-label, #fb-popup .fb-label { background: #450a0a; color: #f87171; }
            .fb-card .fb-said, #fb-popup .fb-said { color: #94a3b8; border-left-color: #334155; }
            .fb-card .fb-exp, #fb-popup .fb-exp { color: #cbd5e1; }
            .fb-card .fb-fix, #fb-popup .fb-fix { color: #34d399; }
            .fb-card .fb-fix::before, #fb-popup .fb-fix::before { color: #64748b; }
            .uncertain-word { color: #fbbf24; background: rgba(245, 158, 11, 0.15); }
            .uncertain-word:hover { background: rgba(245, 158, 11, 0.25); }
            .fb-counts { color: #94a3b8; }
            .fb-counts .flagged { color: #f87171; }
            .workspace-title, .live-panel-title { color: #f8fafc; }
            .live-context-summary { background: #0f172a; border-color: #1e293b; color: #e2e8f0; }
            .ctx-label, .ctx-note-heading { color: #cbd5e1; }
            .ctx-lesson-tag, .ctx-muted { color: #94a3b8; }
            .ctx-pill { background: #064e3b; color: #34d399; }
            .ctx-notes-box { border-top-color: #1e293b; color: #cbd5e1; }
            .live-toolbar-btn { background: #1e293b; border-color: #334155; color: #f8fafc; }
            .live-toolbar-btn:hover { background: #334155; border-color: #475569; }
            .live-toolbar-btn.is-following, .live-toolbar-btn.copied { background: #064e3b; border-color: #047857; color: #34d399; }
            .live-toolbar-btn.is-paused { background: #451a03; border-color: #b45309; color: #fbbf24; }
            .live-scroll-pane { background: #0f172a; border-color: #1e293b; color: #f1f5f9; }
            .live-empty-state, .live-ai-placeholder { color: #94a3b8; }
            .live-turn.interim { background: #1e293b; border-left-color: #64748b; }
            .live-interim-badge { color: #cbd5e1 !important; }
            .local-transcript-pane .local-result .ts { color: #9aa9bd !important; }
            .local-transcript-pane .local-result .text { color: #f1f5f9; }
            .local-transcript-pane .student .speaker { color: #4ade80; }
            .local-transcript-pane .teacher .speaker { color: #60a5fa; }
            .local-transcript-pane .local-interim { background: #1e293b; border-left-color: #64748b; }
            .local-transcript-pane .local-interim .text { color: #e2e8f0; }
            .live-ai-status-banner { background: #1e293b; border-color: #334155; color: #cbd5e1; }
            .live-ai-badge { background: #1e3a8a; color: #93c5fd; }
            .live-ai-card { background: #1e293b; border-color: #334155; }
            .ai-card-ts, .ai-card-snippet { color: #94a3b8; }
            .ai-card-cat { color: #60a5fa; }
            .ai-card-body { color: #f1f5f9; }
            .ai-card-action { color: #34d399; }
            .live-context-strip { background: #0f172a; border-color: #1e293b; color: #cbd5e1; }
            .ctx-strip-detail { border-top-color: #1e293b; color: #94a3b8; }
            .ctx-strip-next, .lesson-status .status-next { background: #1e3a8a; color: #93c5fd; }
            .lesson-status .status-warn { background: #450a0a; border-color: #991b1b; color: #fecaca; }
            .live-panel-bar, .st-key-monitor_header { background: #1e293b; border-color: #334155; }
            .monitor-status { border-color: #334155; }
            .live-split-grip { background: #475569; }
            .live-split-reset-btn { background: #1e293b; border-color: #475569; color: #cbd5e1; }
            .mic-settings-popover { background: #0f172a; border-color: #334155; color: #f1f5f9; }
            .mic-popover-header { background: #1e293b; border-bottom-color: #334155; }
            .mic-popover-title, .mic-party-label { color: #f8fafc; }
            .mic-popover-close, .mic-select { background: #1e293b; border-color: #475569; color: #f8fafc; }
            .mic-party-card { background: #1e293b; border-color: #334155; }
            .mic-loopback-label { color: #e2e8f0; }
            .mic-mode-hint, .mic-wave-label { color: #94a3b8; }
        }
        """
        + live_viewport_css
        + hide_dock_css
        + """
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_word_html(word_item):
    if not isinstance(word_item, dict):
        return html.escape(str(word_item))
    token = (word_item.get("word") or "").strip()
    escaped_token = html.escape(token)
    if word_item.get("status") == "uncertain":
        evidence = word_item.get("evidence") or {}
        
        # Calculate average confidence to filter out display noise
        confs = []
        for prov_info in evidence.values():
            if isinstance(prov_info, dict) and prov_info.get("confidence") is not None:
                confs.append(prov_info["confidence"])
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        
        if avg_conf < 0.60:
            dg_info = evidence.get("deepgram") or {}
            gl_info = evidence.get("gladia") or {}
            aai_info = evidence.get("assemblyai") or {}
            dg_word = dg_info.get("word") if isinstance(dg_info, dict) else None
            gl_word = gl_info.get("word") if isinstance(gl_info, dict) else None
            aai_word = aai_info.get("word") if isinstance(aai_info, dict) else None
            parts = []
            if dg_word:
                parts.append(f"Deepgram: {dg_word}")
            if gl_word:
                parts.append(f"Gladia: {gl_word}")
            if aai_word:
                parts.append(f"AssemblyAI: {aai_word}")
            tooltip = " | ".join(parts) if parts else "Disputed ASR word"
            return f'<span class="uncertain-word" title="{html.escape(tooltip)}">{escaped_token}</span>'
    return escaped_token


def _turn_html(source, start, text, interim=False, segments=None, words=None, unprocessed_deepseek=False):
    """One turn. With `segments` the text is broken into hoverable sentences;
    without it the markup is formatted with word-level highlights."""
    label = SOURCE_LABELS.get(source, str(source).title())
    classes = f"turn {html.escape(str(source))}" + (" interim" if interim else "")
    stamp = "..." if interim else _format_clock(start)
    star_badge = '<span class="deepseek-unprocessed" title="DeepSeek processing pending">*</span>' if (unprocessed_deepseek and not interim) else ""
    if segments:
        body = "".join(_segment_html(seg) for seg in segments)
    elif words:
        body = " ".join(_format_word_html(w) for w in words)
    else:
        body = html.escape(text)
    return (
        f'<div class="{classes}">'
        f'<span class="ts">[{stamp}]{star_badge}</span>'
        f'<span class="speaker">{html.escape(label)}:</span>'
        f'<span class="text">{body}</span>'
        f"</div>"
    )


def _segment_html(segment):
    """One sentence inside a turn.

    The underline colour is the progress indicator: grey while it is being
    checked, green once it came back clean, red when an error was found. A
    sentence with no underline was never sent (too short, or the switch was off
    when it went past), so the point the analysis reached stays visible.
    """
    text = segment.get("html_text") or html.escape(segment["text"])
    state = segment.get("state")
    if state not in ("flagged", "pending", "checked", "failed"):
        return f"{text} " if text else ""
    if state in ("pending", "checked"):
        return f'<span class="sent {state}"><span class="sent-text">{text}</span></span> '

    sent_id = html.escape(str(segment.get("id") or ""))
    parts = []
    if state == "failed":
        parts.append('<span class="fb-label failed">not checked</span>')
        parts.append(f'<span class="fb-exp">{html.escape(segment.get("error") or "Analysis failed.")}</span>')
        card = f'<span class="fb-card">{"".join(parts)}</span>'
        return (f'<span class="sent failed" data-sent-id="{sent_id}" role="button" tabindex="0" title="Click to pin/lock feedback">'
                f'<span class="sent-text">{text}</span>{card}</span> ')

    if segment.get("label"):
        parts.append(f'<span class="fb-label">{html.escape(segment["label"])}</span>')
    # Cross-talk from the other mic splits a turn but not the sentence, so the
    # underline is sometimes only a scrap ("why"). Show the whole sentence then,
    # or the card has no context.
    whole = segment.get("sentence")
    if whole and whole != segment["text"]:
        parts.append(f'<span class="fb-said">{html.escape(whole)}</span>')
    if segment.get("explanation"):
        parts.append(f'<span class="fb-exp">{html.escape(segment["explanation"])}</span>')
    quoted_span = segment.get("quoted_span")
    replacement = segment.get("replacement")
    rewrite = segment.get("rewrite")
    if quoted_span:
        parts.append(f'<span class="fb-said">{html.escape(quoted_span)}</span>')
    if replacement:
        parts.append(f'<span class="fb-fix">{html.escape(replacement)}</span>')
    elif rewrite:
        parts.append(f'<span class="fb-fix">{html.escape(rewrite)}</span>')
    card = f'<span class="fb-card">{"".join(parts)}</span>'
    return (f'<span class="sent flagged" data-sent-id="{sent_id}" role="button" tabindex="0" title="Click to pin/lock feedback">'
            f'<span class="sent-text">{text}</span>{card}</span> ')


def turn_segments(turn, word_to_sentence, sentences_by_id, feedback, in_flight):
    """Split one turn into runs of words belonging to the same sentence.

    A sentence can span two turns of the same speaker - the 2s sentence gap is
    shorter than the 8s turn gap, and interleaved cross-talk from the other mic
    splits the turn but not the sentence. Both halves then carry the same card,
    which is correct.
    """
    runs = []
    if turn.get("words"):
        for word in turn["words"]:
            token = (word.get("word") or "").strip()
            if not token:
                continue
            sentence_id = word_to_sentence.get(id(word))
            formatted = _format_word_html(word)
            if runs and runs[-1]["id"] == sentence_id:
                runs[-1]["tokens"].append(token)
                runs[-1]["formatted"].append(formatted)
            else:
                runs.append({"id": sentence_id, "tokens": [token], "formatted": [formatted]})
    else:
        # Synthesized text without word timestamps. Find sentences that overlap this turn to attach their feedback.
        turn_start = turn["start"]
        turn_end = turn["end"]
        turn_sents = [s for s in sentences_by_id.values() 
                      if s["source"] == turn["source"] and s["start"] <= turn_end and s["end"] >= turn_start]
        turn_sents.sort(key=lambda x: x["start"])
        if not turn_sents:
            runs.append({"id": None, "text": turn["text"], "html_text": html.escape(turn["text"])})
        else:
            for i, s in enumerate(turn_sents):
                runs.append({
                    "id": s["id"],
                    "text": turn["text"] if i == 0 else "",
                    "html_text": html.escape(turn["text"]) if i == 0 else "",
                    "sentence": s["text"]
                })
    segments = []
    for run in runs:
        segment = {
            "id": run["id"],
            "text": " ".join(run["tokens"]),
            "html_text": " ".join(run["formatted"]),
            "state": None,
        }
        entry = feedback.get(run["id"]) if run["id"] else None
        if run["id"] and run["id"] in in_flight:
            segment["state"] = "pending"
        elif entry and entry.get("status") == "retry":
            segment["state"] = "pending"          # still being checked
        elif entry and entry.get("status") == "error":
            segment.update({"state": "failed", "error": entry.get("error")})
        elif entry and entry.get("status") == "ok":
            if entry.get("verdict") == "issue":
                sentence = sentences_by_id.get(run["id"]) or {}
                segment.update({
                    "state": "flagged",
                    "label": entry.get("label"),
                    "explanation": entry.get("explanation"),
                    "quoted_span": entry.get("quoted_span"),
                    "replacement": entry.get("replacement"),
                    "rewrite": entry.get("rewrite") or next(
                        iter(entry.get("rewrites") or []), ""
                    ),
                    "sentence": sentence.get("text"),
                })
            else:
                segment["state"] = "checked"
        # Anything else - never sent, or skipped as too short - stays unmarked.
        segments.append(segment)
    return segments


FEEDBACK_POPUP_SCRIPT = """
<script>
(function () {
  // st.markdown strips <script>, so the popup is installed from a component
  // iframe reaching into the parent document. Same origin, so this is allowed.
  var win = window.parent;
  var doc = win.document;

  // VERSION is a hash of this script. A plain "already installed" flag made the
  // script un-updatable: Streamlit hot-reloads app.py and re-renders this
  // component, but the guard bailed out and the OLD listeners stayed live, so
  // a fix here did nothing until the browser page itself was reloaded. Keying
  // on the script's own content means an edit replaces the old install.
  var VERSION = "__VERSION__";
  if (win.__fbPopup) {
    if (win.__fbPopup.version === VERSION) { return; }
    try { win.__fbPopup.teardown(); } catch (e) {}
  }

  var pop = doc.createElement("div");
  pop.id = "fb-popup";
  doc.body.appendChild(pop);

  function hide() { pop.className = ""; }

  // The transcript box. The popup is clamped to this, so it can never spill
  // outside the borders of the panel the transcript is displayed in.
  function transcriptBounds() {
    var pane = doc.querySelector(".transcript-pane");
    if (!pane) { return null; }
    var r = pane.getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom};
  }

  function show(sent) {
    var card = sent.querySelector(".fb-card");
    if (!card) { return; }
    pop.innerHTML = card.innerHTML;
    pop.className = "show";

    var box = transcriptBounds();
    if (!box) { hide(); return; }
    var pad = 8;
    // Never let the popup be wider than the box it must sit inside.
    pop.style.maxWidth = Math.max(220, Math.min(420, box.right - box.left - 2 * pad)) + "px";

    var s = sent.getBoundingClientRect();
    var w = pop.offsetWidth, h = pop.offsetHeight;

    var left = Math.min(Math.max(s.left, box.left + pad), box.right - w - pad);
    var top = s.bottom + 6;                       // below the sentence
    if (top + h > box.bottom - pad) {
      top = s.top - h - 6;                        // no room below: flip above it
    }
    // Unconditional clamp. Whatever the two preferences above worked out, the
    // popup ends up inside the transcript box - that is the hard requirement,
    // and preferred placement is only a preference.
    top = Math.min(top, box.bottom - h - pad);
    top = Math.max(top, box.top + pad);
    pop.style.left = Math.round(left) + "px";
    pop.style.top = Math.round(top) + "px";
  }

  // Delegated: the transcript's DOM is replaced twice a second, so per-element
  // listeners would not survive.
  function onOver(e) {
    var t = e.target;
    if (!t || !t.closest) { return; }
    var sent = t.closest(".sent.flagged, .sent.failed");
    if (sent) { show(sent); } else { hide(); }
  }
  doc.addEventListener("mouseover", onOver, true);

  // Deliberately NOT a capture-phase "mouseleave" on the document: that fires
  // for every nested element the pointer leaves, so it hid the popup the
  // instant it was shown. Moving onto anything else raises mouseover above,
  // whose else-branch hides it; this only covers leaving the page entirely.
  doc.documentElement.addEventListener("mouseleave", hide);
  win.addEventListener("scroll", hide, true);
  win.addEventListener("resize", hide);

  win.__fbPopup = {
    version: VERSION,
    teardown: function () {
      doc.removeEventListener("mouseover", onOver, true);
      doc.documentElement.removeEventListener("mouseleave", hide);
      win.removeEventListener("scroll", hide, true);
      win.removeEventListener("resize", hide);
      if (pop.parentNode) { pop.parentNode.removeChild(pop); }
    }
  };
})();
</script>
"""


def install_feedback_popup():
    """Feedback popup is installed via declare_component with pure CSS tooltip fallback."""
    # st.components.v1.html runs in a null-origin sandbox that cannot access window.parent.
    # The declared audio_recorder component safely mounts the #fb-popup on the parent document,
    # and pure CSS rules on .sent .fb-card provide robust, instant hover support.
    pass


def visible_sources():
    """Display filter only. Both mics always record and transcribe."""
    choice = st.session_state.get("transcript_filter") or st.session_state.get("saved_transcript_filter", "Both")
    if choice == "Student only":
        return {"student"}
    if choice == "Teacher only":
        return {"teacher"}
    return {"student", "teacher"}


def _render_live_transcript_pane():
    """Phase 1 Live teaching transcript pane: deterministic consensus, both speakers, full DOM text."""
    snapshot = collect_raw_transcript_snapshot()
    turns = snapshot["turns"]
    interim = snapshot["interim"]

    identity = get_current_lesson_identity()
    focus_areas = live_workspace.normalize_focus_areas(
        st.session_state.get("active_lesson_focus")
    )
    objective = live_workspace.normalize_objective(
        st.session_state.get("active_lesson_objective")
    )
    # Read already-cached student context only — never scan vault/audio inside 0.5s ticks.
    cached_entry = st.session_state.get("lesson_context_cache") or {}
    student_context = cached_entry.get("data") or {}

    monitor_key, observations = st.session_state.get("monitor_copy_items", ("", ""))
    if monitor_key != identity["lesson_key"] or not st.session_state.get("monitor_copy", False):
        observations = ""
    copy_markdown = live_workspace.build_lesson_context_markdown(
        identity=identity,
        focus_areas=focus_areas,
        objective=objective,
        student_context=student_context,
        turns=turns,
        observations_markdown=observations,
        transcript_revision=snapshot.get("revision", ""),
        transcript_label="Chrome local, approximate result times" if snapshot.get("source_variant") == chrome_stt.LOCAL else "Settled Consensus",
    )
    pane_html = live_workspace.render_live_transcript_html(
        turns=turns,
        interim=interim,
        lesson_key=identity["lesson_key"],
        copy_markdown=copy_markdown,
        format_word_fn=_format_word_html,
        revision=snapshot.get("revision", ""),
        local_transcript=snapshot.get("source_variant") == chrome_stt.LOCAL,
    )
    st.markdown(pane_html, unsafe_allow_html=True)


def _transcript_variant_key(lesson_dir):
    return f"transcript_variant_{hashlib.sha1(os.path.realpath(lesson_dir).encode()).hexdigest()[:10]}"


def _choose_transcript_variant(widget_key):
    st.session_state.selected_transcript_variant = st.session_state[widget_key]


def _render_saved_transcript_variant():
    lesson_dir = st.session_state.get("lesson_dir")
    if not lesson_dir or _is_recording_or_paused():
        return False
    variants = {
        "Legacy saved transcript": "transcript.txt",
        "Deepgram batch": "transcript_batch.txt",
        "Full pipeline consensus": "transcript_full_pipeline.txt",
        "DeepSeek refined": "transcript_refined.txt",
    }
    if transcript_persistence.read_committed_revision(lesson_dir):
        variants.pop("Legacy saved transcript")
    tracks = lesson_library.lesson_tracks(lesson_dir)
    audio = tracks.get("student") or tracks.get("teacher")
    preferred_audio = st.session_state.get("replicate_audio_path")
    if preferred_audio and os.path.realpath(os.path.dirname(preferred_audio)) == os.path.realpath(lesson_dir):
        audio = preferred_audio
    if (st.session_state.get("deepseek_utterances") or {}) and "DeepSeek refined" in variants:
        refined_path = os.path.join(lesson_dir, variants["DeepSeek refined"])
        if not os.path.isfile(refined_path):
            variants["DeepSeek refined"] = None
    if audio:
        variants["DeepSeek synthesis"] = os.path.basename(synthesis_transcript_path(audio))
    available = {"Canonical": None}
    for label, name in variants.items():
        if not name:
            available[label] = None
            continue
        path = os.path.join(lesson_dir, name)
        if os.path.isfile(path):
            available[label] = path
    if len(available) == 1:
        return False
    options = list(available)
    preferred = st.session_state.get("selected_transcript_variant", "Canonical")
    widget_key = _transcript_variant_key(lesson_dir)
    choice = st.selectbox(
        "Transcript version", options, index=options.index(preferred) if preferred in options else 0,
        key=widget_key, on_change=_choose_transcript_variant, args=(widget_key,),
    )
    path = available[choice]
    if choice == "Canonical":
        return False
    if not path:
        canonical = transcript_persistence.read_committed_revision(lesson_dir)
        cache = st.session_state.get("deepseek_utterances") or {}
        turns = group_turns(st.session_state.get("lesson_words") or [])
        refined = [dict(t, text=cache.get(make_utterance_key(t["source"], t["start"], t["end"], t["text"]), t["text"])) for t in turns]
        text = f"Variant: legacy DeepSeek refinement\nSource revision: {canonical.get('revision', 'legacy')}\n\n" + transcript_persistence.format_transcript(refined)
    else:
        try:
            with open(path, encoding="utf-8") as file:
                text = file.read()
        except OSError:
            st.warning("This transcript version could not be read.")
            return True
    st.markdown(f'<div class="transcript-pane">{html.escape(text).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
    st.download_button("Download transcript version", text, file_name=os.path.basename(path) if path else "transcript_refined.txt", mime="text/plain")
    return True


def _render_transcript_pane():
    snapshot = collect_raw_transcript_snapshot()
    words = snapshot["consensus_words"] if snapshot["consensus_words"] else snapshot["raw_dg"]
    turns = snapshot["turns"]
    interim = snapshot["interim"]
    if not turns and not interim:
        st.caption("The lesson transcript will appear here. Timestamps and speakers come from the two microphones.")
        return
    shown = visible_sources()
    # Shallow copy turns so legacy DeepSeek utterance overrides never mutate the shared raw snapshot.
    visible_turns = [dict(t) for t in turns if t["source"] in shown]
    if snapshot.get("source_variant") == chrome_stt.LOCAL:
        st.caption("Chrome local · approximate result times")
        copy_text = transcript_persistence.format_transcript(visible_turns)
        if copy_text.strip():
            b64 = base64.b64encode(copy_text.encode()).decode("ascii")
            st.markdown('<div class="transcript-header-bar"><button type="button" id="copy-transcript-btn" '
                        f'class="copy-transcript-btn" data-b64="{b64}">Copy transcript</button></div>',
                        unsafe_allow_html=True)
        st.markdown(live_workspace.render_live_transcript_html(
            visible_turns, {key: value for key, value in interim.items() if key in shown},
            get_current_lesson_identity()["lesson_key"], copy_text,
            revision=snapshot.get("revision", ""),
            local_transcript=True,
        ), unsafe_allow_html=True)
        return

    # DeepSeek utterance consensus: when toggled on, reconcile turns using DeepSeek
    if deepseek_consensus_is_on():
        try:
            cached_utts = st.session_state.get("deepseek_utterances") or {}
            for t in visible_turns:
                utt_id = make_utterance_key(t["source"], t["start"], t["end"], t["text"])
                if utt_id in cached_utts:
                    t["text"] = cached_utts[utt_id]
                    t["words"] = None
                    t["deepseek_finalized"] = True
                else:
                    t["deepseek_finalized"] = False
        except Exception as e:
            log_event("deepseek_consensus_render_error", error=str(e))

    variant = "DeepSeek refinement" if any(t.get("deepseek_finalized") for t in visible_turns) else "Canonical consensus"
    source_revision = snapshot.get("revision", "")
    raw_transcript = f"Variant: {variant}\nSource revision: {source_revision}\n\n" + build_transcript_text(visible_turns)
    b64_transcript = base64.b64encode(raw_transcript.encode("utf-8")).decode("ascii") if visible_turns else ""
    copy_bar = (
        f'<div class="transcript-header-bar">'
        f'<button type="button" id="copy-transcript-btn" class="copy-transcript-btn" '
        f'data-b64="{b64_transcript}" title="Copy full transcript to clipboard">'
        f'📋 Copy transcript</button></div>'
    ) if visible_turns else ""

    # Previously generated results stay visible when paid requests are disabled.
    if not (live_feedback_is_on() or live_feedback_engaged()):
        blocks = [
            _turn_html(
                t["source"],
                t["start"],
                t["text"],
                words=t.get("words"),
                unprocessed_deepseek=deepseek_consensus_is_on() and not t.get("deepseek_finalized"),
            )
            for t in visible_turns
        ]
        for source in ("student", "teacher"):
            if source in shown and interim.get(source):
                blocks.append(_turn_html(source, None, interim[source], interim=True))
        if not blocks:
            _render_empty_filter_note(turns, visible_turns)
            return
        if copy_bar:
            st.markdown(copy_bar, unsafe_allow_html=True)
        st.markdown(f'<div class="transcript-pane">{"".join(blocks)}</div>',
                    unsafe_allow_html=True)
        return

    sentences = split_sentences(words, LIVE_FEEDBACK_SOURCE)
    # Index EVERY sentence, not just the settled ones, or a sentence goes
    # unmarked for exactly the seconds it is in flight and the grey "being
    # checked" state is never seen - it appears already green or red.
    word_to_sentence = index_words_to_sentences(sentences)
    sentences_by_id = {sentence["id"]: sentence for sentence in sentences}
    feedback = st.session_state.live_feedback
    in_flight = set(st.session_state.live_feedback_futures)

    blocks = [
        _turn_html(
            turn["source"],
            turn["start"],
            turn["text"],
            segments=turn_segments(turn, word_to_sentence, sentences_by_id,
                                   feedback, in_flight),
            words=turn.get("words"),
            unprocessed_deepseek=deepseek_consensus_is_on() and not turn.get("deepseek_finalized"),
        )
        for turn in visible_turns
    ]
    for source in ("student", "teacher"):
        if source in shown and interim.get(source):
            blocks.append(_turn_html(source, None, interim[source], interim=True))

    if not blocks:
        _render_empty_filter_note(turns, visible_turns)
        return
    if copy_bar:
        st.markdown(copy_bar, unsafe_allow_html=True)
    st.markdown(f'<div class="transcript-pane">{"".join(blocks)}</div>',
                unsafe_allow_html=True)


def _render_empty_filter_note(turns, visible_turns):
    hidden = len(turns) - len(visible_turns)
    st.caption(f"Nothing from this speaker yet ({hidden} turn(s) hidden by the display filter).")


def _render_live_counts():
    if not (live_feedback_is_on() or live_feedback_engaged() or st.session_state.get("live_feedback")):
        return
    checked, flagged, running, skipped = live_feedback_counts()
    paused = not live_feedback_is_on() and not running
    bits = [f"paused · {checked} checked" if paused else f"{checked} checked"]
    if flagged:
        bits.append(f'<span class="flagged">{flagged} flagged</span>')
    if running:
        bits.append(f"{running} analysing")
    if skipped:
        bits.append(f"{skipped} too short")
    if st.session_state.live_feedback_errors:
        bits.append(f"{st.session_state.live_feedback_errors} failed")
    st.markdown(f'<div class="fb-counts">{" · ".join(bits)}</div>', unsafe_allow_html=True)


def _poll_background_jobs_tick():
    """Check background jobs on the Streamlit thread and rerun only on completion or stage change."""
    changed = False

    for kind in BACKGROUND_JOB_LABELS:
        changed = _poll_background_job(kind) or changed
    status_path = _pipeline_progress_path()
    if status_path:
        try:
            with open(status_path, encoding="utf-8") as f:
                current_step = f.read().strip()
            if current_step != st.session_state.get("full_pipeline_last_status"):
                st.session_state.full_pipeline_last_status = current_step
                changed = True
        except OSError:
            pass

    retro = st.session_state.get("retrospective_run")
    retro_active = bool(
        retro and not retro.get("is_complete") and st.session_state.get("live_feedback_run_id")
    )
    if retro_active or st.session_state.get("live_feedback_futures"):
        before_done = sum(1 for f in (st.session_state.get("live_feedback_futures") or {}).values() if f.done())
        was_complete = bool(retro and retro.get("is_complete"))
        drain_live_feedback()
        if retro_active:
            dispatch_retrospective_queue()
        after_retro = st.session_state.get("retrospective_run")
        now_complete = bool(after_retro and after_retro.get("is_complete"))
        if (before_done > 0 and retro_active) or (not was_complete and now_complete):
            changed = True

    if st.session_state.get("deepseek_utterance_futures"):
        drain_deepseek_utterances()

    capture = live_runtime.capture_from_event(st.session_state.get("capture_ref") or {})
    if capture and capture.state in ("recording", "paused"):
        autosave_lesson()
    recording_busy = live_runtime.get_active_session() is not None
    if recording_busy != st.session_state.get("recording_busy", False):
        st.session_state.recording_busy = recording_busy
        changed = True

    if st.session_state.get("workspace_view") == "Full tools" and (not capture or capture.chrome is None):
        live_scope = _paid_authorization("live_feedback")
        utterance_scope = _paid_authorization("utterances")
        if _paid_request_allowed(live_scope) or _paid_request_allowed(utterance_scope):
            snapshot = collect_raw_transcript_snapshot()
            words = snapshot["consensus_words"] or snapshot["raw_dg"]
            now_audio = newest_word_end(words)
            if live_scope:
                boundary = now_audio - LIVE_SETTLE_SECONDS
                dispatch_live_feedback(settled_sentences(split_sentences(words, LIVE_FEEDBACK_SOURCE), boundary), snapshot["turns"])
            if utterance_scope:
                dispatch_deepseek_utterances(
                    snapshot["turns"], snapshot["raw_dg"], snapshot["raw_gl"], snapshot["raw_aai"], now_audio
                )

    if changed:
        try:
            st.rerun(scope="app")
        except TypeError:
            st.rerun()


def _collect_live_health_snapshot():
    state = st.session_state.get("lesson_state", "idle")
    capture_ref = st.session_state.get("capture_ref") or {}
    session = live_runtime.capture_from_event(capture_ref)
    closed = live_runtime.capture_from_event(capture_ref, closed=True)
    tracks_info = {}
    providers_info = []
    finalization = st.session_state.get("recording_finalization") or {}
    audio_seconds = audio_mb = age = None
    save_error = st.session_state.get("transcript_save_error") or ""
    if session:
        manager = live_runtime.get_provider_manager()
        with manager.lock, session.lock:
            state = session.state
            now = perf_counter()
            age = now - (session.last_resumed_perf or session.started_perf)
            audio_seconds = session.get_audio_clock()
            for src, track in session.tracks.items():
                writer = track.recorder
                tracks_info[src] = {
                    "error": writer.error, "samples": track.samples_received,
                    "bytes": writer.bytes_written, "writer_drops": writer.dropped_chunks,
                    "arrival_age": now - track.last_chunk_at,
                }
            audio_mb = sum(t["bytes"] for t in tracks_info.values()) / (1024 ** 2)
            if session.chrome is not None:
                for src, data in session.chrome.health.items():
                    providers_info.append({
                        "provider": "Chrome local", "track": src,
                        "active": data["state"] == "Listening locally",
                        "connecting": data["state"] in ("Starting locally", "Restarting locally"),
                        "error": data.get("error") if data["state"] == "Transcription unavailable" else None,
                        "retries": data["restarts"], "bytes_sent": 0, "events": data["finals"],
                        "diagnostics": dict(data),
                    })
            for key, name, streamers in (
                ("deepgram", "Deepgram", manager.deepgram_streamers),
                ("gladia", "Gladia", manager.gladia_streamers),
                ("assemblyai", "AssemblyAI", manager.assemblyai_streamers),
            ):
                for src, streamer in streamers.items():
                    snap = streamer.snapshot()
                    providers_info.append({
                        "provider": name, "track": src, "active": bool(streamer.is_active),
                        "connecting": bool(streamer.is_connecting), "error": snap.get("error"),
                        "retries": manager.reconnect_counts.get(key, 0),
                        "bytes_sent": snap.get("bytes_sent_total", 0),
                        "events": snap.get("transcript_events_received", 0),
                    })
    elif closed:
        state = closed.state
        finalization = closed.last_finalization_result or finalization
        if closed.transcript_save_error:
            save_error = "Final transcript or export could not be saved."

    mode_capture = session or closed
    missing_keys = [] if (mode_capture and mode_capture.chrome is not None) else [
        name for name in ("DEEPGRAM_API_KEY", "REPLICATE_API_TOKEN") if not os.environ.get(name)
    ]
    if not deepseek_api_key():
        missing_keys.append("DEEPSEEK_API_KEY")
    return live_workspace.evaluate_live_health(
        lesson_state=state, tracks_info=tracks_info, providers_info=providers_info,
        missing_keys=missing_keys, identity=get_current_lesson_identity(),
        picker_student=st.session_state.get("student_name") or "",
        autosave_clock=st.session_state.get("autosave_last_clock"),
        audio_seconds=audio_seconds, audio_mb=audio_mb, recording_age=age,
        transcript_save_error=save_error, finalization=finalization,
        deferred_job=next(iter((st.session_state.get("completed_background_jobs") or {}).values()), None),
    )


def render_live_health_button():
    health = _collect_live_health_snapshot()
    st.markdown(live_workspace.render_live_health_button_html(health), unsafe_allow_html=True)


def render_live_critical_banner():
    health = _collect_live_health_snapshot()
    banner_html = live_workspace.render_live_critical_banner_html(health)
    if banner_html:
        st.markdown(banner_html, unsafe_allow_html=True)


def _collect_live_warning_badges():
    """Return concise warning badges for Full tools status bar."""
    warnings = []
    session = live_runtime.get_active_session()
    if session and session.state in ("recording", "paused"):
        for src, track in session.tracks.items():
            if getattr(track.recorder, "error", None):
                warnings.append(f"Audio save error ({src})")
        pm = live_runtime.get_provider_manager()
        for provider_name, streamers in (
            ("Deepgram", pm.deepgram_streamers),
            ("Gladia", pm.gladia_streamers),
            ("AssemblyAI", pm.assemblyai_streamers),
        ):
            for src, streamer in streamers.items():
                snap = streamer.snapshot()
                if snap.get("error"):
                    warnings.append(f"{provider_name} {src} disconnected")
    missing_keys = []
    if not os.environ.get("DEEPGRAM_API_KEY"):
        missing_keys.append("DEEPGRAM_API_KEY")
    if not os.environ.get("REPLICATE_API_TOKEN"):
        missing_keys.append("REPLICATE_API_TOKEN")
    if not deepseek_api_key():
        missing_keys.append("DEEPSEEK_API_KEY")
    if missing_keys:
        warnings.append(f"Missing: {', '.join(missing_keys)}")
    return warnings


def render_status_bar():
    state = st.session_state.lesson_state
    state_labels = {
        "idle": "No lesson",
        "recording": "Recording",
        "paused": "Paused",
        "ended": "Lesson ended",
    }
    parts = [f'<span class="state {state}">{state_labels.get(state, state)}</span>']
    identity = get_current_lesson_identity()
    student = identity.get("student")
    picker_student = lesson_library.clean_student_name(st.session_state.get("student_name") or "")
    if state == "idle" and student:
        parts.append(f"<span><b>{html.escape(student)}</b> next</span>")
    elif student and state != "idle":
        parts.append(f"<span><b>{html.escape(student)}</b></span>")
        if picker_student and picker_student.casefold() != student.casefold():
            parts.append(
                f'<span class="status-next" title="Selected student for next recording">'
                f'Next rec: {html.escape(picker_student)}</span>'
            )
    lesson_dir = st.session_state.get("lesson_dir")
    if lesson_dir:
        parts.append(f"<span>{html.escape(os.path.basename(lesson_dir))}</span>")
    if st.session_state.get("autosave_last_clock"):
        parts.append(f"<span>Saved {st.session_state.autosave_last_clock}</span>")
    recording = lesson_recording_status()
    if recording:
        seconds, megabytes = recording
        parts.append(
            f"<span>Audio {_format_clock(seconds)} ({megabytes:.1f} MB)</span>"
        )
    for warning in _collect_live_warning_badges():
        parts.append(f'<span class="status-warn">{html.escape(warning)}</span>')
    deferred = st.session_state.get("deferred_completed_job")
    if deferred:
        folder_name = os.path.basename(os.path.normpath(deferred.get("lesson_dir") or ""))
        parts.append(
            f'<span class="status-next">Job ready: {html.escape(folder_name)}</span>'
        )
    st.markdown(f'<div class="lesson-status">{"".join(parts)}</div>', unsafe_allow_html=True)


if hasattr(st, "fragment"):
    render_live_transcript_fragment = st.fragment(run_every=0.5)(_render_live_transcript_pane)
    render_transcript_fragment = st.fragment(run_every=0.5)(_render_transcript_pane)
    # Slower: glanceable counters, health indicator, and Full tools status bar.
    render_live_counts_fragment = st.fragment(run_every=1.0)(_render_live_counts)
    render_live_health_fragment = st.fragment(run_every=1.0)(render_live_health_button)
    render_live_critical_banner_fragment = st.fragment(run_every=1.0)(render_live_critical_banner)
    render_status_bar_fragment = st.fragment(run_every=1.0)(render_status_bar)
    render_background_job_watcher_fragment = st.fragment(run_every=1.0)(_poll_background_jobs_tick)
else:
    render_live_transcript_fragment = _render_live_transcript_pane
    render_transcript_fragment = _render_transcript_pane
    render_live_counts_fragment = _render_live_counts
    render_live_health_fragment = render_live_health_button
    render_live_critical_banner_fragment = render_live_critical_banner
    render_status_bar_fragment = render_status_bar
    render_background_job_watcher_fragment = _poll_background_jobs_tick


# ---------------------------------------------------------------------------
# Loading a past lesson
#
# Everything after the microphones works off files in the lesson folder, so a
# lesson from any earlier session can be put back into that state and carried
# through the same pipeline: Deepgram for both speakers, Whisper for the
# student, DeepSeek to reconcile them.
# ---------------------------------------------------------------------------
def load_lesson_into_session(lesson_dir):
    """Open a past lesson: transcript on screen, audio ready to send.

    The lesson goes into the 'ended' state, which is what it is — nothing is
    live. Autosave only runs while recording or paused, so merely looking at a
    lesson never rewrites it.
    """
    tracks = lesson_library.lesson_tracks(lesson_dir)
    words = load_lesson_words(lesson_dir)
    feedback, windows, snapshot = load_lesson_feedback(lesson_dir)

    st.session_state.capture_ref = {}
    st.session_state.recording_finalization = None
    st.session_state.transcript_save_error = ""
    st.session_state.selected_transcript_variant = "Canonical"
    st.session_state.pop(_transcript_variant_key(lesson_dir), None)
    st.session_state.lesson_dir = lesson_dir
    st.session_state.lesson_state = "ended"
    st.session_state.lesson_loaded = True
    st.session_state.lesson_words = words
    saved = transcript_persistence.load_committed_transcript_snapshot(lesson_dir)
    st.session_state.lesson_words_deepgram = saved["words"]
    st.session_state.lesson_words_gladia = saved["words_gladia"]
    st.session_state.lesson_words_assemblyai = saved["words_assemblyai"]
    st.session_state.lesson_context_bound_key = None
    st.session_state.inspection_snapshot_cache = None
    st.session_state.inspection_page = 1
    st.session_state.cached_lessons_list = None
    st.session_state.source_offsets = {}
    st.session_state.lesson_started_at = None
    st.session_state.lesson_active_seconds = int(saved.get("audio_clock_s") or max((w.get("end") or 0.0 for w in words), default=0))
    st.session_state.autosave_last_at = None
    st.session_state.autosave_last_clock = None

    # Results on screen belong to whichever lesson was open before. Drop them
    # rather than show one lesson's transcript under another's name.
    st.session_state.replicate_transcript = ""
    st.session_state.replicate_error = ""
    st.session_state.synthesis_transcript = ""
    st.session_state.synthesis_error = ""
    st.session_state.deepgram_batch_error = ""
    st.session_state.deepgram_batch_note = ""
    st.session_state.replicate_audio_path = tracks.get("student") or tracks.get("teacher")

    # Load DeepSeek utterances if previously computed and saved
    deepseek_path = os.path.join(lesson_dir, "deepseek_utterances.json")
    if os.path.exists(deepseek_path):
        try:
            with open(deepseek_path, "r", encoding="utf-8") as f:
                d_data = json.load(f)
            st.session_state.deepseek_utterances = d_data.get("utterances", {})
        except Exception:
            st.session_state.deepseek_utterances = {}
    else:
        st.session_state.deepseek_utterances = {}

    reset_live_feedback()
    st.session_state.live_feedback = feedback
    st.session_state.live_feedback_windows = windows or ([[0.0, None]] if feedback else [])
    if snapshot:
        st.session_state.retrospective_run = snapshot
    log_event(
        "lesson_loaded",
        lesson_dir=lesson_dir,
        words=len(words),
        tracks=sorted(tracks),
        feedback=len(feedback),
    )


def create_lesson_from_uploads(files, name, speakers_map=None):
    """Write uploaded audio into a new folder under audio/, return its path.
    Files belonging to the same speaker are concatenated consecutively."""
    speakers_map = speakers_map or {}
    safe = "".join(c for c in (name or "").strip() if c.isalnum() or c in " -_").strip()
    folder = safe or f"lesson_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    lesson_dir = os.path.join(AUDIO_DIR, folder)
    suffix = 1
    while os.path.exists(lesson_dir):
        lesson_dir = os.path.join(AUDIO_DIR, f"{folder}_{suffix}")
        suffix += 1
    os.makedirs(lesson_dir, exist_ok=True)

    try:
        from pydub import AudioSegment
        import io
        has_pydub = True
    except ImportError:
        has_pydub = False

    if not has_pydub:
        for upload in files:
            target = os.path.join(lesson_dir, os.path.basename(upload.name))
            with open(target, "wb") as f:
                f.write(upload.getbuffer())
            log_event("lesson_upload_saved", path=target, bytes=os.path.getsize(target))
        return lesson_dir

    by_speaker = {"student": [], "teacher": []}
    for upload in files:
        speaker = speakers_map.get(upload.name, "student")
        by_speaker[speaker].append(upload)
        
    for speaker, spk_files in by_speaker.items():
        if not spk_files:
            continue
            
        # Fast path: single file for this speaker.
        # DO NOT decode, re-encode, or convert to uncompressed WAV!
        # Write the uploaded bytes directly to preserve compressed formats (ogg, mp3, m4a, etc.).
        if len(spk_files) == 1:
            upload = spk_files[0]
            ext = os.path.splitext(upload.name)[1].lower() or ".wav"
            target = os.path.join(lesson_dir, f"{speaker}{ext}")
            with open(target, "wb") as f:
                f.write(upload.getbuffer())
            log_event("lesson_upload_saved", path=target, bytes=os.path.getsize(target))
            continue

        combined = None
        for upload in spk_files:
            ext = os.path.splitext(upload.name)[1].lower().lstrip(".")
            format = "mp4" if ext in ("m4a", "mp4") else ext
            buf = io.BytesIO(upload.getbuffer())
            try:
                audio = AudioSegment.from_file(buf, format=format)
                if combined is None:
                    combined = audio
                else:
                    combined += audio
            except Exception as e:
                log_event("audio_concat_error", error=str(e), file=upload.name)
                # Fallback to direct save
                target = os.path.join(lesson_dir, f"{speaker}_{os.path.basename(upload.name)}")
                with open(target, "wb") as f:
                    f.write(upload.getbuffer())
                
        if combined is not None:
            try:
                combined = combined.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            except Exception:
                pass
            target = os.path.join(lesson_dir, f"{speaker}.wav")
            combined.export(target, format="wav")
            log_event("lesson_upload_saved", path=target, bytes=os.path.getsize(target))
            
    return lesson_dir


def start_deepgram_batch(lesson_dir, tracks):
    st.session_state.deepgram_batch_error = ""
    st.session_state.deepgram_batch_note = ""
    submit_background_job("deepgram_batch", lesson_dir, tracks=dict(tracks))


def render_load_lesson(hidden=False):
    """Pick a past lesson, or bring one in, and open it in the app."""
    st.caption(
        "Opens a lesson saved under audio/ — its transcript on screen, its audio "
        "ready for Deepgram or Replicate below. Any folder in audio/ counts, so a "
        "lesson recorded elsewhere can simply be dropped in."
    )
    live = st.session_state.lesson_state in ("recording", "paused")
    if live:
        st.info("A lesson is in progress. End it before loading another.")

    if hidden and st.session_state.get("cached_lessons_list") is not None:
        lessons = st.session_state.cached_lessons_list
    else:
        lessons = lesson_library.list_lessons(AUDIO_DIR)
        st.session_state.cached_lessons_list = lessons
    if not lessons:
        st.caption("No lessons in audio/ yet.")
    else:
        by_dir = {entry["dir"]: entry for entry in lessons}
        choices = [entry["dir"] for entry in lessons]
        current = st.session_state.get("lesson_dir")
        selected = st.selectbox(
            "Lesson",
            choices,
            index=choices.index(current) if current in choices else 0,
            format_func=lambda d: lesson_library.describe_lesson(by_dir[d]),
            key="load_lesson_choice",
        )
        entry = by_dir[selected]
        if not entry["tracks"]:
            st.caption(
                "No audio in this folder — the saved transcript can be read and "
                "synthesised, but not re-transcribed."
            )
        col_load1, col_load2 = st.columns(2)
        with col_load1:
            if st.button("Load lesson", type="primary", disabled=live):
                load_lesson_into_session(selected)
                st.rerun()
        with col_load2:
            pipeline_busy = st.session_state.full_pipeline_future is not None
            if st.button(
                "Load & Transcribe (Full Pipeline)",
                disabled=live or not entry["tracks"] or pipeline_busy,
                help="Loads this existing lesson and transcribes its audio files directly through the Full Pipeline.",
            ):
                load_lesson_into_session(selected)
                tracks = lesson_library.lesson_tracks(selected)
                if tracks:
                    st.session_state.full_pipeline_error = ""
                    st.session_state.full_pipeline_note = ""
                    submit_background_job("full_pipeline", selected, tracks=dict(tracks))
                st.rerun()
        if st.session_state.get("lesson_loaded") and current == selected:
            st.success(f"Loaded — {len(st.session_state.lesson_words)} words on screen above.")

    st.markdown("**Bring in a lesson from elsewhere**")
    uploads = st.file_uploader(
        "Audio files",
        type=sorted(ext.lstrip(".") for ext in LESSON_AUDIO_EXTS),
        accept_multiple_files=True,
        help="Upload one or more files. Use the checkboxes to label the speaker for each file.",
        key="lesson_upload_files",
    )
    upload_speakers = {}
    if uploads:
        st.markdown("**Assign speakers (default: Student)**")
        for upload in uploads:
            is_teacher = st.checkbox(f"'{upload.name}' is Teacher", key=f"is_teacher_{upload.name}")
            upload_speakers[upload.name] = "teacher" if is_teacher else "student"

    folder_name = st.text_input(
        "Folder name (optional)",
        placeholder="e.g. maria lesson 4",
        key="lesson_upload_name",
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Create lesson from these files", disabled=live or not uploads):
            new_dir = create_lesson_from_uploads(uploads, folder_name, upload_speakers)
            load_lesson_into_session(new_dir)
            st.rerun()
    with c2:
        running = st.session_state.full_pipeline_future is not None
        if st.button("Create and transcribe (Full Pipeline)", type="primary", disabled=live or not uploads or running):
            new_dir = create_lesson_from_uploads(uploads, folder_name, upload_speakers)
            load_lesson_into_session(new_dir)
            tracks = lesson_library.lesson_tracks(new_dir)
            if tracks:
                st.session_state.full_pipeline_error = ""
                st.session_state.full_pipeline_note = ""
                submit_background_job("full_pipeline", new_dir, tracks=dict(tracks))
            else:
                st.session_state.full_pipeline_error = "Could not identify valid audio tracks. Ensure you include 'student' or 'teacher' in filenames, or upload exactly one file."
                st.session_state.full_pipeline_note = ""
            st.rerun()

    if st.session_state.full_pipeline_future is not None:
        status_msg = "Running full pipeline (Deepgram, Gladia, AssemblyAI -> Consensus -> DeepSeek). This will take a few minutes..."
        status_path = _pipeline_progress_path()
        if status_path:
            if os.path.exists(status_path):
                try:
                    with open(status_path, "r", encoding="utf-8") as f:
                        current_step = f.read().strip()
                        if current_step:
                            status_msg = f"{current_step}\n\n(Full pipeline: Deepgram, Gladia, AssemblyAI -> Consensus -> DeepSeek)"
                except Exception:
                    pass
        st.info(status_msg)
    if st.session_state.full_pipeline_error:
        st.error(st.session_state.full_pipeline_error)
    if st.session_state.full_pipeline_note:
        st.success(st.session_state.full_pipeline_note)


def render_deepgram_batch(lesson_dir, tracks):
    """Transcribe a loaded lesson's saved audio with pre-recorded models.

    This is the step that gives an imported lesson everything a live one has:
    both speakers, word-level confidence, and the files the rest of the page
    reads.
    """
    if lesson_dir and _chrome_lesson(lesson_dir):
        st.caption("Chrome local lesson · saved audio and transcript stay available for local review.")
        return
    st.markdown("#### Audio Transcription (Pre-recorded)")
    st.caption(
        "Transcribe the saved audio tracks for this lesson using the full multi-provider "
        "pipeline (Deepgram + Gladia + AssemblyAI -> Consensus -> DeepSeek) or Deepgram alone."
    )
    running_dg = st.session_state.deepgram_batch_future is not None
    running_full = st.session_state.full_pipeline_future is not None
    any_running = running_dg or running_full
    have_key = bool(os.environ.get("DEEPGRAM_API_KEY"))
    if not lesson_dir:
        st.caption("This file is not in a lesson folder, so there is nothing to pair it with.")
    elif not tracks:
        st.caption("No audio tracks found in this lesson folder.")
    else:
        st.caption("Audio tracks found: " + ", ".join(
            f"{source} ({os.path.basename(path)})" for source, path in sorted(tracks.items())
        ))
    if not have_key:
        st.warning("DEEPGRAM_API_KEY is not set — add it to the environment to enable this.")

    c_btn1, c_btn2, c_btn3 = st.columns([2, 2, 1])
    with c_btn1:
        if st.button(
            "Transcribe lesson (Full Pipeline)",
            type="primary",
            disabled=any_running or not tracks or not have_key,
            help=None if tracks else "Needs a lesson folder with student and/or teacher audio.",
            key="btn_full_pipeline_loaded",
        ):
            st.session_state.full_pipeline_error = ""
            st.session_state.full_pipeline_note = ""
            submit_background_job("full_pipeline", lesson_dir, tracks=dict(tracks))
            st.rerun()
    with c_btn2:
        if st.button(
            "Transcribe lesson (Deepgram only)",
            disabled=any_running or not tracks or not have_key,
            help=None if tracks else "Needs a lesson folder with student and/or teacher audio.",
            key="btn_deepgram_only_loaded",
        ):
            start_deepgram_batch(lesson_dir, tracks)
            st.rerun()
    with c_btn3:
        if any_running:
            if st.button("Cancel / Reset", key="btn_cancel_pipeline"):
                for kind in ("full_pipeline", "deepgram_batch"):
                    job = (st.session_state.get("background_jobs") or {}).get(kind)
                    if job:
                        job["cancelled"].set()
                        job["future"].cancel()
                st.rerun()

    if running_full:
        status_msg = "Running full pipeline (Deepgram, Gladia, AssemblyAI -> Consensus -> DeepSeek)..."
        status_path = _pipeline_progress_path()
        if status_path:
            if os.path.exists(status_path):
                try:
                    with open(status_path, "r", encoding="utf-8") as f:
                        cs = f.read().strip()
                        if cs:
                            status_msg = f"{cs}\n\n(Full pipeline: Deepgram, Gladia, AssemblyAI -> Consensus -> DeepSeek)"
                except Exception:
                    pass
        st.info(status_msg)
    if running_dg:
        st.info("Deepgram transcription running... a full lesson takes a few minutes per track.")
    if st.session_state.full_pipeline_error:
        st.error(st.session_state.full_pipeline_error)
    if st.session_state.full_pipeline_note:
        st.success(st.session_state.full_pipeline_note)
    if st.session_state.deepgram_batch_error:
        st.error(st.session_state.deepgram_batch_error)
    if st.session_state.deepgram_batch_note:
        st.success(st.session_state.deepgram_batch_note)


# ---------------------------------------------------------------------------
# Student picker
#
# Chosen before recording starts, because it decides where the lesson is
# written. A name typed once is kept in outputs/students.json and comes back as
# a dropdown entry, so the common case is one click.
# ---------------------------------------------------------------------------
NEW_STUDENT_OPTION = "+ New student…"


def add_student_from_input():
    """Add the typed name to the roster and select it."""
    typed = (st.session_state.get("student_new_name") or "").strip()
    if not typed:
        return
    roster, cleaned = lesson_library.add_student(typed)
    st.session_state.student_roster = roster
    st.session_state.student_name = cleaned
    # The selectbox reads its own key ahead of any index, so the new name has
    # to be written there or the box springs back to "+ New student…".
    st.session_state.student_choice = cleaned
    log_event("student_added", student=cleaned, roster_size=len(roster))


def render_student_picker():
    """Whose lesson the next recording belongs to."""
    live = st.session_state.lesson_state in ("recording", "paused")
    roster = st.session_state.student_roster
    test_entry = next((s for s in roster if s.lower() == "test"), None)
    if test_entry and (not roster or roster[0].lower() != "test"):
        roster = [test_entry] + [s for s in roster if s != test_entry]
        st.session_state.student_roster = roster
    options = roster + [NEW_STUDENT_OPTION]
    if "student_choice" not in st.session_state and options:
        st.session_state.student_choice = options[0]
    pick_col, add_col = st.columns([2, 3])
    with pick_col:
        choice = st.selectbox(
            "Student",
            options,
            key="student_choice",
            disabled=live,
            help=(
                "New lessons are saved to a folder named for the student and the "
                "date. Loading or transcribing an older lesson is unaffected."
            ),
        )
    if choice != NEW_STUDENT_OPTION:
        st.session_state.student_name = choice
        return
    st.session_state.student_name = ""
    with add_col:
        entry_col, button_col = st.columns([3, 1])
        with entry_col:
            st.text_input(
                "New student name",
                key="student_new_name",
                placeholder="e.g. Maria Silva",
                disabled=live,
                label_visibility="visible",
            )
        with button_col:
            st.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
            st.button("Add", disabled=live, on_click=add_student_from_input)
    if not roster:
        st.caption(
            "No students saved yet. Add one and it will be here next time — "
            "without a name, lessons keep the old lesson_<date> folder name."
        )


def render_after_lesson():
    st.markdown("### After the lesson — student error analysis")
    st.caption(
        "Two independent ASR viewpoints on the same lesson, each with full confidence "
        "data: Deepgram over both microphones, Whisper over the student alone. DeepSeek "
        "reconciles them below. A lesson recorded live already has the Deepgram side; "
        "one loaded from disk gets it here."
    )
    audio_files = list_lesson_audio()
    if not audio_files:
        st.caption(
            "No student audio yet. End a lesson, or load a past one above, and its "
            "audio will appear here."
        )
        return

    default_index = 0
    preferred = st.session_state.get("replicate_audio_path")
    if preferred in audio_files:
        default_index = audio_files.index(preferred)
    selected = st.selectbox(
        "Student audio",
        audio_files,
        index=default_index,
        format_func=lambda p: os.path.relpath(p, AUDIO_DIR),
    )
    st.session_state.replicate_audio_path = selected
    if selected and os.path.exists(selected):
        st.audio(selected)

    lesson_dir = lesson_dir_for_audio(selected)
    tracks = lesson_library.lesson_tracks(lesson_dir) if lesson_dir else {}
    render_deepgram_batch(lesson_dir, tracks)
    if lesson_dir and _chrome_lesson(lesson_dir):
        return

    st.markdown("#### Student only — Whisper large-v3 (Replicate)")
    saved_transcript = replicate_transcript_path(selected)
    existing_transcript = ""
    if os.path.exists(saved_transcript):
        try:
            with open(saved_transcript, "r", encoding="utf-8") as f:
                existing_transcript = f.read().strip()
        except Exception:
            existing_transcript = ""

    running = st.session_state.replicate_future is not None
    if st.button(
        "Transcribe student audio (Whisper large-v3)",
        type="primary",
        disabled=running or not selected,
    ):
        st.session_state.replicate_error = ""
        st.session_state.replicate_transcript = ""
        submit_background_job("replicate", lesson_dir, audio_path=selected)
        st.rerun()

    if running:
        st.info("Replicate transcription running... this can take a few minutes for a whole lesson.")

    display_transcript = existing_transcript
    if display_transcript:
        st.markdown("#### Student transcript (segment confidence included)")
        rendered_lines = [
            f"<p>{html.escape(line)}</p>"
            for line in display_transcript.splitlines()
            if line.strip()
        ]
        st.markdown(
            f'<div class="transcript-pane">{"".join(rendered_lines)}</div>',
            unsafe_allow_html=True,
        )

    lesson_words = load_lesson_words(lesson_dir) if lesson_dir else []
    deepgram_text = build_deepgram_confidence_transcript(lesson_words) if lesson_words else ""
    bundle = build_synthesis_bundle(lesson_dir, selected)
    stem = os.path.basename(lesson_dir) if lesson_dir else os.path.splitext(os.path.basename(selected))[0]

    # ── DeepSeek synthesis: the single deliverable ──────────────────────────
    # This synthesised transcript is the one output that matters — both
    # speakers, as close to the real utterances as possible, student errors
    # preserved. The raw ASR viewpoints below it are optional intermediates.
    st.markdown("#### Synthesised transcript — the final output")
    st.caption(
        "DeepSeek reconciles the Deepgram and Whisper viewpoints into one "
        "most-likely verbatim transcript, keeping both speakers. The student's "
        "own language errors are preserved for analysis — only ASR uncertainty "
        "is resolved."
    )
    saved_synthesis = synthesis_transcript_path(selected)
    existing_synthesis = ""
    if os.path.exists(saved_synthesis):
        try:
            with open(saved_synthesis, "r", encoding="utf-8") as f:
                existing_synthesis = f.read().strip()
        except Exception:
            existing_synthesis = ""

    synth_running = st.session_state.synthesis_future is not None
    if not deepseek_api_key():
        st.warning("DEEPSEEK_API_KEY is not set — add it to the environment to enable synthesis.")
    if st.button(
        "Synthesise best transcript (DeepSeek)",
        disabled=synth_running or not bundle or not deepseek_api_key(),
        help=None if bundle else "Needs at least one ASR viewpoint (run the live lesson and/or Whisper first).",
    ):
        st.session_state.synthesis_error = ""
        st.session_state.synthesis_transcript = ""
        submit_background_job("synthesis", lesson_dir, audio_path=selected)
        st.rerun()

    if synth_running:
        st.info("DeepSeek synthesis running... reconciling both viewpoints can take a minute.")

    display_synthesis = existing_synthesis
    if display_synthesis:
        rendered_lines = [
            f"<p>{html.escape(line)}</p>"
            for line in display_synthesis.splitlines()
            if line.strip()
        ]
        st.markdown(
            f'<div class="transcript-pane">{"".join(rendered_lines)}</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download synthesised transcript",
            display_synthesis,
            file_name=f"{stem}_synthesis.txt",
            mime="text/plain",
            type="primary",
        )

    # ── Optional: the raw ASR viewpoints the synthesis was built from ───────
    if deepgram_text or display_transcript or bundle:
        with st.expander("Optional: intermediate ASR viewpoints", expanded=False):
            st.caption(
                "Not needed for normal use — these are the raw inputs the "
                "synthesis reconciles. Kept here in case you want to inspect them."
            )
            col_dg, col_wh, col_bundle = st.columns(3)
            with col_dg:
                if deepgram_text:
                    st.download_button(
                        "Deepgram live (word confidence)",
                        deepgram_text,
                        file_name=f"{stem}_deepgram_confidence.txt",
                        mime="text/plain",
                    )
                else:
                    st.caption("No live transcript for this file.")
            with col_wh:
                if display_transcript:
                    st.download_button(
                        "Whisper student (segment confidence)",
                        display_transcript,
                        file_name=f"{stem}_whisper_confidence.txt",
                        mime="text/plain",
                    )
                else:
                    st.caption("Run the Whisper transcription first.")
            with col_bundle:
                if bundle:
                    st.download_button(
                        "Combined bundle (TXT)",
                        build_bundle_text(bundle, deepgram_text, display_transcript),
                        file_name=f"{stem}_synthesis_bundle.txt",
                        mime="text/plain",
                    )
                else:
                    st.caption("Bundle appears once a viewpoint exists.")


BACKGROUND_JOB_LABELS = {
    "deepgram_batch": "Deepgram batch", "full_pipeline": "Full pipeline",
    "replicate": "Whisper (Replicate)", "synthesis": "DeepSeek synthesis",
}


def _audio_input_identity(path):
    try:
        info = os.stat(path)
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    except OSError:
        return None


def _run_background_job(worker, args, kwargs, inputs, cancelled):
    if cancelled.is_set():
        return {"ok": False, "error": "Cancelled"}
    if any(signature is None or _audio_input_identity(path) != signature for path, signature in inputs.items()):
        return {"ok": False, "error": "The selected audio changed before the job started."}
    return worker(*args, **kwargs)


def _chrome_lesson(lesson_dir):
    return (lesson_library.read_lesson_meta(lesson_dir).get("transcription_engine") == chrome_stt.LOCAL
            or transcript_persistence.read_committed_revision(lesson_dir).get("source_variant") == chrome_stt.LOCAL)


def submit_background_job(kind, lesson_dir, *, tracks=None, audio_path=None):
    jobs = st.session_state.setdefault("background_jobs", {})
    if kind in jobs:
        return
    job_id = uuid.uuid4().hex
    cancelled = threading.Event()
    target = os.path.realpath(lesson_dir) if lesson_dir else None
    audio = os.path.realpath(audio_path) if audio_path else None
    paths = list((tracks or {}).values()) + ([audio] if audio else [])
    if (target and _chrome_lesson(target)) or any(_chrome_lesson(os.path.dirname(os.path.realpath(path))) for path in paths):
        st.session_state[f"{kind}_error"] = "Cloud audio jobs are unavailable for a Chrome local lesson."
        return
    if tracks is not None:
        tracks = {source: os.path.realpath(path) for source, path in tracks.items()}
    source = transcript_persistence.read_committed_revision(target) if target else {}
    paths = list((tracks or {}).values()) or ([audio] if audio else [])
    inputs = {path: _audio_input_identity(path) for path in paths}
    kwargs = {}
    if kind == "full_pipeline":
        worker, args = run_full_pipeline_job, (target, tracks, cancelled, job_id)
    elif kind == "deepgram_batch":
        worker, args = run_deepgram_batch_job, (target, tracks, cancelled)
    elif kind == "replicate":
        worker, args = run_replicate_job, (audio,)
    else:
        worker, args = run_deepseek_job, (target, audio)
        if source:
            kwargs["views"] = {
                "deepgram_live": source["words"], "gladia_live": source["words_gladia"],
                "assemblyai_live": source["words_assemblyai"], "live_consensus": source["words_consensus"],
            }
            kwargs["source_revision"] = source["revision"]
        kwargs["cancelled"] = cancelled
    future = BACKGROUND_EXECUTOR.submit(_run_background_job, worker, args, kwargs, inputs, cancelled)
    jobs[kind] = {
        "id": job_id, "kind": kind, "lesson_dir": target, "lesson_id": source.get("lesson_id") or target,
        "audio_path": audio, "tracks": tracks, "model": DEEPSEEK_MODEL if kind in ("synthesis", "full_pipeline") else None,
        "submission_revision": source.get("revision"), "input_identity": inputs,
        "cancelled": cancelled, "future": future,
    }
    st.session_state[f"{kind}_future"] = future


def _poll_background_job(kind):
    field = f"{kind}_future"
    future = st.session_state.get(field)
    if future is None or not future.done():
        return False
    st.session_state[field] = None
    job = (st.session_state.get("background_jobs") or {}).pop(kind, None)
    try:
        result = future.result()
    except concurrent.futures.CancelledError:
        result = {"ok": False, "error": "Cancelled"}
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    job = job or {
        "id": uuid.uuid4().hex, "kind": kind, "lesson_dir": result.get("lesson_dir"),
        "audio_path": result.get("audio_path"),
    }
    completed = st.session_state.setdefault("completed_background_jobs", {})
    completed[job["id"]] = {
        "kind": kind, "lesson_dir": job.get("lesson_dir"), "audio_path": job.get("audio_path"),
        "lesson_id": job.get("lesson_id"), "ok": bool(result.get("ok")), "error": result.get("error"),
        "revision": result.get("revision"),
    }
    return True


def _is_recording_or_paused():
    if st.session_state.get("lesson_state") in ("recording", "pausing", "paused", "finalizing"):
        return True
    return live_runtime.get_active_session() is not None


def _pipeline_progress_path():
    job = (st.session_state.get("background_jobs") or {}).get("full_pipeline")
    return os.path.join(job["lesson_dir"], f"status-{job['id']}.txt") if job else None


def render_completed_jobs():
    jobs = st.session_state.get("completed_background_jobs") or {}
    if not jobs:
        return
    if _is_recording_or_paused() and st.session_state.get("workspace_view") == "Live teaching":
        return
    with st.expander(f"Background results ({len(jobs)})", expanded=False):
        for job_id, job in list(jobs.items()):
            target = job["lesson_dir"] or job["audio_path"] or ""
            label = BACKGROUND_JOB_LABELS[job["kind"]]
            st.caption(f"{label} — {os.path.basename(target)}")
            if not job["ok"]:
                st.error(job["error"] or "Job failed.")
            elif job["lesson_dir"] and os.path.isdir(job["lesson_dir"]):
                if st.button("Open result", key=f"open_{job_id}", disabled=_is_recording_or_paused()):
                    load_lesson_into_session(job["lesson_dir"])
                    st.session_state.selected_transcript_variant = {
                        "deepgram_batch": "Deepgram batch", "full_pipeline": "Full pipeline consensus",
                        "synthesis": "DeepSeek synthesis",
                    }.get(job["kind"], "Canonical")
                    if job["audio_path"]:
                        st.session_state.replicate_audio_path = job["audio_path"]
                    st.session_state.workspace_view = "Full tools"
                    st.rerun()
            if st.button("Dismiss", key=f"dismiss_{job_id}"):
                jobs.pop(job_id, None)
                st.rerun()



def _build_cached_inspection_snapshot(words, turns, revision=None):
    prompt = (
        st.session_state.get("saved_live_feedback_prompt")
        or DEFAULT_LIVE_FEEDBACK_PROMPT
    ).strip() or DEFAULT_LIVE_FEEDBACK_PROMPT
    cached_fb = st.session_state.get("live_feedback") or {}
    if not revision:
        revision = hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest()
    cache_key = (
        st.session_state.get("lesson_dir"),
        revision,
        hashlib.sha256(json.dumps(cached_fb, sort_keys=True).encode()).hexdigest(),
        hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12],
    )
    cached = st.session_state.get("inspection_snapshot_cache")
    if cached and cached.get("key") == cache_key:
        return cached["snapshot"]

    snapshot = create_retrospective_snapshot(
        words=words,
        turns=turns,
        system_prompt=prompt,
        model=DEEPSEEK_LIVE_MODEL,
        max_calls=None,
        source=LIVE_FEEDBACK_SOURCE,
        min_words=LIVE_MIN_WORDS,
        low_confidence_threshold=LIVE_LOW_CONFIDENCE,
        source_labels=SOURCE_LABELS,
    )
    if cached_fb:
        for item in snapshot["items"]:
            sid = item["sentence_id"]
            if sid in cached_fb:
                fb = cached_fb[sid]
                status = fb.get("status")
                if status == "ok":
                    item["status"] = fb.get("verdict", "ok")
                    item["result"] = fb
                elif status == "skipped":
                    item["status"] = "skipped"
                    item["result"] = fb
                elif status == "error":
                    item["status"] = "error"
                    item["result"] = fb
                    item["error"] = fb.get("error")
                elif status == "retry":
                    item["status"] = "retry"
                    item["result"] = fb
        snapshot["feedback"] = dict(cached_fb)
    st.session_state.inspection_snapshot_cache = {"key": cache_key, "snapshot": snapshot}
    return snapshot


# ---------------------------------------------------------------------------
def render_deepseek_inspection_window(raw_snapshot=None):
    with st.expander("DeepSeek sentence-by-sentence feedback & inspection", expanded=False):
        if raw_snapshot is not None:
            words = raw_snapshot["consensus_words"] if raw_snapshot["consensus_words"] else raw_snapshot["raw_dg"]
            turns = raw_snapshot["turns"]
        else:
            words = collect_lesson_words()
            turns = None
        if not words and st.session_state.get("lesson_dir"):
            words = resolve_lesson_words(st.session_state.lesson_dir)
            turns = None

        snapshot = st.session_state.get("retrospective_run")
        if not snapshot and words:
            if turns is None:
                turns = group_turns(words)
            snapshot = _build_cached_inspection_snapshot(words, turns, (raw_snapshot or {}).get("revision"))

        if not snapshot or not snapshot.get("items"):
            st.caption("No student sentences available in the current lesson.")
            return

        btn_col, stat_col = st.columns([2, 5])
        with btn_col:
            is_recording = _is_recording_or_paused()
            is_running = bool(st.session_state.get("live_feedback_futures")) or (
                snapshot and not snapshot.get("is_complete") and bool(st.session_state.get("live_feedback_run_id"))
            )
            has_key = bool(deepseek_api_key())
            if st.button(
                "⏳ Analysing..." if is_running else "🔄 Re-analyse all sentences",
                disabled=is_recording or is_running or not has_key,
                help=(
                    "Disabled during recording"
                    if is_recording
                    else ("Needs DEEPSEEK_API_KEY" if not has_key else "Run sentence-by-sentence analysis with DeepSeek on this lesson.")
                ),
                key="btn_reanalyse_inspection",
            ):
                trigger_reanalyse_all()
                st.rerun()
            saved_run = st.session_state.get("retrospective_run")
            if saved_run and not saved_run.get("is_complete") and not _paid_authorization("retrospective"):
                if st.button("Resume saved analysis", disabled=is_recording or not has_key, key="resume_retrospective"):
                    resume_retrospective()
                    st.rerun()

        with stat_col:
            items = snapshot.get("items", [])
            total = len(items)
            issues = sum(1 for it in items if it.get("status") == "issue")
            clean = sum(1 for it in items if it.get("status") == "ok")
            skipped = sum(1 for it in items if it.get("status") == "skipped")
            pending = sum(1 for it in items if it.get("status") in ("pending", "retry"))
            errors = sum(1 for it in items if it.get("status") in ("error", "failed"))
            omitted = sum(1 for it in items if it.get("status") == "omitted_cap")

            metric_parts = [
                f"**Total**: {total}",
                f'<span style="color:#d9381e; font-weight:600;">Issues: {issues}</span>' if issues else "Issues: 0",
                f'<span style="color:#1b7f3b; font-weight:600;">Clean: {clean}</span>' if clean else "Clean: 0",
                f"Skipped: {skipped}" if skipped else None,
                f'<span style="color:#005fb8; font-weight:600;">Pending: {pending}</span>' if pending else None,
                f'<span style="color:#b00020; font-weight:600;">Failed: {errors}</span>' if errors else None,
                f"Capped: {omitted}" if omitted else None,
            ]
            st.markdown(" · ".join(p for p in metric_parts if p is not None), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Export for Advisor Agent")
        md_export = format_inspection_markdown(snapshot)
        exp_col1, exp_col2 = st.columns([1, 1])
        with exp_col1:
            st.download_button(
                "📥 Download Markdown Log",
                data=md_export,
                file_name=f"deepseek_sentences_{snapshot.get('run_id', 'export')}.md",
                mime="text/markdown",
                key="dl_inspection_md",
            )
        with exp_col2:
            st.download_button(
                "📥 Download JSON Export",
                data=format_inspection_json(snapshot),
                file_name=f"deepseek_sentences_{snapshot.get('run_id', 'export')}.json",
                mime="application/json",
                key="dl_inspection_json",
            )

        with st.expander("📋 Copyable Markdown log for prompting review", expanded=False):
            st.text_area(
                "Markdown Log",
                value=md_export,
                height=220,
                key="txt_inspection_md",
            )

        st.markdown("---")
        st.markdown("#### Sentence Breakdown")

        insp_options = ["All", "Issues only", "Clean only", "Skipped only", "Errors only"]
        saved_insp = st.session_state.get("saved_inspection_filter", "All")
        filter_choice = st.radio(
            "Filter sentences",
            insp_options,
            index=insp_options.index(saved_insp) if saved_insp in insp_options else 0,
            horizontal=True,
            key="inspection_filter",
        )
        if filter_choice != st.session_state.get("saved_inspection_filter"):
            st.session_state.saved_inspection_filter = filter_choice
            st.session_state.inspection_page = 1

        filtered_items = []
        for it in items:
            st_val = it.get("status")
            if filter_choice == "Issues only" and st_val != "issue":
                continue
            if filter_choice == "Clean only" and st_val != "ok":
                continue
            if filter_choice == "Skipped only" and st_val != "skipped":
                continue
            if filter_choice == "Errors only" and st_val not in ("error", "failed"):
                continue
            filtered_items.append(it)

        if not filtered_items:
            st.caption(f"No sentences match the filter '{filter_choice}'.")
            return

        if "inspection_page_size_widget" not in st.session_state:
            st.session_state.inspection_page_size_widget = st.session_state.get(
                "inspection_page_size", live_workspace.DEFAULT_INSPECTOR_PAGE_SIZE
            )
        page_size = st.selectbox(
            "Rows per page",
            list(live_workspace.INSPECTOR_PAGE_SIZE_OPTIONS),
            key="inspection_page_size_widget",
        )
        st.session_state.inspection_page_size = page_size

        page_items, current_page, total_pages, start_row, end_row = live_workspace.paginate_items(
            filtered_items,
            page=st.session_state.get("inspection_page", 1),
            page_size=page_size,
        )
        st.session_state.inspection_page = current_page

        nav_prev, nav_info, nav_next = st.columns([1, 3, 1])
        with nav_prev:
            if st.button("← Previous", disabled=current_page <= 1, key="btn_insp_prev"):
                st.session_state.inspection_page = max(1, current_page - 1)
                st.rerun()
        with nav_info:
            st.caption(
                f"Showing {start_row}–{end_row} of {len(filtered_items)} matching sentences "
                f"(Page {current_page} of {total_pages}; exports above include all {total} sentences)."
            )
        with nav_next:
            if st.button("Next →", disabled=current_page >= total_pages, key="btn_insp_next"):
                st.session_state.inspection_page = min(total_pages, current_page + 1)
                st.rerun()

        for it in page_items:
            idx = it.get("index")
            start = it.get("start", 0.0)
            mins = int(start // 60)
            secs = int(start % 60)
            clock = f"{mins:02d}:{secs:02d}"
            text = it.get("text", "")
            status = it.get("status", "unknown")
            payload = it.get("payload") or {}
            context = payload.get("context") or []
            uncertain = payload.get("uncertain_words") or []
            res = it.get("result") or {}

            if status == "issue":
                badge = f'<span style="background-color:#ffebe9; color:#cf222e; padding:2px 8px; border-radius:12px; font-weight:600; font-size:12px; border:1px solid #ff818266;">ISSUE: {html.escape(res.get("label", "Grammar issue"))}</span>'
            elif status == "ok":
                badge = '<span style="background-color:#dafbe1; color:#1a7f37; padding:2px 8px; border-radius:12px; font-weight:600; font-size:12px; border:1px solid #4ac26b66;">CLEAN</span>'
            elif status == "skipped":
                reason = res.get("reason", "too short")
                badge = f'<span style="background-color:#f6f8fa; color:#57606a; padding:2px 8px; border-radius:12px; font-size:12px; border:1px solid #d0d7de;">SKIPPED ({html.escape(reason)})</span>'
            elif status in ("pending", "retry"):
                badge = f'<span style="background-color:#ddf4ff; color:#0969da; padding:2px 8px; border-radius:12px; font-size:12px; border:1px solid #54aeff66;">IN PROGRESS (attempt {it.get("attempts", 0)})</span>'
            else:
                badge = f'<span style="background-color:#ffebe9; color:#cf222e; padding:2px 8px; border-radius:12px; font-size:12px;">FAILED</span>'

            with st.container():
                st.markdown(
                    f"**#{idx}** `[{clock}]` {badge} &nbsp; **\"{html.escape(text)}\"**",
                    unsafe_allow_html=True,
                )
                if status == "issue":
                    card_bits = []
                    quoted = res.get("quoted_span")
                    repl = res.get("replacement")
                    rewrite = res.get("rewrite") or next(iter(res.get("rewrites") or []), "")
                    expl = res.get("explanation")
                    if quoted and repl:
                        card_bits.append(f"**Correction**: <span style=\"color:#cf222e; text-decoration:line-through;\">{html.escape(quoted)}</span> &rarr; <span style=\"color:#1a7f37; font-weight:600;\">{html.escape(repl)}</span>")
                    elif rewrite:
                        card_bits.append(f"**Suggested sentence**: <span style=\"color:#1a7f37; font-weight:600;\">{html.escape(rewrite)}</span>")
                    if expl:
                        card_bits.append(f"**Explanation**: *{html.escape(expl)}*")
                    st.markdown("<br>".join(card_bits), unsafe_allow_html=True)
                elif status in ("error", "failed"):
                    st.caption(f"Error: {it.get('error') or res.get('error')}")

                if context:
                    ctx_str = " | ".join(f"**{html.escape(c.get('speaker', 'Teacher'))}**: {html.escape(c.get('text', ''))}" for c in context)
                    st.caption(f"Context: {ctx_str}")
                if uncertain:
                    st.caption(f"Uncertain ASR words: {', '.join(uncertain)}")

                with st.expander("Show sent payload & model response", expanded=False):
                    p_col, r_col = st.columns([1, 1])
                    with p_col:
                        st.caption("Payload sent to DeepSeek:")
                        st.json(payload)
                    with r_col:
                        st.caption("DeepSeek response:")
                        st.json(res if res else {"status": status, "error": it.get("error")})
                st.markdown("<div style='margin-bottom:8px; border-bottom:1px solid #ececec;'></div>", unsafe_allow_html=True)


def _toggle_workspace_view():
    current = st.session_state.get("workspace_view", live_workspace.DEFAULT_WORKSPACE_VIEW)
    target = "Full tools" if current == "Live teaching" else "Live teaching"
    st.session_state.workspace_view = target
    st.session_state.workspace_view_choice = target
    for kind in ("live_feedback", "utterances"):
        scope = _paid_authorization(kind)
        if scope:
            scope.suspend(target == "Live teaching")
    if target == "Full tools":
        st.session_state.full_tools_visited = True


def render_lesson_context_popover(identity, student_context):
    """Collapsed-by-default floating popover for editing focus areas, objective, and reading notes."""
    focus_key, obj_key = _lesson_context_widget_keys(identity)
    current_focus = live_workspace.normalize_focus_areas(
        st.session_state.get("active_lesson_focus")
    )
    current_objective = live_workspace.normalize_objective(
        st.session_state.get("active_lesson_objective")
    )

    with st.popover("Context", use_container_width=True):
        student_label = identity.get("student") or "Unassigned"
        lesson_label = identity.get("lesson_name") or "Pre-recording draft"
        st.markdown(f"**Lesson context** — {student_label} (`{lesson_label}`)")
        chosen_focus = st.multiselect(
            "Focus areas",
            list(live_workspace.FOCUS_AREA_OPTIONS),
            default=current_focus,
            key=focus_key,
            on_change=on_lesson_context_changed,
            kwargs={"focus_key": focus_key, "obj_key": obj_key},
            help="Select one or more focus areas for this lesson.",
        )
        st.session_state.active_lesson_focus = live_workspace.normalize_focus_areas(chosen_focus)

        edited_objective = st.text_input(
            "Lesson objective",
            value=current_objective,
            key=obj_key,
            max_chars=live_workspace.MAX_OBJECTIVE_CHARS,
            placeholder="e.g. Practice IELTS Part 2 fluency and past-tense accuracy",
            on_change=on_lesson_context_changed,
            kwargs={"focus_key": focus_key, "obj_key": obj_key},
            help="Editable before recording, during recording, and while paused.",
        )
        st.session_state.active_lesson_objective = live_workspace.normalize_objective(edited_objective)

        if st.button(
            "Refresh notes",
            key="btn_refresh_lesson_context",
            help="Reload student notes and prior findings from disk",
        ):
            st.session_state.lesson_context_refresh_nonce = (
                st.session_state.get("lesson_context_refresh_nonce", 0) + 1
            )
            st.rerun()

        st.markdown(
            live_workspace.render_live_context_summary_html(
                identity=identity,
                focus_areas=st.session_state.active_lesson_focus,
                objective=st.session_state.active_lesson_objective,
                student_context=student_context,
            ),
            unsafe_allow_html=True,
        )


def render_compact_toolbar_header(identity, student_context, active_view):
    """Single compact horizontal Row 1 toolbar: Student picker + Context + Full tools + ASR health."""
    live = st.session_state.lesson_state in ("recording", "paused")
    roster = st.session_state.student_roster
    test_entry = next((s for s in roster if s.lower() == "test"), None)
    if test_entry and (not roster or roster[0].lower() != "test"):
        roster = [test_entry] + [s for s in roster if s != test_entry]
        st.session_state.student_roster = roster
    options = roster + [NEW_STUDENT_OPTION]
    if "student_choice" not in st.session_state and options:
        st.session_state.student_choice = options[0]

    student_col, ctx_col, nav_col, health_col = st.columns([2.4, 0.9, 1.0, 0.75])
    with student_col:
        choice = st.selectbox(
            "Next recording student",
            options,
            key="student_choice",
            disabled=live,
            label_visibility="collapsed",
            help=(
                "Student for the next recording. Loading an older lesson keeps that lesson's own student."
            ),
        )
    with ctx_col:
        render_lesson_context_popover(identity, student_context)
    with nav_col:
        btn_label = "Full tools" if active_view == "Live teaching" else "← Live"
        st.button(
            btn_label,
            key="btn_toggle_workspace_view",
            on_click=_toggle_workspace_view,
            use_container_width=True,
            help="Switch between the compact Live teaching workspace and Full tools",
        )
    with health_col:
        render_live_health_fragment()

    if choice != NEW_STUDENT_OPTION:
        st.session_state.student_name = choice
        return

    st.session_state.student_name = ""
    entry_col, button_col = st.columns([3, 1])
    with entry_col:
        st.text_input(
            "New student name",
            key="student_new_name",
            placeholder="New student name (e.g. Maria Silva)",
            disabled=live,
            label_visibility="collapsed",
        )
    with button_col:
        st.button("Add", disabled=live, on_click=add_student_from_input, use_container_width=True)


def render_live_teaching_workspace():
    """Viewport-constrained Live teaching panels: Transcript (60%) + Divider + Feedback (40%)."""
    with st.container(key="live_transcript_panel"):
        st.markdown(
            '<div class="live-panel-bar">'
            '<div class="live-panel-title">Live transcript</div>'
            '<div class="live-panel-actions">'
            '<button type="button" id="follow-live-toggle-btn" class="live-toolbar-btn is-following" '
            'aria-pressed="true" aria-label="Follow live transcript" '
            'title="Follow live speech automatically (click to pause/resume)">● Follow</button>'
            '<button type="button" id="copy-lesson-context-btn" class="live-toolbar-btn" '
            'aria-label="Copy lesson context" '
            'title="Copy objective, focus, student context, and complete settled transcript as Markdown">'
            'Copy</button>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        render_live_transcript_fragment()

    with st.container(key="live_divider_host"):
        st.markdown(live_workspace.render_live_split_divider_html(), unsafe_allow_html=True)

    with st.container(key="live_feedback_panel"):
        monitor_ui.render(get_current_lesson_identity(), deepseek_api_key())


def _sync_transcript_filter():
    val = st.session_state.get("transcript_filter")
    if val in ("Both", "Student only", "Teacher only"):
        st.session_state.saved_transcript_filter = val


def render_full_tools_workspace():
    """Preserves all existing transcript filters, legacy DeepSeek workflows, and post-lesson tools."""
    st.markdown("### Transcript")
    filter_col, consensus_col, live_col, note_col = st.columns([2, 2, 2, 2])
    with filter_col:
        filter_options = ["Both", "Student only", "Teacher only"]
        saved_filter = st.session_state.get("saved_transcript_filter", "Both")
        chosen_filter = st.radio(
            "Show on screen",
            filter_options,
            index=filter_options.index(saved_filter) if saved_filter in filter_options else 0,
            key="transcript_filter",
            horizontal=True,
            on_change=_sync_transcript_filter,
        )
        st.session_state.saved_transcript_filter = chosen_filter
    with consensus_col:
        _has_deepseek = bool(deepseek_api_key())
        st.toggle(
            "DeepSeek utterance consensus",
            value=bool(st.session_state.get("deepseek_consensus_switch", False)),
            key="deepseek_consensus_on",
            disabled=not _has_deepseek,
            on_change=mirror_deepseek_consensus_switch,
            help=(
                "Uses DeepSeek to reconcile candidate words and probabilities from Deepgram, "
                "Gladia, and AssemblyAI into the most likely verbatim utterances. "
                "Toggle off to use the deterministic consensus algorithm."
                if _has_deepseek
                else "Needs DEEPSEEK_API_KEY in the environment."
            ),
        )
    with live_col:
        _has_deepseek = bool(deepseek_api_key())
        st.toggle(
            "Live language feedback",
            value=bool(st.session_state.get("live_feedback_switch", False)),
            key="live_feedback_on",
            disabled=not _has_deepseek,
            on_change=mirror_live_feedback_switch,
            help=(
                "Sends each student sentence spoken while this is on to DeepSeek. "
                "Underline shows the state: grey while checking, green if clean, red "
                "if an error was found — hover a red one for the fix. Single-word "
                "replies (\"Yeah.\") are not sent, so they stay unmarked."
                if _has_deepseek
                else "Needs DEEPSEEK_API_KEY in the environment."
            ),
        )
        render_live_counts_fragment()
    with note_col:
        st.caption("Display only — both microphones always record, transcribe, and save to the lesson file.")
    if not _render_saved_transcript_variant():
        render_transcript_fragment()
    install_feedback_popup()

    st.markdown("---")
    render_after_lesson()

    with st.expander("Diagnostics", expanded=False):
        active_sess = live_runtime.get_active_session()
        pm = live_runtime.get_provider_manager()
        diag = {
            "lesson_state": st.session_state.lesson_state,
            "lesson_dir": st.session_state.get("lesson_dir"),
            "workspace_view": st.session_state.get("workspace_view"),
            "deepgram_key_present": bool(os.environ.get("DEEPGRAM_API_KEY")),
            "gladia_key_present": bool(os.environ.get("GLADIA_API_KEY")),
            "assemblyai_key_present": bool(os.environ.get("ASSEMBLYAI_API_KEY")),
            "replicate_key_present": bool(os.environ.get("REPLICATE_API_TOKEN")),
            "deepseek_key_present": bool(deepseek_api_key()),
            "deepseek_model": DEEPSEEK_MODEL,
            "deepseek_live_model": DEEPSEEK_LIVE_MODEL,
            "deepseek_consensus_on": st.session_state.get("deepseek_consensus_on", False),
            "deepseek_utterances_cached": len(st.session_state.get("deepseek_utterances") or {}),
            "deepseek_utterances_in_flight": len(st.session_state.get("deepseek_utterance_futures") or {}),
            "live_feedback_on": st.session_state.live_feedback_on,
            "live_feedback_calls": st.session_state.live_feedback_calls,
            "live_feedback_errors": st.session_state.live_feedback_errors,
            "live_feedback_cached": len(st.session_state.live_feedback),
            "live_feedback_in_flight": len(st.session_state.live_feedback_futures),
            "reconnect_counts": pm.reconnect_counts,
            "python_executable": sys.executable,
        }
        if active_sess:
            diag["active_session"] = {
                "capture_mode": active_sess.capture_mode,
                "audio_clock_s": round(active_sess.get_audio_clock(), 2),
                "tracks": {
                    src: {
                        "samples": t.samples_received,
                        "last_seq": t.last_seq,
                        "dropped": t.dropped_chunks,
                        "duplicates": t.duplicate_chunks,
                    }
                    for src, t in active_sess.tracks.items()
                },
            }
        for source, streamer in pm.deepgram_streamers.items():
            snap = streamer.snapshot()
            diag[f"{source}_deepgram_stream"] = {
                "active": streamer.is_active,
                "error": snap["error"],
                "bytes_sent": snap["bytes_sent_total"],
                "chunks_received": snap["chunks_received"],
                "transcript_events": snap["transcript_events_received"],
                "sample_rate": snap["sample_rate"],
            }
        for source, streamer in pm.gladia_streamers.items():
            snap = streamer.snapshot()
            diag[f"{source}_gladia_stream"] = {
                "active": streamer.is_active,
                "error": snap["error"],
                "bytes_sent": snap["bytes_sent_total"],
                "chunks_received": snap["chunks_received"],
                "transcript_events": snap["transcript_events_received"],
                "sample_rate": snap["sample_rate"],
            }
        st.json(diag)

    with st.expander("Live feedback prompt (editable)", expanded=False):
        current_prompt = st.session_state.saved_live_feedback_prompt
        is_legacy = is_legacy_feedback_prompt(current_prompt)
        if is_legacy:
            st.info(
                "ℹ️ **Legacy prompt format detected**: Your saved prompt uses the `rewrites` schema. "
                "The system supports this seamlessly, but you can upgrade to the span-level correction format "
                "(`quoted_span` / `replacement`) or reset to default."
            )
        st.caption(
            "System prompt for the live per-sentence check. The app parses the reply as "
            'JSON shaped {"verdict": "ok"|"issue", "label": ..., "explanation": ..., '
            '"quoted_span": ..., "replacement": ...} — saved to '
            f"{LIVE_FEEDBACK_PROMPT_PATH} and reused next time."
        )
        if "live_feedback_prompt" not in st.session_state:
            st.session_state.live_feedback_prompt = current_prompt
        st.text_area(
            "Prompt",
            key="live_feedback_prompt",
            height=320,
            on_change=persist_live_feedback_prompt,
            label_visibility="collapsed",
        )
        prompt_col, rerun_col, model_col = st.columns([1.4, 1, 1.6])
        with prompt_col:
            if is_legacy:
                btn_col1, btn_col2 = st.columns([1, 1])
                with btn_col1:
                    st.button("Reset default", on_click=reset_live_feedback_prompt_to_default)
                with btn_col2:
                    st.button("Migrate to span", on_click=reset_live_feedback_prompt_to_default)
            else:
                st.button("Reset to default", on_click=reset_live_feedback_prompt_to_default)
        with rerun_col:
            is_rec = st.session_state.lesson_state == "recording"
            is_running = bool(st.session_state.get("live_feedback_futures")) or (
                st.session_state.get("retrospective_run")
                and not st.session_state.retrospective_run.get("is_complete")
                and bool(st.session_state.get("live_feedback_run_id"))
            )
            has_key = bool(deepseek_api_key())
            if st.button(
                "⏳ Analysing..." if is_running else "Re-analyse all",
                disabled=is_rec or is_running or not has_key,
                help=(
                    "Disabled while recording is active."
                    if is_rec
                    else (
                        "Analysis in progress..."
                        if is_running
                        else ("Needs DEEPSEEK_API_KEY." if not has_key else "Send all student sentences sentence-by-sentence to DeepSeek using the edited prompt (max 400).")
                    )
                ),
            ):
                trigger_reanalyse_all()
                st.rerun()
        with model_col:
            st.caption(f"Model: `{DEEPSEEK_LIVE_MODEL}` (set DEEPSEEK_LIVE_MODEL to change)")

    render_deepseek_inspection_window(raw_snapshot=collect_raw_transcript_snapshot())


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render_app():
    init_session_state()
    for kind in BACKGROUND_JOB_LABELS:
        _poll_background_job(kind)

    active_view = st.session_state.get("workspace_view", live_workspace.DEFAULT_WORKSPACE_VIEW)
    if active_view not in live_workspace.WORKSPACE_VIEWS:
        active_view = live_workspace.DEFAULT_WORKSPACE_VIEW
    st.session_state.workspace_view = active_view
    st.session_state.workspace_view_choice = active_view
    if active_view == "Full tools":
        st.session_state.full_tools_visited = True

    # Widget callbacks and submitted values are available before rendering.
    selected = st.session_state.get("student_choice", "")
    st.session_state.student_name = "" if selected == NEW_STUDENT_OPTION else selected
    identity = get_current_lesson_identity()
    sync_lesson_context_for_identity(identity)
    student_context = get_cached_student_context(identity)

    is_live_view = active_view == "Live teaching"
    render_styles(is_live_view=is_live_view, hide_load_dock=is_live_view)

    # Fixed Slot 1: Compact shared toolbar (student picker, Lesson context popover, Full tools switch)
    with st.container(key="shared_header"):
        render_compact_toolbar_header(identity, student_context, active_view)

    # Fixed Slot 2: Single stable recorder outside view branches and timed fragments
    with st.container(key="recorder_host"):
        recorder_value = audio_recorder_component(
            key="audio_recorder",
            disable_start=not bool(st.session_state.get("student_name")) or bool(live_runtime.get_active_session()),
            student_name=st.session_state.get("student_name") or "",
            ingestion_url=f"http://{live_runtime.INGESTION_HOST}:{live_runtime.INGESTION_PORT}",
            capture_token=live_runtime.get_capture_token(),
            chrome_stt_enabled=chrome_stt.enabled(),
            chrome_punctuation_ready=chrome_stt.punctuation_ready(),
        )
        recorder_payload = parse_recorder_value(recorder_value)
        if recorder_payload:
            handle_recorder_event(recorder_payload)
            # Re-resolve identity/context if lesson_started or lesson_ended changed state
            identity = get_current_lesson_identity()
            sync_lesson_context_for_identity(identity)
            student_context = get_cached_student_context(identity)

    # Fixed Slot 3: Compact critical alerts + context strip (Live) OR full status bar (Full tools)
    with st.container(key="status_host"):
        if is_live_view:
            render_live_critical_banner_fragment()
            st.markdown(
                live_workspace.render_live_context_strip_html(
                    identity=identity,
                    focus_areas=st.session_state.get("active_lesson_focus") or [],
                    objective=st.session_state.get("active_lesson_objective") or "",
                    student_context=student_context,
                    picker_student=st.session_state.get("student_name") or "",
                ),
                unsafe_allow_html=True,
            )
        else:
            render_status_bar_fragment()
        render_completed_jobs()
        obsidian_dir = lesson_library.OBSIDIAN_STUDENTS_DIR
        try:
            if os.path.exists(obsidian_dir):
                os.listdir(obsidian_dir)
        except PermissionError:
            st.error(
                "⚠️ **macOS Permission Denied:** The app cannot access your Obsidian Vault at "
                f"`{obsidian_dir}`.\n\n"
                "This will prevent student names from loading and transcripts from syncing. "
                "Please grant the terminal you are using to run this app (e.g. Terminal, iTerm, or VSCode) "
                "access to the Documents folder in macOS **System Settings > Privacy & Security > Files and Folders**, "
                "then restart the app."
            )

    # Fixed Slot 4: Keyed load/upload dock stays mounted after first Full tools visit so
    # uploaded files, speaker checkboxes, and folder-name drafts survive view round trips.
    with st.container(key="full_tools_load_dock"):
        if st.session_state.get("full_tools_visited"):
            with st.expander(
                "Load a past lesson",
                expanded=st.session_state.lesson_state != "recording",
            ):
                render_load_lesson(hidden=is_live_view)

    # Fixed Slot 5: Active view branch
    with st.container(key="workspace_main"):
        if is_live_view:
            render_live_teaching_workspace()
        else:
            render_full_tools_workspace()

    # Fixed Slot 6: Lightweight timed watcher for background jobs (0px height in Live teaching)
    with st.container(key="bg_watcher_host"):
        render_background_job_watcher_fragment()


def _should_render_page():
    if os.environ.get("ESL_SKIP_AUTO_RENDER") == "1":
        return False
    if __name__ == "__main__":
        return True
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _should_render_page():
    render_app()
