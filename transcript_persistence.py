"""Atomic, revision-aware transcript snapshot persistence.

Eliminates in-place truncation of authoritative lesson files (`words_consensus.json`,
`words.json`, `transcript.txt`, etc.) and publishes a coherent set of words and text
through one authoritative revision file (`transcript_revision.json`).
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import math
import json
import os
import tempfile
import time
import uuid
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Optional

REVISION_FILE = "transcript_revision.json"

_LESSON_LOCKS_GUARD = threading.Lock()
_LESSON_LOCKS: dict[str, threading.RLock] = {}


def _get_lesson_lock(lesson_dir: str) -> threading.RLock:
    key = os.path.realpath(lesson_dir)
    with _LESSON_LOCKS_GUARD:
        lock = _LESSON_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LESSON_LOCKS[key] = lock
        return lock


@contextmanager
def _lesson_writer(lesson_dir):
    with _get_lesson_lock(lesson_dir):
        os.makedirs(lesson_dir, exist_ok=True)
        with open(os.path.join(lesson_dir, ".transcript.lock"), "a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(directory: str) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(
    target_path: str,
    data: bytes,
    validator: Optional[Callable[[bytes], None]] = None,
    prefix: str = ".atomic_",
) -> str:
    """Write bytes to a same-directory temp file, validate, fsync, and os.replace."""
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    if validator is not None:
        validator(data)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target_dir, prefix=prefix, suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if validator is not None:
            with open(tmp_path, "rb") as vf:
                written = vf.read()
            if written != data:
                raise IOError(f"Written bytes mismatch for {os.path.basename(target_path)}")
            validator(written)
        os.replace(tmp_path, target_path)
        _fsync_dir(target_dir)
        tmp_path = None
        return _sha256_bytes(data)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def atomic_write_text(
    target_path: str,
    text: str,
    validator: Optional[Callable[[str], None]] = None,
    prefix: str = ".atomic_",
) -> str:
    """Atomically write UTF-8 text via temp file + validation + os.replace."""
    data = text.encode("utf-8")

    def _validate_bytes(raw: bytes) -> None:
        decoded = raw.decode("utf-8")
        if validator is not None:
            validator(decoded)

    return atomic_write_bytes(target_path, data, validator=_validate_bytes, prefix=prefix)


def atomic_write_json(
    target_path: str,
    payload: Any,
    validator: Optional[Callable[[Any], None]] = None,
    indent: Optional[int] = None,
    default: Any = None,
    prefix: str = ".atomic_",
) -> str:
    """Atomically write JSON via temp file + parse/schema validation + os.replace."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, default=default)

    def _validate_text(text: str) -> None:
        parsed = json.loads(text)
        if validator is not None:
            validator(parsed)

    return atomic_write_text(target_path, serialized, validator=_validate_text, prefix=prefix)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def _validate_revision(payload):
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise ValueError("Unsupported transcript revision")
    if type(payload.get("revision")) is not int or payload["revision"] < 1:
        raise ValueError("Invalid revision number")
    if not isinstance(payload.get("transcript_text"), str):
        raise ValueError("Transcript text is missing")
    for key in ("words", "words_consensus", "words_gladia", "words_assemblyai", "segments"):
        rows = payload.get(key)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid transcript field: {key}")


def read_committed_revision(lesson_dir):
    if not lesson_dir:
        return {}
    payload = _read_json(os.path.join(lesson_dir, REVISION_FILE))
    try:
        _validate_revision(payload)
    except ValueError:
        return {}
    return payload


def publish_transcript_snapshot(
    lesson_dir, *, raw_dg=(), consensus_words=(), raw_gl=(), raw_aai=(),
    transcript_text="", lesson_id="", segments=(), audio_clock_s=None,
    observed_ns=None, final=False, expected_base_revision=None,
    source_variant="canonical_consensus", transcription=None,
):
    """Commit words, segment references and text together using one rename.

    Consumers read this detached JSON bundle. Root-level legacy files are
    exports and can be regenerated from a committed revision.
    """
    observed_ns = time.time_ns() if observed_ns is None else observed_ns
    with _lesson_writer(lesson_dir):
        previous = read_committed_revision(lesson_dir)
        current = previous.get("revision", 0)
        if previous.get("lesson_id") and lesson_id != previous["lesson_id"]:
            raise ValueError("Lesson identity does not match the committed transcript")
        if previous and previous.get("source_variant", "canonical_consensus") != source_variant:
            raise ValueError("Transcription engine does not match the committed transcript")
        stale = (
            (expected_base_revision is not None and current != expected_base_revision)
            or (previous.get("final") and not final)
            or (observed_ns <= previous.get("observed_ns", -1) and not (final and not previous.get("final")))
        )
        if stale:
            return {"ok": True, "skipped": True, "revision": current, "snapshot": previous}

        payload = {
            "schema_version": 2,
            "revision": current + 1,
            "lesson_id": lesson_id,
            "source_variant": source_variant,
            "observed_ns": observed_ns,
            "committed_at": datetime.now(timezone.utc).isoformat(),
            "audio_clock_s": audio_clock_s if audio_clock_s is not None and math.isfinite(audio_clock_s) else None,
            "final": final,
            "words": list(raw_dg),
            "words_consensus": list(consensus_words),
            "words_gladia": list(raw_gl),
            "words_assemblyai": list(raw_aai),
            "segments": list(segments),
            "transcript_text": f"Variant: {source_variant}\nRevision: {current + 1}\n\n{transcript_text}",
        }
        if transcription is not None:
            payload["transcription"] = transcription
        atomic_write_json(os.path.join(lesson_dir, REVISION_FILE), payload, validator=_validate_revision)
        return {"ok": True, "skipped": False, "revision": payload["revision"], "snapshot": payload}


def export_canonical_files(lesson_dir, snapshot, sync=None):
    """Refresh compatibility exports only while this snapshot is still current."""
    with _lesson_writer(lesson_dir):
        revision = snapshot["revision"]
        if read_committed_revision(lesson_dir).get("revision") != revision:
            return
        for key in ("words", "words_consensus", "words_gladia", "words_assemblyai"):
            if snapshot[key] or key in ("words", "words_consensus"):
                atomic_write_json(os.path.join(lesson_dir, f"{key}.json"), {
                    "version": 2, "revision": revision, "lesson_id": snapshot["lesson_id"],
                    "variant": snapshot.get("source_variant", "canonical_consensus") if key == "words_consensus" else key,
                    "words": snapshot[key],
                })
        text = snapshot["transcript_text"]
        atomic_write_text(os.path.join(lesson_dir, "transcript.txt"), text)
        if sync and sync(lesson_dir, text) is False:
            raise OSError("Obsidian could not write the canonical export")


def load_committed_transcript_snapshot(lesson_dir):
    """Read one coherent revision, with compatibility for pre-revision lessons."""
    committed = read_committed_revision(lesson_dir)
    if committed:
        return committed
    result = {"revision": 0}
    for key in ("words", "words_consensus", "words_gladia", "words_assemblyai"):
        value = _read_json(os.path.join(lesson_dir, f"{key}.json"))
        words = value.get("words", []) if isinstance(value, dict) else value
        result[key] = [word for word in words if isinstance(word, dict)] if isinstance(words, list) else []
    return result


def assign_segment_ids(turns, previous):
    """Keep segment IDs across provider revisions using speaker and audio range."""
    by_source = {}
    for index, old in enumerate(previous):
        by_source.setdefault(old["source"], []).append((index, old))
    for candidates in by_source.values():
        candidates.sort(key=lambda item: item[1]["start"])

    matches = []
    current = []
    for new_index, turn in enumerate(turns):
        start = turn["start"]
        end = turn.get("end", start)
        current.append({"source": turn["source"], "start": start, "end": end})
        for old_index, old in by_source.get(turn["source"], ()):
            if old["start"] > end + 0.4:
                break
            overlap = min(end, old["end"]) - max(start, old["start"])
            distance = abs(start - old["start"])
            if overlap > 0 or distance <= 0.4:
                matches.append((overlap, -distance, new_index, old_index))

    used = set()
    for _, _, new_index, old_index in sorted(matches, reverse=True):
        if old_index not in used and "id" not in current[new_index]:
            current[new_index]["id"] = previous[old_index]["id"]
            used.add(old_index)
    for segment in current:
        if "id" not in segment:
            segment["id"] = uuid.uuid4().hex
    return current


def format_transcript(turns):
    lines = []
    for turn in turns:
        seconds = max(0, int(turn["start"]))
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        stamp = f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
        if turn.get("timing") == "capture_clock_at_result_observation":
            stamp = f"≈{stamp}"
        lines.append(f"[{stamp}] {turn['source'].title()}: {turn['text']}")
    return "\n\n".join(lines) + "\n"
