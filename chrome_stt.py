"""Capture-scoped Chrome results. Times describe observation on the PCM clock."""

import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

CLOUD = "cloud_consensus"
LOCAL = "chrome_local"
TIMING = "capture_clock_at_result_observation"
WINDOW = 20
LOOKAHEAD = 4
STABLE_S = 2
ROOT = Path(__file__).resolve().parent / "components" / "local_speech_prototype"
MODEL = "sherpa-onnx-online-punct-en-2024-08-06"


def enabled():
    return os.environ.get("ESL_ENABLE_CHROME_STT", "1") != "0"


def punctuation_ready():
    folder = ROOT / ".punctuation"
    return all((folder / path).is_file() for path in (
        "venv/bin/python", f"{MODEL}/model.int8.onnx", f"{MODEL}/bpe.vocab",
    ))


def punctuation_marks(text):
    """Optional worker uses the prototype's pinned environment and word alignment."""
    if not punctuation_ready() or not isinstance(text, str) or not 0 < len(text) <= 12000:
        return []
    try:
        process = subprocess.run(
            [str(ROOT / ".punctuation/venv/bin/python"), str(ROOT / "punctuation.py"),
             str(ROOT / ".punctuation" / MODEL)],
            input=text, text=True, encoding="utf-8", capture_output=True, timeout=1.5, check=True,
        )
        return json.loads(process.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def presentation(text, marks):
    words = text.split()
    aligned = isinstance(marks, list) and len(words) == len(marks)
    lines, line = [], []
    for index, word in enumerate(words):
        mark = marks[index] if aligned and word[-1].isalnum() and marks[index] in (".", ",", "?") else ""
        line.append(word + mark)
        if len(line) >= 24 or (word + mark).endswith((".", "?", "!")):
            lines.append(" ".join(line))
            line.clear()
    if line:
        lines.append(" ".join(line))
    return lines


def turns(segments):
    return [dict(row, segment_id=row["id"]) for row in segments]


def evidence(segment, revision, provisional=False):
    """Final and draft windows share IDs so matching text is only analysed once."""
    words = segment["raw_text"].split()
    for offset in range(0, len(words), WINDOW):
        text = " ".join(words[offset:offset + WINDOW])
        yield {
            "sentence": f"{segment['id']}:{offset}", "segment": segment["id"],
            "source_variant": LOCAL, "timing": TIMING, "text": text,
            "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
            "speaker": segment["source"], "start": segment["start"], "end": segment["end"],
            "revision": revision, "uncertain": [], "confidence": None,
            "settled": True, "provisional": provisional,
        }


class Transcript:
    def __init__(self):
        self.epoch = 0
        self.fenced = False
        self.finals = {}
        self.pending = {}
        self.unconfirmed = []
        self.health = {}
        self.attempts = {}
        self.audio_starts = {}

    def reset_drafts(self):
        self.pending.clear()

    def segment(self, key, text, first, now):
        source, attempt, index = key
        return {
            "id": f"chrome:{source}:{attempt}:{index}", "source": source,
            "provider": LOCAL, "timing": TIMING, "start": first, "end": now,
            "raw_text": text, "attempt": attempt, "result_index": index,
        }

    def receive(self, body, clock, marks=()):
        source = body["source"]
        kind = body.get("kind")
        attempt = body.get("attempt")
        if type(attempt) is not int or not 0 < attempt <= 100000:
            raise ValueError("Invalid Chrome recognition attempt")
        health = self.health.setdefault(source, {"state": "Starting locally", "restarts": 0,
                                                  "finals": 0, "unconfirmed": 0, "errors": 0})
        if kind == "clear-interim":
            self.pending = {key: row for key, row in self.pending.items() if key[:2] != (source, attempt)}
            return False
        if kind == "diagnostic":
            event, code = body.get("event"), body.get("code")
            if event == "start-request":
                prior = self.attempts.get(source, 0)
                if attempt > prior:
                    self.attempts[source] = attempt
                    self.pending = {k: p for k, p in self.pending.items() if k[0] != source}
                health["state"] = "Starting locally"
            elif event == "audiostart":
                self.audio_starts[(source, attempt)] = clock
                health["state"] = "Listening locally"
            elif event == "retry-scheduled":
                health["state"] = "Restarting locally"
            elif event == "recognition-gap":
                health["restarts"] += 1
                gap = body.get("gap_ms")
                if type(gap) is int and 0 <= gap <= 120000:
                    health["last_gap_ms"] = gap
            elif event in ("track-error", "recognition-error", "drain-timeout", "delivery-error"):
                health["errors"] += 1
                health["error"] = code if isinstance(code, str) and code in {
                    "aborted", "no-speech", "network", "audio-capture", "not-allowed",
                    "service-not-allowed", "language-not-supported",
                } else event
                if event in ("track-error", "delivery-error"):
                    health["state"] = "Transcription unavailable"
            elif event not in ("end", "start-timeout"):
                raise ValueError("Unknown Chrome diagnostic")
            return False

        index, text = body.get("index"), body.get("text")
        if (kind not in ("interim", "final", "unconfirmed") or type(index) is not int
                or not 0 <= index <= 100000 or not isinstance(text, str)
                or not text.strip() or len(text) > 12000):
            raise ValueError("Invalid Chrome result")
        key = (source, attempt, index)
        earliest = self.pending.get(key)
        first = earliest["first"] if earliest else clock

        if kind == "interim":
            if key in self.finals or attempt < self.attempts.get(source, 0):
                return False
            words = text.split()
            if not earliest:
                earliest = self.pending[key] = {"first": clock, "text": "", "candidates": {}, "stable": {}}
                opened = self.audio_starts.get((source, attempt))
                if opened is not None and "first_interim_after_open_ms" not in health:
                    health["first_interim_after_open_ms"] = round(max(0, clock - opened) * 1000)
            earliest["text"] = text
            count = min(500, max(0, len(words) - LOOKAHEAD))
            candidates, stable = {}, {}
            tick = time.monotonic()
            for offset in range(0, count - WINDOW + 1, WINDOW):
                window = " ".join(words[offset:offset + WINDOW])
                previous = earliest["candidates"].get(offset)
                since = previous[1] if previous and previous[0] == window else tick
                candidates[offset] = (window, since)
                if tick - since >= STABLE_S:
                    stable[offset] = (window, earliest["stable"].get(offset, (None, clock))[1])
            earliest["candidates"], earliest["stable"] = candidates, stable
            return False

        if kind == "unconfirmed":
            row = self.segment(key, text, first, clock)
            if not any(item["id"] == row["id"] and item["raw_text"] == text for item in self.unconfirmed):
                self.unconfirmed.append(row)
                health["unconfirmed"] += 1
                return True
            return False

        self.pending.pop(key, None)
        if key in self.finals:
            return False
        row = self.segment(key, text, first, clock)
        lines = presentation(text, marks)
        row.update(text=" ".join(lines), display_lines=lines,
                   punctuation="local_restoration" if marks else "chrome_native" if body.get("native") is True else "raw")
        self.finals[key] = row
        health["finals"] += 1
        if earliest:
            health["last_final_after_interim_ms"] = round(max(0, clock - first) * 1000)
        return True

    def snapshot(self):
        return sorted(self.finals.values(), key=lambda row: (row["start"], row["source"], row["attempt"], row["result_index"]))

    def interim(self):
        latest = collections.defaultdict(list)
        for key, row in sorted(self.pending.items()):
            latest[key[0]].append(row["text"])
        return {source: " ".join(lines) for source, lines in latest.items()}

    def draft_evidence(self, revision):
        for key, row in self.pending.items():
            for offset, (text, ready_at) in row["stable"].items():
                draft = self.segment(key, text, row["first"], ready_at)
                item = next(evidence(draft, revision, provisional=True))
                item["sentence"] = f"{draft['id']}:{offset}"
                yield item
