"""Local recording handoff and formatting for the Open WebUI teaching bridge."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile
from uuid import NAMESPACE_URL, uuid5

import lesson_library
import lesson_turns
from feedback_retrospective import load_lesson_feedback

SESSION_FILE = "teaching_session.json"


def lesson_info(session, root):
    folder = Path(session.lesson_dir).resolve()
    if folder.parent != Path(root).resolve():
        return None
    return {
        "id": str(uuid5(NAMESPACE_URL, f"esl-lesson:{folder.name}:{session.started_at}")),
        "folder": folder.name,
        "student": lesson_library.clean_student_name(session.student),
        "started_at": session.started_at,
        "state": session.state,
    }


def write_session_file(root, record):
    target = Path(root) / record["folder"] / SESSION_FILE
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(record, file, ensure_ascii=False)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stamp(seconds):
    minutes, remainder = divmod(round(seconds * 1000), 60000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


def transcript_blocks(words, width, segments=()):
    """Fixed audio-time buckets keep message IDs stable as ASR revises text."""
    buckets = {}
    segment_buckets = {}
    for row in segments or ():
        start = row.get("start")
        if isinstance(start, (float, int)) and math.isfinite(start) and start >= 0 and row.get("source") in {"teacher", "student"}:
            segment_buckets.setdefault(int(start // width), []).append(row)
    for word in words:
        if word.get("source") not in {"teacher", "student"} or word.get("status") == "pending":
            continue
        start = word.get("start")
        if not isinstance(start, (float, int)) or not math.isfinite(start) or start < 0:
            continue
        buckets.setdefault(int(start // width), []).append(word)

    blocks = {}
    # Reserve earlier silent intervals before displaying later speech so late ASR can revise in place.
    for bucket in range(max((*buckets, *segment_buckets), default=-1) + 1):
        group = buckets.get(bucket, [])
        lines = [f"[Lesson transcript {stamp(bucket * width)}–{stamp((bucket + 1) * width)}]"]
        for turn in lesson_turns.group_turns(group):
            text = " ".join(
                f"{word['word']} [uncertain]"
                if word.get("status") == "uncertain"
                or (isinstance(word.get("confidence"), (float, int)) and word["confidence"] < 0.7)
                else word["word"]
                for word in turn["words"]
            )
            lines.append(f"[{stamp(turn['start'])}–{stamp(turn['end'])}] {turn['source'].title()}: {text}")
        for row in segment_buckets.get(bucket, []):
            lines.append(f"[≈{stamp(row['start'])} · Chrome local] {row['source'].title()}: {row['text']}")
        if len(lines) == 1:
            lines.append("No finalized speech in this interval.")
        blocks[f"transcript:{bucket}"] = "\n\n".join(lines)
    return blocks


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def student_note(root, student, profiles):
    if student in profiles:
        configured = profiles[student]
        if isinstance(configured, str):
            return root / configured, "Approved student profile"
        return None, None

    folder = root / student
    if folder.resolve().parent != root or folder.is_symlink():
        return None, None
    try:
        notes = {path.name.casefold(): path for path in sorted(folder.glob("*.md")) if not path.is_symlink()}
    except OSError:
        return None, None
    for name, label in (
        ("profile.md", "Student profile"),
        ("lesson notes.md", "Student Obsidian lesson notes"),
        (f"{student.casefold()} lesson notes.md", "Student Obsidian lesson notes"),
    ):
        if name in notes:
            return notes[name], label
    return None, None


def load_profile_map(path):
    """Read optional approved student-profile mapping JSON if readable."""
    if not path:
        return {}
    data = read_json(path)
    return {
        str(key): value
        for key, value in data.items()
        if isinstance(key, str) and (isinstance(value, str) or value is None)
    }


def resolve_student_context(
    student,
    audio_root,
    vault_root,
    profiles=None,
    current_lesson_dir=None,
    started_at=None,
    max_note_chars=4000,
    max_previous=3,
):
    """Resolve bounded, same-student notes and up to 3 eligible earlier feedback summaries.

    Shared between the Open WebUI bridge and the Streamlit live teaching workspace.
    Tolerates missing or inaccessible vaults, missing metadata, and older lessons.
    """
    cleaned_student = lesson_library.clean_student_name(student)
    result = {
        "student": cleaned_student,
        "note_label": "",
        "note_text": "",
        "note_error": "",
        "previous_lessons": [],
    }
    if not cleaned_student:
        return result

    profiles_map = profiles if isinstance(profiles, dict) else {}
    if vault_root:
        try:
            root = Path(vault_root).resolve()
            profile, label = student_note(root, cleaned_student, profiles_map)
            if profile is not None:
                resolved_profile = profile.resolve()
                if resolved_profile.is_relative_to(root) and resolved_profile.suffix.lower() == ".md":
                    try:
                        with resolved_profile.open(encoding="utf-8") as file:
                            text = file.read(max_note_chars).strip()
                        if text:
                            result["note_label"] = label or "Student notes"
                            result["note_text"] = text
                    except PermissionError:
                        result["note_error"] = "Student notes could not be read (permission denied)."
                    except (OSError, UnicodeError):
                        pass
        except PermissionError:
            result["note_error"] = "Student notes folder is not accessible."
        except OSError:
            pass

    if not audio_root:
        return result

    try:
        audio_root_path = Path(audio_root).resolve()
    except OSError:
        return result

    current_dir_resolved = None
    current_ctime = None
    if current_lesson_dir:
        try:
            current_dir_resolved = Path(current_lesson_dir).resolve()
            if current_dir_resolved.exists():
                current_ctime = current_dir_resolved.stat().st_ctime
        except OSError:
            current_dir_resolved = None

    previous = []
    for entry in lesson_library.list_lessons(str(audio_root)):
        try:
            entry_dir = Path(entry["dir"]).resolve()
        except OSError:
            continue
        if current_dir_resolved is not None and entry_dir == current_dir_resolved:
            continue
        if entry_dir.parent != audio_root_path:
            continue
        if lesson_library.clean_student_name(entry["student"]).casefold() != cleaned_student.casefold():
            continue
        manifest = read_json(entry_dir / "session_manifest.json")
        if manifest:
            if manifest.get("status") != "ended":
                continue
            if started_at and manifest.get("started_at", "") >= started_at:
                continue
        elif current_ctime is not None and entry["modified"] >= current_ctime:
            continue
        feedback, _, snapshot = load_lesson_feedback(entry_dir)
        if snapshot and not snapshot.get("is_complete"):
            continue
        counts = Counter(
            item["label"].strip()[:80]
            for item in feedback.values()
            if isinstance(item, dict)
            and item.get("status") == "ok"
            and item.get("verdict") == "issue"
            and isinstance(item.get("label"), str)
            and item["label"].strip()
        )
        if counts:
            summary = ", ".join(f"{label} ({count})" for label, count in counts.most_common(5))
            previous.append(f"- {entry['recorded'] or entry['name']}: {summary}")
        if len(previous) == max_previous:
            break

    result["previous_lessons"] = previous
    return result


def teaching_context(record, audio_root, vault_root, profiles):
    student = record["student"]
    folder = Path(audio_root) / record["folder"]
    lines = ["[ESL lesson context]", f"Student: {student or 'Unassigned'}"]
    objective = lesson_library.read_lesson_meta(folder).get("objective")
    if isinstance(objective, str) and objective.strip():
        lines.append(f"Lesson objective: {objective.strip()[:800]}")

    if not student:
        return "\n\n".join(lines)

    resolved = resolve_student_context(
        student=student,
        audio_root=audio_root,
        vault_root=vault_root,
        profiles=profiles,
        current_lesson_dir=folder,
        started_at=record.get("started_at"),
    )
    if resolved["note_text"]:
        lines.append(f"{resolved['note_label']}:\n{resolved['note_text']}")
    if resolved["previous_lessons"]:
        lines.append(
            "Previous lesson feedback (provisional ASR-based observations):\n"
            + "\n".join(resolved["previous_lessons"])
        )
    return "\n\n".join(lines)
