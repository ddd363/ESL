"""Pure helpers for the Phase 1 Live Teaching Workspace.

Kept separate from app.py so lesson context resolution, metadata persistence,
deterministic transcript snapshots, Markdown export, HTML escaping, and
inspector pagination can be imported and unit-tested cleanly without running
the Streamlit script.
"""

from __future__ import annotations

import base64
import html
from itertools import groupby
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import lesson_library
import teaching_transcript
from transcript_presentation import speaker_paragraphs

WORKSPACE_VIEWS: Tuple[str, ...] = ("Live teaching", "Full tools")
DEFAULT_WORKSPACE_VIEW = "Live teaching"

FOCUS_AREA_OPTIONS: Tuple[str, ...] = (
    "IELTS",
    "Professional English",
    "Technical English",
    "Interview practice",
    "General conversation",
)
_FOCUS_CANONICAL: Dict[str, str] = {opt.casefold(): opt for opt in FOCUS_AREA_OPTIONS}

MAX_OBJECTIVE_CHARS = 800
DEFAULT_INSPECTOR_PAGE_SIZE = 25
INSPECTOR_PAGE_SIZE_OPTIONS: Tuple[int, ...] = (25, 50, 100)

SOURCE_LABELS: Dict[str, str] = {
    "student": "Student",
    "teacher": "Teacher",
}


def format_clock(seconds: Any) -> str:
    """Format audio elapsed seconds as mm:ss or h:mm:ss."""
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        seconds = 0
    total = int(seconds)
    h, remainder = divmod(total, 3600)
    m, s = divmod(remainder, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def normalize_focus_areas(values: Any) -> List[str]:
    """Normalize focus area selections to canonical labels, preserving order."""
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, Iterable) or isinstance(values, (bytes, dict)):
        return []
    seen = set()
    normalized: List[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        cleaned = " ".join(raw.replace("\x00", "").split())
        if not cleaned:
            continue
        canonical = _FOCUS_CANONICAL.get(cleaned.casefold())
        if canonical is None:
            continue
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    return normalized


def normalize_objective(value: Any) -> str:
    """Sanitize lesson objective text as bounded plain data."""
    if not isinstance(value, str):
        return ""
    cleaned = value.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned[:MAX_OBJECTIVE_CHARS]


def read_lesson_context_meta(lesson_dir: Optional[str]) -> Dict[str, Any]:
    """Read lesson context metadata safely, tolerating missing or older lesson.json."""
    if not lesson_dir:
        return {
            "student": "",
            "recorded": "",
            "focus_areas": [],
            "objective": "",
        }
    meta = lesson_library.read_lesson_meta(lesson_dir)
    return {
        "student": lesson_library.clean_student_name(meta.get("student") or ""),
        "recorded": str(meta.get("recorded") or "").strip(),
        "focus_areas": normalize_focus_areas(meta.get("focus_areas")),
        "objective": normalize_objective(meta.get("objective")),
    }


def save_lesson_context_meta(
    lesson_dir: str,
    focus_areas: Optional[Sequence[str]] = None,
    objective: Optional[str] = None,
    student: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist additive lesson context fields into lesson.json without dropping existing keys."""
    extra: Dict[str, Any] = {}
    if focus_areas is not None:
        extra["focus_areas"] = normalize_focus_areas(focus_areas)
    if objective is not None:
        extra["objective"] = normalize_objective(objective)
    cleaned_student = lesson_library.clean_student_name(student) if student else None
    return lesson_library.write_lesson_meta(lesson_dir, student=cleaned_student, **extra)


def resolve_lesson_identity(
    lesson_dir: Optional[str],
    lesson_state: str,
    lesson_loaded: bool,
    active_session_student: str = "",
    picker_student: str = "",
) -> Dict[str, Any]:
    """Resolve the authoritative lesson identity and student for Lesson context.

    Opening an older/saved lesson always resolves its student from lesson.json
    (never from the next-recording student picker), preventing cross-student
    leakage of notes or prior findings.
    """
    if lesson_dir:
        meta = read_lesson_context_meta(lesson_dir)
        meta_student = meta["student"]
        if lesson_loaded:
            student = meta_student
        else:
            student = (
                meta_student
                or lesson_library.clean_student_name(active_session_student)
                or lesson_library.clean_student_name(picker_student)
            )
        manifest = teaching_transcript.read_json(os.path.join(lesson_dir, "session_manifest.json"))
        started_at = str(manifest.get("started_at") or "").strip()
        abs_dir = os.path.abspath(lesson_dir)
        return {
            "lesson_key": f"lesson:{abs_dir}:{started_at}",
            "lesson_dir": lesson_dir,
            "lesson_name": os.path.basename(os.path.normpath(lesson_dir)),
            "student": student,
            "recorded": meta["recorded"],
            "started_at": started_at,
            "is_draft": False,
            "lesson_state": lesson_state,
        }

    draft_student = lesson_library.clean_student_name(picker_student)
    return {
        "lesson_key": f"draft:{draft_student.casefold()}",
        "lesson_dir": None,
        "lesson_name": "",
        "student": draft_student,
        "recorded": "",
        "started_at": "",
        "is_draft": True,
        "lesson_state": lesson_state,
    }


def default_profile_map_path() -> Optional[str]:
    """Locate the optional Open WebUI approved student-profile mapping file."""
    configured = os.environ.get("ESL_TEACHING_PROFILE_MAP", "").strip()
    if configured:
        return configured
    default_dir = os.environ.get(
        "ESL_OPEN_WEBUI_DATA_DIR",
        os.path.join(os.path.expanduser("~"), ".local", "share", "esl-open-webui"),
    )
    candidate = os.path.join(default_dir, "data", "student-profiles.json")
    if os.path.isfile(candidate):
        return candidate
    alt_candidate = os.path.join(default_dir, "student-profiles.json")
    if os.path.isfile(alt_candidate):
        return alt_candidate
    return None


def load_bounded_student_context(
    identity: Dict[str, Any],
    audio_root: str,
    vault_root: Optional[str] = None,
    profile_map_path: Optional[str] = None,
    max_note_chars: int = 4000,
    max_previous: int = 3,
) -> Dict[str, Any]:
    """Load bounded student notes and up to 3 eligible prior feedback summaries once per lesson."""
    student = lesson_library.clean_student_name(identity.get("student") or "")
    if not student:
        return {
            "student": "",
            "note_label": "",
            "note_text": "",
            "note_error": "",
            "previous_lessons": [],
        }

    resolved_vault = (
        vault_root
        if vault_root is not None
        else os.environ.get("ESL_TEACHING_VAULT_ROOT", lesson_library.OBSIDIAN_STUDENTS_DIR)
    )
    resolved_profiles_path = profile_map_path if profile_map_path is not None else default_profile_map_path()
    profiles = teaching_transcript.load_profile_map(resolved_profiles_path)
    return teaching_transcript.resolve_student_context(
        student=student,
        audio_root=audio_root,
        vault_root=resolved_vault,
        profiles=profiles,
        current_lesson_dir=identity.get("lesson_dir"),
        started_at=identity.get("started_at") or None,
        max_note_chars=max_note_chars,
        max_previous=max_previous,
    )


def _sanitize_markdown_text(text: str) -> str:
    """Keep user/transcript/note data clean and free of control characters."""
    if not isinstance(text, str):
        return ""
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _blockquote_data(text: str) -> str:
    """Render untrusted multi-line data safely as a Markdown blockquote."""
    cleaned = _sanitize_markdown_text(text)
    if not cleaned:
        return ""
    return "\n".join(f"> {line}" if line else ">" for line in cleaned.splitlines())


def build_raw_transcript_lines(turns: Sequence[Dict[str, Any]]) -> List[str]:
    """Format deterministic consensus turns with both speakers and readable timestamps."""
    lines: List[str] = []
    for turn in turns:
        source = turn.get("source")
        label = SOURCE_LABELS.get(str(source), str(source or "Speaker").title())
        text = _sanitize_markdown_text(str(turn.get("text") or ""))
        if not text:
            continue
        lines.append(f"[{format_clock(turn.get('start', 0.0))}] {label}: {text}")
    return lines


def build_lesson_context_markdown(
    identity: Dict[str, Any],
    focus_areas: Sequence[str],
    objective: str,
    student_context: Optional[Dict[str, Any]],
    turns: Sequence[Dict[str, Any]],
    observations_markdown: str = "",
    transcript_revision: str = "",
    transcript_label: str = "Settled Consensus",
) -> str:
    """Build the complete Markdown snapshot for Copy lesson context.

    Always includes both speakers from deterministic consensus turns regardless
    of the legacy speaker filter, and deliberately omits interim speech.
    """
    student = _sanitize_markdown_text(identity.get("student") or "") or "Unassigned"
    lesson_name = _sanitize_markdown_text(identity.get("lesson_name") or "") or "Pre-recording draft"
    normalized_focus = normalize_focus_areas(focus_areas)
    normalized_objective = normalize_objective(objective)

    sections: List[str] = [
        "# ESL Lesson Context",
        "\n".join(
            [
                f"- **Student:** {student}",
                f"- **Lesson:** {lesson_name}",
                f"- **Focus areas:** {', '.join(normalized_focus) if normalized_focus else 'None selected'}",
            ]
        ),
    ]

    if normalized_objective:
        sections.append("## Objective\n" + _blockquote_data(normalized_objective))
    else:
        sections.append("## Objective\nNone set.")

    ctx = student_context or {}
    # Guard: only include student context if it belongs to this lesson's resolved student.
    ctx_student = lesson_library.clean_student_name(ctx.get("student") or "")
    resolved_student = lesson_library.clean_student_name(identity.get("student") or "")
    same_student = bool(resolved_student) and ctx_student.casefold() == resolved_student.casefold()

    ctx_blocks: List[str] = []
    if same_student:
        note_text = _sanitize_markdown_text(ctx.get("note_text") or "")
        note_label = _sanitize_markdown_text(ctx.get("note_label") or "Student notes")
        if note_text:
            ctx_blocks.append(f"### {note_label}\n" + _blockquote_data(note_text))
        prev_items = [
            _sanitize_markdown_text(item)
            for item in (ctx.get("previous_lessons") or [])
            if isinstance(item, str) and item.strip()
        ]
        if prev_items:
            ctx_blocks.append(
                "### Previous lesson feedback (provisional ASR-based observations)\n"
                + "\n".join(prev_items)
            )
    if ctx_blocks:
        sections.append("## Student Context\n\n" + "\n\n".join(ctx_blocks))
    else:
        sections.append("## Student Context\nNo student notes or prior feedback available.")

    transcript_lines = build_raw_transcript_lines(turns)
    if transcript_lines:
        provenance = f"Revision: {_sanitize_markdown_text(transcript_revision)}\n\n" if transcript_revision else ""
        sections.append(f"## Transcript ({transcript_label})\n\n" + provenance + "\n\n".join(transcript_lines))
    else:
        sections.append(f"## Transcript ({transcript_label})\nNo settled transcript yet.")

    if observations_markdown and observations_markdown.strip():
        sections.append("## Live AI Feedback\n\n" + _sanitize_markdown_text(observations_markdown))

    return "\n\n".join(sections) + "\n"


def encode_copy_payload(markdown_text: str) -> str:
    """Base64-encode UTF-8 Markdown into an attribute-safe ASCII string."""
    return base64.b64encode((markdown_text or "").encode("utf-8")).decode("ascii")


def evaluate_live_health(
    lesson_state: str,
    tracks_info: Optional[Dict[str, Dict[str, Any]]] = None,
    providers_info: Optional[Sequence[Dict[str, Any]]] = None,
    missing_keys: Optional[Sequence[str]] = None,
    identity: Optional[Dict[str, Any]] = None,
    picker_student: str = "",
    autosave_clock: Optional[str] = None,
    audio_seconds: Optional[float] = None,
    audio_mb: Optional[float] = None,
    deferred_job: Optional[Dict[str, Any]] = None,
    recording_age: Optional[float] = None,
    transcript_save_error: str = "",
    finalization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate recording and transcription health into one canonical status model.

    Distinguishes:
    - ok / idle: all required systems healthy
    - degraded: one provider unavailable while transcription continues for both speakers
    - track_down: one speaker track has no active ASR provider while recording
    - asr_stopped: no speaker track is receiving transcription while recording
    - save_error: audio saving to disk failed for one or more tracks

    Never reports an errored provider as healthy merely because another provider works.
    """
    tracks_map = tracks_info or {}
    provider_rows = [dict(row) for row in (providers_info or [])]
    missing = [str(k) for k in (missing_keys or []) if k]
    ident = identity or {}
    student = lesson_library.clean_student_name(ident.get("student") or "") or "Unassigned"
    cleaned_picker = lesson_library.clean_student_name(picker_student)
    next_student = (
        cleaned_picker
        if (not ident.get("is_draft") and cleaned_picker and cleaned_picker.casefold() != student.casefold())
        else ""
    )

    track_rows: List[Dict[str, Any]] = []
    save_error_tracks: List[str] = []
    for src in ("student", "teacher"):
        info = tracks_map.get(src)
        if not info:
            continue
        err = str(info.get("error") or "").strip()
        if info.get("writer_drops"):
            err = err or f"Audio writer dropped {info['writer_drops']} chunk(s)."
        if err:
            save_error_tracks.append(src)
        track_rows.append(
            {
                "track": src,
                "label": SOURCE_LABELS.get(src, src.title()),
                "ok": not bool(err),
                "error": err,
                "samples": int(info.get("samples") or 0),
                "bytes": int(info.get("bytes") or 0),
            }
        )

    is_active_lesson = lesson_state in ("recording", "paused")
    active_tracks = ["student", "teacher"] if is_active_lesson else list(tracks_map)
    starting = lesson_state == "recording" and recording_age is not None and recording_age < 4
    missing_audio = [
        src for src in active_tracks
        if src not in tracks_map or not tracks_map[src].get("samples")
        or (lesson_state == "recording" and tracks_map[src].get("arrival_age", 0) > 4)
    ]

    errored_providers: List[Dict[str, Any]] = []
    healthy_by_track: Dict[str, List[str]] = {src: [] for src in active_tracks}
    connecting_tracks = set()

    for row in provider_rows:
        src = str(row.get("track") or "")
        prov = str(row.get("provider") or "")
        err = str(row.get("error") or "").strip()
        is_active = bool(row.get("active"))
        is_connecting = bool(row.get("connecting"))
        if err:
            row["state"] = "error"
            errored_providers.append(row)
        elif is_active:
            row["state"] = "connected"
            if src in healthy_by_track:
                healthy_by_track[src].append(prov)
        elif is_connecting:
            row["state"] = "connecting"
            connecting_tracks.add(src)
        else:
            row["state"] = "disconnected" if is_active_lesson else "idle"
            if is_active_lesson:
                errored_providers.append(row)

    down_tracks = [
        src for src in active_tracks
        if not healthy_by_track.get(src)
    ]

    level = "ok" if is_active_lesson else "idle"
    pill_label = "ASR"
    summary = "All recording & transcription systems healthy." if is_active_lesson else "Ready to record."
    critical_banner = ""

    if save_error_tracks:
        level = "save_error"
        pill_label = "Save!"
        labels = ", ".join(SOURCE_LABELS.get(s, s.title()) for s in save_error_tracks)
        summary = f"Audio saving failed ({labels})."
        critical_banner = f"Audio save failed ({labels}) — check disk/details"
    elif transcript_save_error:
        level, pill_label = "save_error", "Save!"
        summary = critical_banner = transcript_save_error
    elif finalization and not finalization.get("complete", True):
        level, pill_label = "incomplete", "Audio!"
        summary = finalization.get("finalization_error") or "Recording saved incomplete."
        critical_banner = "Recording saved incomplete — check audio details"
    elif lesson_state in ("pausing", "finalizing"):
        level, pill_label = "starting", "Wait"
        summary = "Finishing audio writes."
    elif is_active_lesson and missing_audio and not starting:
        level, pill_label = "track_missing", "Mic!"
        labels = ", ".join(SOURCE_LABELS[src] for src in missing_audio)
        summary = critical_banner = f"{labels} microphone missing or stalled"
    elif starting and (missing_audio or down_tracks):
        level, pill_label = "starting", "ASR"
        summary = "Starting microphone capture or transcription."
    elif is_active_lesson and down_tracks and connecting_tracks.issuperset(down_tracks):
        level, pill_label = "starting", "ASR"
        summary = "Transcription providers are connecting."
    elif is_active_lesson and active_tracks and len(down_tracks) == len(active_tracks):
        level = "asr_stopped"
        pill_label = "ASR!"
        summary = "Transcription stopped — no active ASR provider on either track."
        critical_banner = "Transcription stopped — audio is still saving"
    elif is_active_lesson and down_tracks:
        level = "track_down"
        labels = ", ".join(SOURCE_LABELS.get(s, s.title()) for s in down_tracks)
        short = "Stu!" if down_tracks == ["student"] else ("Tch!" if down_tracks == ["teacher"] else "Trk!")
        pill_label = short
        summary = f"{labels} track is not receiving transcription."
        critical_banner = f"{labels} transcription unavailable — tap for details"
    elif is_active_lesson and errored_providers:
        level = "degraded"
        pill_label = "ASR"
        failed_names = sorted({str(r.get("provider") or "") for r in errored_providers if r.get("provider")})
        ok_names = sorted({p for ps in healthy_by_track.values() for p in ps})
        ok_part = f" ({', '.join(ok_names)} active for both speakers)" if ok_names else ""
        summary = f"Transcription degraded — {', '.join(failed_names)} unavailable{ok_part}."
    elif missing:
        level = "degraded"
        pill_label = "Keys"
        summary = f"Missing API keys: {', '.join(missing)}."
    elif lesson_state == "ended":
        level = "idle"
        pill_label = "Info"
        summary = "Lesson ended."

    deferred_folder = ""
    if deferred_job and deferred_job.get("lesson_dir"):
        deferred_folder = os.path.basename(os.path.normpath(str(deferred_job.get("lesson_dir"))))

    return {
        "level": level,
        "pill_label": pill_label,
        "summary": summary,
        "critical_banner": critical_banner,
        "affected_tracks": down_tracks,
        "save_error_tracks": save_error_tracks,
        "provider_rows": provider_rows,
        "track_rows": track_rows,
        "missing_keys": missing,
        "session_meta": {
            "lesson_state": lesson_state,
            "student": student,
            "next_student": next_student,
            "lesson_name": str(ident.get("lesson_name") or ""),
            "is_draft": bool(ident.get("is_draft")),
            "autosave_clock": str(autosave_clock or ""),
            "audio_clock": format_clock(audio_seconds) if audio_seconds is not None else "",
            "audio_mb": f"{audio_mb:.1f} MB" if isinstance(audio_mb, (int, float)) else "",
            "deferred_folder": deferred_folder,
        },
    }


def render_live_health_details_html(health: Dict[str, Any]) -> str:
    """Render the expandable diagnostics body for the floating Health/Session popover."""
    level = html.escape(str(health.get("level") or "idle"))
    summary = html.escape(str(health.get("summary") or ""))
    meta = health.get("session_meta") or {}

    meta_items: List[str] = []
    student = meta.get("student") or "Unassigned"
    meta_items.append(f'<div class="hp-kv"><span>Lesson student</span><strong>{html.escape(student)}</strong></div>')
    if meta.get("next_student"):
        meta_items.append(
            f'<div class="hp-kv"><span>Next recording</span>'
            f'<strong class="hp-next">{html.escape(meta["next_student"])}</strong></div>'
        )
    if meta.get("lesson_name"):
        meta_items.append(
            f'<div class="hp-kv"><span>Lesson folder</span><code>{html.escape(meta["lesson_name"])}</code></div>'
        )
    if meta.get("audio_clock"):
        size_part = f" ({html.escape(meta['audio_mb'])})" if meta.get("audio_mb") else ""
        meta_items.append(
            f'<div class="hp-kv"><span>Captured audio</span>'
            f'<strong>{html.escape(meta["audio_clock"])}{size_part}</strong></div>'
        )
    if meta.get("autosave_clock"):
        meta_items.append(
            f'<div class="hp-kv"><span>Last autosave</span><strong>{html.escape(meta["autosave_clock"])}</strong></div>'
        )
    if meta.get("deferred_folder"):
        meta_items.append(
            f'<div class="hp-kv"><span>Background job ready</span>'
            f'<code>{html.escape(meta["deferred_folder"])}</code></div>'
        )

    sections = [
        f'<div class="hp-summary level-{level}">{summary}</div>',
        f'<div class="hp-section"><div class="hp-section-title">Session &amp; storage</div>'
        f'<div class="hp-kv-grid">{"".join(meta_items)}</div></div>',
    ]

    track_rows = health.get("track_rows") or []
    if track_rows:
        t_html = []
        for tr in track_rows:
            st_cls = "ok" if tr.get("ok") else "err"
            st_lbl = "Saving OK" if tr.get("ok") else f"Failed: {tr.get('error')}"
            mb = (tr.get("bytes") or 0) / (1024.0 * 1024.0)
            t_html.append(
                f'<div class="hp-row">'
                f'<span class="hp-row-name">{html.escape(str(tr.get("label") or ""))} audio</span>'
                f'<span class="hp-badge {st_cls}">{html.escape(st_lbl)}</span>'
                f'<span class="hp-row-meta">{mb:.1f} MB</span>'
                f'</div>'
            )
        sections.append(
            f'<div class="hp-section"><div class="hp-section-title">Disk recording</div>'
            f'{"".join(t_html)}</div>'
        )

    prov_rows = health.get("provider_rows") or []
    if prov_rows:
        p_html = []
        for pr in prov_rows:
            state = str(pr.get("state") or "idle")
            state_labels = {
                "connected": "Connected",
                "connecting": "Connecting",
                "error": "Error",
                "disconnected": "Disconnected",
                "idle": "Idle",
            }
            badge_cls = "ok" if state == "connected" else ("warn" if state == "connecting" else ("idle" if state == "idle" else "err"))
            prov_name = html.escape(str(pr.get("provider") or ""))
            trk_lbl = html.escape(SOURCE_LABELS.get(str(pr.get("track") or ""), str(pr.get("track") or "").title()))
            retries = int(pr.get("retries") or 0)
            events = int(pr.get("events") or 0)
            err = str(pr.get("error") or "").strip()
            detail_bits = [f"{events} events"]
            if retries > 0:
                detail_bits.append(f"{retries} retries")
            diagnostics = pr.get("diagnostics")
            if diagnostics:
                detail_bits = [f'{events} finals', f'{retries} restarts',
                               f'{diagnostics["unconfirmed"]} unconfirmed', f'{diagnostics["errors"]} errors']
                for field, label in (("first_interim_after_open_ms", "first interim from open"),
                                     ("last_final_after_interim_ms", "last final from interim"),
                                     ("last_gap_ms", "last browser restart gap")):
                    if field in diagnostics:
                        detail_bits.append(f"{label} {diagnostics[field] / 1000:.2f}s")
            err_html = f'<div class="hp-row-err">{html.escape(err)}</div>' if err else ""
            p_html.append(
                f'<div class="hp-prov-item">'
                f'<div class="hp-row">'
                f'<span class="hp-row-name">{prov_name} · {trk_lbl}</span>'
                f'<span class="hp-badge {badge_cls}">{state_labels.get(state, state)}</span>'
                f'<span class="hp-row-meta">{" · ".join(detail_bits)}</span>'
                f'</div>'
                f'{err_html}'
                f'</div>'
            )
        sections.append(
            f'<div class="hp-section"><div class="hp-section-title">Transcription providers</div>'
            f'{"".join(p_html)}</div>'
        )

    missing = health.get("missing_keys") or []
    if missing:
        sections.append(
            f'<div class="hp-section"><div class="hp-section-title">Configuration</div>'
            f'<div class="hp-row-err">Missing env vars: {html.escape(", ".join(missing))}</div></div>'
        )

    return "".join(sections)


def render_live_health_button_html(health: Dict[str, Any]) -> str:
    """Render the compact Row 1 health indicator button carrying live popover HTML."""
    level = html.escape(str(health.get("level") or "idle"))
    label = html.escape(str(health.get("pill_label") or "ASR"))
    summary = html.escape(str(health.get("summary") or "System health"))
    details_b64 = encode_copy_payload(render_live_health_details_html(health))
    return (
        f'<button type="button" id="live-health-btn" class="live-health-btn level-{level}" '
        f'data-health-level="{level}" data-health-b64="{details_b64}" '
        f'aria-expanded="false" aria-controls="live-health-popover" '
        f'aria-label="Recording and transcription health: {summary}" '
        f'title="{summary} (click for details)">'
        f'<span class="live-health-dot" aria-hidden="true"></span>'
        f'<span class="live-health-label">{label}</span>'
        f'</button>'
    )


def render_live_critical_banner_html(health: Dict[str, Any]) -> str:
    """Render a persistent single-line alert ONLY for critical recording/transcription failures."""
    banner = str(health.get("critical_banner") or "").strip()
    if not banner:
        return ""
    level = html.escape(str(health.get("level") or "save_error"))
    return (
        f'<button type="button" id="live-critical-banner" class="live-critical-banner level-{level}" '
        f'role="alert" title="Click to inspect recording and transcription diagnostics">'
        f'<span class="live-critical-icon" aria-hidden="true">!</span>'
        f'<span class="live-critical-text">{html.escape(banner)}</span>'
        f'</button>'
    )


def render_live_context_strip_html(
    identity: Dict[str, Any],
    focus_areas: Sequence[str],
    objective: str,
    student_context: Optional[Dict[str, Any]],
    picker_student: str = "",
) -> str:
    """Compact always-visible main-page context strip for browser extraction & at-a-glance reference.

    Keeps the student identity, focus areas, edited objective, and bounded same-student
    notes/prior findings in visible main-page DOM text even while the Lesson context
    popover is closed, without consuming large vertical space or repeating folder IDs.
    """
    student = identity.get("student") or "Unassigned"
    cleaned_picker = lesson_library.clean_student_name(picker_student)
    show_distinct_next = (
        not identity.get("is_draft")
        and cleaned_picker
        and cleaned_picker.casefold() != student.casefold()
    )
    normalized_focus = normalize_focus_areas(focus_areas)
    normalized_objective = normalize_objective(objective)

    identity_bits = [f'<span class="ctx-strip-student"><strong>{html.escape(student)}</strong></span>']
    if show_distinct_next:
        identity_bits.append(
            f'<span class="ctx-strip-next" title="Selected student for the next recording">'
            f'Next rec: {html.escape(cleaned_picker)}</span>'
        )
    focus_text = ", ".join(normalized_focus) if normalized_focus else "No focus"
    identity_bits.append(f'<span class="ctx-strip-sep">·</span><span><strong>Focus:</strong> {html.escape(focus_text)}</span>')
    if normalized_objective:
        identity_bits.append(
            f'<span class="ctx-strip-sep">·</span>'
            f'<span data-testid="ctx-objective"><strong>Objective:</strong> {html.escape(normalized_objective)}</span>'
        )
    else:
        identity_bits.append(
            '<span class="ctx-strip-sep">·</span>'
            '<span class="ctx-strip-muted" data-testid="ctx-objective">No objective set</span>'
        )

    ctx = student_context or {}
    ctx_student = lesson_library.clean_student_name(ctx.get("student") or "")
    resolved_student = lesson_library.clean_student_name(identity.get("student") or "")
    same_student = bool(resolved_student) and ctx_student.casefold() == resolved_student.casefold()

    detail_lines: List[str] = []
    if same_student:
        note_text = _sanitize_markdown_text(ctx.get("note_text") or "")
        note_label = _sanitize_markdown_text(ctx.get("note_label") or "Student notes")
        if note_text:
            detail_lines.append(
                f'<div class="ctx-strip-detail"><strong>{html.escape(note_label)}:</strong> '
                f'{html.escape(note_text)}</div>'
            )
        prev_items = [
            _sanitize_markdown_text(item)
            for item in (ctx.get("previous_lessons") or [])
            if isinstance(item, str) and item.strip()
        ]
        if prev_items:
            joined = " | ".join(item.lstrip("- ").strip() for item in prev_items)
            detail_lines.append(
                f'<div class="ctx-strip-detail"><strong>Prior findings:</strong> {html.escape(joined)}</div>'
            )

    return (
        '<div id="live-context-summary" class="live-context-strip" tabindex="0" '
        'role="region" aria-label="Lesson context summary">'
        f'<div class="ctx-strip-primary" data-testid="ctx-student">{" ".join(identity_bits)}</div>'
        f'{"".join(detail_lines)}'
        '</div>'
    )


def render_live_split_divider_html() -> str:
    """Render the adjustable horizontal divider showing the actual effective split and a separate Reset button."""
    return (
        '<div id="live-split-divider" class="live-split-divider" role="separator" '
        'aria-orientation="horizontal" aria-label="Resize transcript and feedback panels" '
        'aria-valuemin="25" aria-valuemax="80" aria-valuenow="60" tabindex="0" '
        'title="Drag or use Up/Down arrows to resize panels; double-click or press 0 to reset 60/40">'
        '<span class="live-split-grip" aria-hidden="true"></span>'
        '<span id="live-split-ratio" class="live-split-ratio" title="Current transcript / feedback split">60/40</span>'
        '<button type="button" id="live-split-reset-btn" class="live-split-reset-btn" '
        'title="Reset split to 60/40" hidden>Reset</button>'
        '</div>'
    )


def render_live_context_summary_html(
    identity: Dict[str, Any],
    focus_areas: Sequence[str],
    objective: str,
    student_context: Optional[Dict[str, Any]],
) -> str:
    """Render selectable main-page text for Student, Focus, Objective, and Notes.

    Plain text in the DOM ensures browser sidebars (which may not read <input>
    values via innerText) can always retrieve the edited objective and student notes.
    """
    student = identity.get("student") or "Unassigned"
    lesson_name = identity.get("lesson_name") or ("Pre-recording draft" if identity.get("is_draft") else "")
    normalized_focus = normalize_focus_areas(focus_areas)
    normalized_objective = normalize_objective(objective)

    focus_html = (
        ", ".join(f'<span class="ctx-pill">{html.escape(area)}</span>' for area in normalized_focus)
        if normalized_focus
        else '<span class="ctx-muted">None selected</span>'
    )
    objective_html = (
        html.escape(normalized_objective).replace("\n", "<br>")
        if normalized_objective
        else '<span class="ctx-muted">No objective set yet</span>'
    )

    ctx = student_context or {}
    ctx_student = lesson_library.clean_student_name(ctx.get("student") or "")
    resolved_student = lesson_library.clean_student_name(identity.get("student") or "")
    same_student = bool(resolved_student) and ctx_student.casefold() == resolved_student.casefold()

    notes_parts: List[str] = []
    if same_student:
        note_text = _sanitize_markdown_text(ctx.get("note_text") or "")
        note_label = _sanitize_markdown_text(ctx.get("note_label") or "Student notes")
        note_error = _sanitize_markdown_text(ctx.get("note_error") or "")
        prev_items = [
            _sanitize_markdown_text(item)
            for item in (ctx.get("previous_lessons") or [])
            if isinstance(item, str) and item.strip()
        ]
        if note_text:
            notes_parts.append(
                f'<div class="ctx-note-block">'
                f'<div class="ctx-note-heading">{html.escape(note_label)}</div>'
                f'<div class="ctx-note-body">{html.escape(note_text)}</div>'
                f"</div>"
            )
        elif note_error:
            notes_parts.append(f'<div class="ctx-muted">{html.escape(note_error)}</div>')
        if prev_items:
            items_html = "".join(f"<li>{html.escape(item.lstrip('- ').strip())}</li>" for item in prev_items)
            notes_parts.append(
                f'<div class="ctx-note-block">'
                f'<div class="ctx-note-heading">Prior lesson findings</div>'
                f'<ul class="ctx-prior-list">{items_html}</ul>'
                f"</div>"
            )

    if not notes_parts:
        notes_html = '<div class="ctx-muted">No saved student notes or prior findings for this student.</div>'
    else:
        notes_html = "".join(notes_parts)

    lesson_tag = (
        f' <span class="ctx-lesson-tag">({html.escape(lesson_name)})</span>'
        if lesson_name
        else ""
    )

    return (
        '<div id="lesson-context-disclosure" class="live-context-summary" role="region" aria-label="Lesson context summary">'
        '<div class="ctx-meta-row">'
        f'<div class="ctx-field"><span class="ctx-label">Student:</span> '
        f'<span class="ctx-value" data-testid="ctx-student">{html.escape(student)}</span>{lesson_tag}</div>'
        f'<div class="ctx-field"><span class="ctx-label">Focus areas:</span> '
        f'<span class="ctx-value" data-testid="ctx-focus">{focus_html}</span></div>'
        "</div>"
        '<div class="ctx-objective-row">'
        '<span class="ctx-label">Objective:</span> '
        f'<span class="ctx-value" data-testid="ctx-objective">{objective_html}</span>'
        "</div>"
        '<div class="ctx-notes-box" tabindex="0" role="region" aria-label="Student notes and prior findings">'
        f"{notes_html}"
        "</div>"
        "</div>"
    )


def _stable_turn_id(turn: Dict[str, Any], seen_counts: Dict[str, int]) -> Tuple[str, float]:
    """Compute a deterministic, revision-resilient turn identity from speaker and start time."""
    source = str(turn.get("source") or "student").strip().lower() or "student"
    raw_start = turn.get("start", 0.0)
    try:
        start_s = float(raw_start)
        if not math.isfinite(start_s) or start_s < 0:
            start_s = 0.0
    except (TypeError, ValueError):
        start_s = 0.0
    bucket = int(round(start_s * 10.0))
    base = f"{source}:{bucket}"
    seq = seen_counts.get(base, 0)
    seen_counts[base] = seq + 1
    turn_id = base if seq == 0 else f"{base}:{seq}"
    return turn_id, start_s


def _local_transcript_blocks(turns):
    """Group the display while keeping a DOM anchor for every canonical segment."""
    blocks = []
    seen_turn_ids = {}
    for source, run in groupby(enumerate(turns), key=lambda pair: pair[1]["source"]):
        label = html.escape(SOURCE_LABELS.get(source, source.title()))
        run = list(run)
        anchors = {}
        for index, turn in run:
            fallback, start = _stable_turn_id(turn, seen_turn_ids)
            anchors[index] = (
                html.escape(turn.get("segment_id") or fallback), start,
                float(turn.get("end") or start), f"≈{format_clock(start)}",
            )
        paragraphs = []
        for para_index, paragraph in enumerate(speaker_paragraphs(run)):
            pieces = []
            for piece_index, (index, offset, text) in enumerate(paragraph):
                turn_id, start, end, stamp = anchors[index]
                canonical = (f' data-turn-id="{turn_id}" data-turn-idx="{index}" '
                             f'title="Approximate result time {stamp}"') if offset == 0 else ""
                metadata = ""
                if piece_index == 0 and (para_index == 0 or offset == 0):
                    metadata = f'<span class="ts" title="Approximate result time">[{stamp}]</span> '
                if para_index == 0 and piece_index == 0:
                    metadata += f'<span class="speaker">{label}:</span> '
                pieces.append(
                    f'<span class="live-turn local-result {html.escape(source)}"{canonical} '
                    f'data-reading-anchor="{turn_id}@{offset}" data-turn-start="{start:.2f}" '
                    f'data-turn-end="{end:.2f}" data-turn-source="{html.escape(source)}">'
                    f'{metadata}<span class="text">{html.escape(text)}</span></span>'
                )
            paragraphs.append(f'<p class="local-paragraph">{" ".join(pieces)}</p>')
        if paragraphs:
            blocks.append(f'<div class="local-speaker-run {html.escape(source)}" role="group" '
                          f'aria-label="{label}">{"".join(paragraphs)}</div>')
    return blocks


def _local_interim_block(source, label, text, *, show_speaker):
    speaker = f'<span class="speaker">{html.escape(label)}:</span> ' if show_speaker else ""
    paragraphs = []
    for index, paragraph in enumerate(speaker_paragraphs([(0, {"raw_text": text})], sentence_start=show_speaker)):
        prefix = f'<span class="live-interim-badge">Live</span> {speaker}' if index == 0 else ""
        paragraphs.append(f'<p class="local-paragraph">{prefix}'
                          f'<span class="text">{html.escape(paragraph[0].text)}</span></p>')
    return (f'<div class="turn live-turn local-interim {source} interim" data-interim="true" '
            f'role="group" aria-label="{html.escape(label)} interim">{"".join(paragraphs)}</div>')


def render_live_transcript_html(
    turns: Sequence[Dict[str, Any]],
    interim: Optional[Dict[str, str]],
    lesson_key: str,
    copy_markdown: str,
    format_word_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    revision: str = "",
    local_transcript: bool = False,
) -> str:
    """Render the complete selectable transcript pane.

    All turns remain in the page's text tree; the scroll container clips visually.
    Both speakers are always shown regardless of the legacy display filter.
    Each settled segment keeps its canonical ID and time attributes. Chrome
    paragraphs also provide anchors within long segments for reading history.
    """
    blocks = _local_transcript_blocks(turns) if local_transcript else []
    seen_turn_ids: Dict[str, int] = {}
    for idx, turn in enumerate(() if local_transcript else turns):
        source = str(turn.get("source") or "student")
        label = SOURCE_LABELS.get(source, source.title())
        fallback_id, start_s = _stable_turn_id(turn, seen_turn_ids)
        turn_id = turn.get("segment_id") or fallback_id
        end_s = float(turn.get("end") or start_s)
        stamp = format_clock(start_s)
        if turn.get("timing") == "capture_clock_at_result_observation":
            stamp = f"≈{stamp}"
        words = turn.get("words")
        if words and format_word_fn is not None:
            body = " ".join(format_word_fn(w) for w in words)
        elif turn.get("display_lines"):
            body = "<br>".join(html.escape(line) for line in turn["display_lines"])
        else:
            body = html.escape(str(turn.get("text") or ""))
        blocks.append(
            f'<div class="turn live-turn {html.escape(source)}" '
            f'data-turn-id="{html.escape(turn_id)}" '
            f'data-turn-start="{start_s:.2f}" '
            f'data-turn-end="{end_s:.2f}" data-turn-source="{html.escape(source)}" '
            f'data-turn-idx="{idx}">'
            f'<span class="ts">[{stamp}]</span>'
            f'<span class="speaker">{html.escape(label)}:</span>'
            f'<span class="text">{body}</span>'
            f"</div>"
        )

    interim_map = interim or {}
    last_source = turns[-1].get("source") if turns else None
    for source in ("student", "teacher"):
        text = (interim_map.get(source) or "").strip()
        if not text:
            continue
        label = SOURCE_LABELS.get(source, source.title())
        if local_transcript:
            blocks.append(_local_interim_block(source, label, text, show_speaker=source != last_source))
            last_source = source
            continue
        blocks.append(
            f'<div class="turn live-turn {html.escape(source)} interim" data-interim="true">'
            f'<span class="ts live-interim-badge">[Live]</span>'
            f'<span class="speaker">{html.escape(label)} (interim):</span>'
            f'<span class="text">{html.escape(text)}</span>'
            f"</div>"
        )

    if not blocks:
        inner = (
            '<div class="live-empty-state">'
            "Transcript will appear here as speech is captured."
            "</div>"
        )
    else:
        inner = "".join(blocks)

    b64_payload = encode_copy_payload(copy_markdown)
    local_class = " local-transcript-pane" if local_transcript else ""
    return (
        f'<div id="live-transcript-pane" class="live-scroll-pane live-transcript-pane{local_class}" '
        f'tabindex="0" role="region" aria-label="Live lesson transcript" '
        f'data-lesson-key="{html.escape(lesson_key)}" '
        f'data-turn-count="{len(turns)}" data-revision="{html.escape(revision)}" '
        f'data-copy-b64="{b64_payload}">'
        f"{inner}"
        f"</div>"
    )


def render_live_ai_feedback_html(
    items: Optional[Sequence[Dict[str, Any]]] = None,
    status_text: Optional[str] = None,
) -> str:
    """Render the lower independent scroll region for live feedback."""
    if items:
        card_html: List[str] = []
        for idx, item in enumerate(items):
            category = html.escape(str(item.get("category") or "Observation"))
            priority = html.escape(str(item.get("priority") or "normal"))
            ts = html.escape(str(item.get("timestamp") or ""))
            summary = html.escape(str(item.get("observation") or item.get("summary") or ""))
            action = html.escape(str(item.get("action") or ""))
            snippet = html.escape(str(item.get("snippet") or ""))
            obs_id = html.escape(str(item.get("id") or idx), quote=True)
            state = html.escape(str(item.get("state") or ""))
            count = item.get("recurrence", 0)
            tags = []
            if count > 1:
                tags.append(f"{count} occurrences")
            if state and state != "active":
                tags.append(state.title())
            if item.get("provisional") and state != "provisional":
                tags.append("Provisional")
            tags_html = f'<span class="ai-card-ts">{" · ".join(tags)}</span>' if tags else ""
            evidence = "".join(f"<li>{html.escape(str(line))}</li>" for line in item.get("evidence", []))
            more_html = (
                f'<details class="ai-card-evidence" data-observation="{obs_id}">'
                f'<summary>Evidence</summary><ul>{evidence}</ul></details>' if evidence else ""
            )
            ts_html = f'<span class="ai-card-ts">[{ts}]</span> ' if ts else ""
            snippet_html = f'<div class="ai-card-snippet">"{snippet}"</div>' if snippet else ""
            action_html = f'<div class="ai-card-action">→ {action}</div>' if action else ""
            card_html.append(
                f'<div class="live-ai-card priority-{priority}" data-obs-idx="{idx}" data-obs-id="{obs_id}">'
                f'<div class="ai-card-header">{ts_html}'
                f'<span class="ai-card-cat">{category}</span>{tags_html}'
                f"</div>"
                f"{snippet_html}"
                f'<div class="ai-card-body">{summary}</div>'
                f"{action_html}{more_html}"
                f"</div>"
            )
        inner = f'<div class="live-ai-cards">{"".join(card_html)}</div>'
    else:
        msg = status_text or "Live monitoring not yet enabled."
        inner = f'<div class="live-ai-placeholder">{html.escape(msg)}</div>'

    return (
        '<div id="live-feedback-pane" class="live-scroll-pane live-feedback-pane" '
        'tabindex="0" role="region" aria-label="Live feedback">'
        f"{inner}"
        "</div>"
    )


def paginate_items(
    items: Sequence[Any],
    page: int,
    page_size: int = DEFAULT_INSPECTOR_PAGE_SIZE,
) -> Tuple[List[Any], int, int, int, int]:
    """Return (page_items, clamped_page, total_pages, start_idx_1based, end_idx_1based)."""
    total = len(items)
    size = max(1, int(page_size or DEFAULT_INSPECTOR_PAGE_SIZE))
    total_pages = max(1, math.ceil(total / size))
    clamped = max(1, min(int(page or 1), total_pages))
    start0 = (clamped - 1) * size
    end0 = min(start0 + size, total)
    page_items = list(items[start0:end0])
    start1 = start0 + 1 if total else 0
    return page_items, clamped, total_pages, start1, end0
