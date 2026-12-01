"""Pure helpers for the Phase 1 Live Teaching Workspace.

Kept separate from app.py so lesson context resolution, metadata persistence,
deterministic transcript snapshots, Markdown export, HTML escaping, and
inspector pagination can be imported and unit-tested cleanly without running
the Streamlit script.
"""

from __future__ import annotations

import base64
import html
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import lesson_library
import teaching_transcript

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
        sections.append("## Transcript (Settled Consensus)\n\n" + "\n\n".join(transcript_lines))
    else:
        sections.append("## Transcript (Settled Consensus)\nNo settled transcript yet.")

    if observations_markdown and observations_markdown.strip():
        sections.append("## Live AI Feedback\n\n" + _sanitize_markdown_text(observations_markdown))

    return "\n\n".join(sections) + "\n"


def encode_copy_payload(markdown_text: str) -> str:
    """Base64-encode UTF-8 Markdown into an attribute-safe ASCII string."""
    return base64.b64encode((markdown_text or "").encode("utf-8")).decode("ascii")


def render_live_context_strip_html(
    identity: Dict[str, Any],
    focus_areas: Sequence[str],
    objective: str,
    student_context: Optional[Dict[str, Any]],
    picker_student: str = "",
) -> str:
    """Compact always-visible main-page context bar for browser extraction & at-a-glance reference.

    Keeps the student identity, focus areas, edited objective, and bounded same-student
    notes/prior findings in visible main-page DOM text even while the Lesson context
    popover is closed, without consuming large vertical space.
    """
    student = identity.get("student") or "Unassigned"
    cleaned_picker = lesson_library.clean_student_name(picker_student)
    show_distinct_next = (
        not identity.get("is_draft")
        and cleaned_picker
        and cleaned_picker.casefold() != student.casefold()
    )
    lesson_name = identity.get("lesson_name") or ("Draft" if identity.get("is_draft") else "")
    normalized_focus = normalize_focus_areas(focus_areas)
    normalized_objective = normalize_objective(objective)

    identity_bits = [f'<span class="ctx-strip-student"><strong>{html.escape(student)}</strong></span>']
    if lesson_name:
        identity_bits.append(f'<span class="ctx-strip-muted">({html.escape(lesson_name)})</span>')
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
    """Render the adjustable horizontal divider between transcript and feedback panels."""
    return (
        '<div id="live-split-divider" class="live-split-divider" role="separator" '
        'aria-orientation="horizontal" aria-label="Resize transcript and feedback panels" '
        'aria-valuemin="25" aria-valuemax="80" aria-valuenow="60" tabindex="0" '
        'title="Drag or use Up/Down arrows to resize panels; double-click or press 0 to reset 60/40">'
        '<span class="live-split-grip" aria-hidden="true"></span>'
        '<button type="button" id="live-split-reset-btn" class="live-split-reset-btn" '
        'title="Reset split to 60/40" hidden>60/40</button>'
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
        '<div id="live-context-summary" class="live-context-summary" role="region" aria-label="Lesson context summary">'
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


def render_live_transcript_html(
    turns: Sequence[Dict[str, Any]],
    interim: Optional[Dict[str, str]],
    lesson_key: str,
    copy_markdown: str,
    format_word_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> str:
    """Render the complete selectable deterministic-consensus transcript pane.

    All turns remain in the page's text tree; the scroll container clips visually.
    Both speakers are always shown regardless of the legacy display filter.
    """
    blocks: List[str] = []
    for idx, turn in enumerate(turns):
        source = str(turn.get("source") or "student")
        label = SOURCE_LABELS.get(source, source.title())
        stamp = format_clock(turn.get("start", 0.0))
        words = turn.get("words")
        if words and format_word_fn is not None:
            body = " ".join(format_word_fn(w) for w in words)
        else:
            body = html.escape(str(turn.get("text") or ""))
        blocks.append(
            f'<div class="turn live-turn {html.escape(source)}" data-turn-idx="{idx}">'
            f'<span class="ts">[{stamp}]</span>'
            f'<span class="speaker">{html.escape(label)}:</span>'
            f'<span class="text">{body}</span>'
            f"</div>"
        )

    interim_map = interim or {}
    for source in ("student", "teacher"):
        text = (interim_map.get(source) or "").strip()
        if not text:
            continue
        label = SOURCE_LABELS.get(source, source.title())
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
            "The live transcript will appear here as soon as speech is captured. "
            "Both speakers and timestamps remain visible here for teaching and browser context."
            "</div>"
        )
    else:
        inner = "".join(blocks)

    b64_payload = encode_copy_payload(copy_markdown)
    return (
        f'<div id="live-transcript-pane" class="live-scroll-pane live-transcript-pane" '
        f'tabindex="0" role="region" aria-label="Live lesson transcript" '
        f'data-lesson-key="{html.escape(lesson_key)}" '
        f'data-turn-count="{len(turns)}" '
        f'data-copy-b64="{b64_payload}">'
        f"{inner}"
        f"</div>"
    )


def render_live_ai_feedback_html(
    items: Optional[Sequence[Dict[str, Any]]] = None,
    status_text: Optional[str] = None,
) -> str:
    """Render the lower independent scroll region for Live AI feedback (Phase 1 status + fixture cards)."""
    status = status_text or (
        "Phase 1 workspace active — live DeepSeek monitoring starts in Phase 2 after "
        "layout, recording continuity, and browser-context sign-off. Existing sentence "
        "feedback, prompt editing, and post-lesson tools remain available in Full tools."
    )
    parts = [
        f'<div class="live-ai-status-banner">'
        f'<span class="live-ai-badge">Phase 1</span> '
        f'<span>{html.escape(status)}</span>'
        f"</div>"
    ]

    if items:
        card_html: List[str] = []
        for idx, item in enumerate(items):
            category = html.escape(str(item.get("category") or "Observation"))
            priority = html.escape(str(item.get("priority") or "normal"))
            ts = html.escape(str(item.get("timestamp") or ""))
            summary = html.escape(str(item.get("observation") or item.get("summary") or ""))
            action = html.escape(str(item.get("action") or ""))
            snippet = html.escape(str(item.get("snippet") or ""))
            ts_html = f'<span class="ai-card-ts">[{ts}]</span> ' if ts else ""
            snippet_html = f'<div class="ai-card-snippet">"{snippet}"</div>' if snippet else ""
            action_html = f'<div class="ai-card-action">→ {action}</div>' if action else ""
            card_html.append(
                f'<div class="live-ai-card priority-{priority}" data-obs-idx="{idx}">'
                f'<div class="ai-card-header">{ts_html}'
                f'<span class="ai-card-cat">{category}</span>'
                f"</div>"
                f"{snippet_html}"
                f'<div class="ai-card-body">{summary}</div>'
                f"{action_html}"
                f"</div>"
            )
        parts.append(f'<div class="live-ai-cards">{"".join(card_html)}</div>')
    else:
        parts.append(
            '<div class="live-ai-placeholder">'
            "Observations from the live DeepSeek monitor will stream into this independently "
            "scrollable panel in Phase 2, grouped into Student language, Student performance, "
            "and Teacher feedback."
            "</div>"
        )

    return (
        '<div id="live-feedback-pane" class="live-scroll-pane live-feedback-pane" '
        'tabindex="0" role="region" aria-label="Live AI feedback">'
        f'{"".join(parts)}'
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
