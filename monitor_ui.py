"""Compact Streamlit controls for the live teaching monitor."""

import html
import os
from dataclasses import replace

import streamlit as st

import live_monitor as monitor
import live_runtime
import live_workspace
from transcript_persistence import REVISION_FILE
from monitor_analysis import CATEGORIES, DEFAULT_PROMPT, HISTORY_MODES, SENSITIVITY

FILTERS = ("All", *CATEGORIES.values(), "High priority", "Saved or addressed", "Dismissed or retracted")


def _capture(folder, *, closed=False):
    capture = live_runtime.capture_from_event(st.session_state.get("capture_ref") or {}, closed=closed)
    return capture if capture and capture.lesson_dir == folder else None


def _settings(identity):
    if "monitor_settings" not in st.session_state:
        st.session_state.monitor_settings = monitor.load_settings()
    lesson_key, mode, excerpt = st.session_state.get("monitor_history", ("", "None", ""))
    if lesson_key != identity["lesson_key"]:
        mode, excerpt = "None", ""
    return replace(st.session_state.monitor_settings, history_mode=mode), excerpt


def _history(identity, settings, excerpt):
    if settings.history_mode == "Selected note excerpt":
        return excerpt.strip()[:1200] or None
    if settings.history_mode == "Previous findings":
        context = (st.session_state.get("lesson_context_cache") or {}).get("data") or {}
        if identity["student"] and (context.get("student") or "").casefold() == identity["student"].casefold():
            # The existing summaries prefix findings with a date or folder label.
            return [
                summary.rsplit(": ", 1)[-1][:350]
                for summary in context.get("previous_lessons", [])[:3]
                if ": " in summary
            ] or None
    return None


def _toggle(identity, key):
    capture = _capture(identity["lesson_dir"])
    if not capture or not capture.require_ownership:
        return
    settings, excerpt = _settings(identity)
    with capture.monitor_init_lock:
        if capture.monitor is None:
            if monitor.provider_configuration_error(key):
                return
            capture.monitor = monitor.CaptureMonitor(capture, monitor.build_provider(key))
        capture.monitor.configure(settings, _history(identity, settings, excerpt))
        capture.monitor.toggle()


def _stamp(folder):
    answer = []
    for name in (monitor.FILENAME, REVISION_FILE):
        try:
            stat = os.stat(os.path.join(folder, name))
            answer.append((stat.st_ino, stat.st_mtime_ns))
        except OSError:
            answer.append(None)
    return folder, tuple(answer)


def _saved(folder):
    stamp = _stamp(folder)
    cache = st.session_state.get("monitor_history_cache") or {}
    if cache.get("stamp") != stamp:
        record, error = monitor.review_saved(folder)
        cache = {"stamp": _stamp(folder), "record": record, "error": error}
        st.session_state.monitor_history_cache = cache
    return cache


def _apply_action(folder, worker, item_id, action):
    if worker:
        worker.action(item_id, action)
    elif folder:
        try:
            monitor.saved_action(folder, item_id, action)
            st.session_state.monitor_history_cache = None
        except (OSError, ValueError):
            st.session_state.monitor_ui_error = "Could not save the feedback action."


def _filter_matches(item, selected):
    visible = item["valid"] and item["teacher_action"] != "dismissed"
    if selected == "Dismissed or retracted":
        return not visible
    if selected == "Saved or addressed":
        return visible and item["teacher_action"] in ("saved", "addressed")
    if selected == "High priority":
        return visible and item["priority"] == "high"
    return visible and selected in ("All", CATEGORIES[item["category"]])


def _cards(observations):
    for item in observations:
        examples = [example for example in item["examples"] if example["valid"]] or item["examples"]
        if not examples:
            continue
        evidence = [row for example in examples for row in example["evidence"]]
        primary = next((row for row in evidence if row["new"]), evidence[0])
        provisional = all(any(row.get("provisional") for row in example["evidence"]) for example in examples)
        yield {
            "id": item["id"], "category": CATEGORIES[item["category"]],
            "priority": item["priority"], "observation": item["observation"], "action": item["action"],
            "timestamp": live_workspace.format_clock(primary["start"]), "snippet": "" if provisional else primary["text"],
            "provisional": provisional,
            "recurrence": item["recurrence"],
            "state": ("provisional" if provisional and item["teacher_action"] == "active" else item["teacher_action"]) if item["valid"] else "retracted",
            "evidence": [
                f'{live_workspace.format_clock(row["start"])} · {row["speaker"].title()} · {row["text"]}'
                for row in evidence if not row.get("provisional")
            ],
        }


def _review_controls(identity, worker, observations):
    key = identity["lesson_key"]
    if "monitor_filter" not in st.session_state:
        st.session_state.monitor_filter = "All"
    choice = st.selectbox(
        "Show feedback", FILTERS, index=FILTERS.index(st.session_state.monitor_filter), key="monitor_filter_widget",
    )
    st.session_state.monitor_filter = choice
    if observations:
        by_id = {item["id"]: item for item in observations}

        def label(item_id):
            item = by_id[item_id]
            state = item["teacher_action"] if item["valid"] else "retracted"
            return f'{item["observation"][:75]} · {state}'

        item_id = st.selectbox(
            "Review an observation", tuple(by_id), format_func=label, index=None, key=f"monitor_review_{key}",
        )
        if item_id:
            cols = st.columns(2)
            for i, (label_text, action) in enumerate((
                ("Save", "saved"), ("Mark addressed", "addressed"),
                ("Dismiss", "dismissed"), ("Restore", "active"),
            )):
                cols[i % 2].button(
                    label_text, key=f"monitor_action_{action}", on_click=_apply_action,
                    args=(identity["lesson_dir"], worker, item_id, action),
                    disabled=by_id[item_id]["teacher_action"] == action,
                )
    return choice


def _reset_prompt():
    st.session_state.monitor_prompt = DEFAULT_PROMPT


def _settings_controls(identity, worker, view, configuration_error):
    settings, excerpt = _settings(identity)
    mode = monitor.provider_mode()
    st.caption(
        f'{mode} mode · {settings.max_requests:,} attempts and '
        f'{settings.max_tokens:,} tokens per lesson, including retries. Turning AI off stops new '
        'submissions. Already sent requests can finish and incur charges.'
    )
    if configuration_error:
        st.warning(configuration_error)
    st.caption(
        "DeepSeek mode sends newly settled dialogue, bounded preceding dialogue, speaker labels, "
        "relative times, uncertainty, lesson focus and objective, recent feedback, and optional context "
        "selected below. Chrome local can also send stable interim text for provisional coaching suggestions. "
        "Dialogue, objectives and notes may contain identifying information."
    )
    st.checkbox("Include live feedback when copying lesson context", key="monitor_copy_widget",
                value=st.session_state.get("monitor_copy", False))
    st.session_state.monitor_copy = st.session_state.monitor_copy_widget
    if view["error"] or view["save_error"] or st.session_state.get("monitor_ui_error"):
        with st.expander("Error details"):
            st.text(view["error"] or view["save_error"] or st.session_state.monitor_ui_error)
    usage = view["usage"]
    attempts = usage["attempts"] + usage["connection_failures"]
    if attempts:
        average = usage["latency_ms"] / attempts / 1000
        st.caption(
            f'{attempts} attempts ({usage["attempts"]} sent) · {usage["responses"]} responses · {usage["failures"]} failures · '
            f'{usage["retries"]} retries · {usage["unknown"]} unknown usage · {average:.1f}s average'
        )
        batch = view.get("last_batch") or {}
        if "evidence_to_reply_ms" in batch:
            st.caption(f'Latest Chrome feedback: {batch["evidence_to_reply_ms"] / 1000:.1f}s from observed evidence · '
                       f'{batch["response_ms"] / 1000:.1f}s request')
        tokens = f'{usage["input"]:,} input ({usage["cached"]:,} cached) · {usage["output"]:,} output'
        if mode == "DeepSeek":
            cost = (
                f'${usage["estimated_usd"]:.4f} peak-rate estimate'
                if monitor.deepseek_model() == monitor.MODEL else "Cost estimate unavailable for this model"
            )
            tokens += f" · {cost}"
        st.caption(tokens)
    with st.form("monitor_settings_form", border=False):
        interval = st.number_input("Poll every (seconds)", 5, 120, settings.interval, step=1)
        context = st.number_input("Preceding dialogue (seconds)", 0, 180, settings.context_seconds, step=5)
        sensitivity = st.selectbox("Sensitivity", tuple(SENSITIVITY), index=tuple(SENSITIVITY).index(settings.sensitivity))
        categories = st.multiselect("Categories to analyse", tuple(CATEGORIES), list(settings.categories), format_func=CATEGORIES.get)
        history = st.selectbox("Optional student context for this lesson", HISTORY_MODES,
                               index=HISTORY_MODES.index(settings.history_mode), key="monitor_history_choice")
        note = st.text_area("Selected profile or lesson-note excerpt", value=excerpt, max_chars=1200, key="monitor_excerpt",
                            help="Only sent with Selected note excerpt. Clear when no longer needed.")
        requests = st.number_input("Request attempts per lesson", 1, 360, settings.max_requests)
        tokens = st.number_input("Token budget per lesson", 2000, 2_000_000, settings.max_tokens, step=1000)
        prompt = st.text_area("Monitoring prompt", value=settings.prompt, max_chars=6000, height=160, key="monitor_prompt")
        st.form_submit_button("Load default prompt", on_click=_reset_prompt, help="Load it into the editor, then apply settings.")
        applied = st.form_submit_button("Apply settings")
    if applied:
        updated = monitor.Settings.from_dict({
            "interval": interval, "context_seconds": context, "sensitivity": sensitivity, "categories": categories,
            "history_mode": history, "max_requests": requests, "max_tokens": tokens, "prompt": prompt,
        })
        try:
            monitor.save_settings(updated)
            st.session_state.monitor_settings = replace(updated, history_mode="None")
            st.session_state.monitor_history = (identity["lesson_key"], history, note)
            st.session_state.monitor_ui_error = ""
            if worker:
                worker.configure(updated, _history(identity, updated, note))
        except (OSError, ValueError):
            st.session_state.monitor_ui_error = "Could not save monitoring settings."
    if view["preview"]:
        with st.expander("Last payload (local preview)"):
            st.json(view["preview"])


def _render(identity, api_key):
    folder = identity["lesson_dir"]
    configuration_error = monitor.provider_configuration_error(api_key)
    active = None if st.session_state.get("lesson_loaded") else _capture(folder)
    closed = _capture(folder, closed=True) if active is None else None
    worker = (active or closed).monitor if active or closed else None
    if worker:
        view = worker.view()
    else:
        cache = _saved(folder) if folder and not active else {}
        record = cache.get("record") or monitor.read_record(None)
        view = {
            "enabled": False, "paused": False, "status": "Off", "observations": record["observations"],
            "usage": record["usage"], "preview": None,
            "error": (record.get("last_batch") or {}).get("validation_error", ""),
            "save_error": cache.get("error", ""),
        }
    observations = view["observations"]
    st.session_state.monitor_copy_items = (
        identity["lesson_key"],
        "\n".join(
            f'[{card["timestamp"]}] {card["category"]} · {card["observation"]} → {card["action"]}'
            for card in _cards(item for item in observations if _filter_matches(item, "All"))
            if not card["provisional"]
        ),
    )
    if st.session_state.get("monitor_bound_key") != identity["lesson_key"]:
        st.session_state.monitor_bound_key = identity["lesson_key"]
        for field in ("monitor_history_choice", "monitor_excerpt"):
            st.session_state.pop(field, None)
    with st.container(key="monitor_header"):
        title, toggle, filters, settings = st.columns([2, 1, 1, 1])
        with title:
            st.markdown('<span class="live-panel-title">Live feedback</span>', unsafe_allow_html=True)
        with toggle:
            enabled = view["enabled"]
            st.button(
                "AI On" if enabled else "AI Off", key="monitor_toggle",
                type="primary" if enabled else "secondary", on_click=_toggle, args=(identity, api_key),
                disabled=(
                    not active or not active.require_ownership or active.paid_dispatch_closed
                    or (not enabled and bool(configuration_error))
                ),
                help="Turn automatic monitoring off" if enabled else "Turn automatic monitoring on for this recording",
            )
        with filters:
            with st.popover("Filter"):
                selected = _review_controls(identity, worker, observations)
        with settings:
            with st.popover("Settings"):
                _settings_controls(identity, worker, view, configuration_error)
    cards = list(_cards(item for item in observations if _filter_matches(item, selected)))
    # Retain the existing injectable feedback fixture for the Phase 1 layout tests.
    cards = cards or (st.session_state.get("live_ai_feedback_items") or [])
    status = "Paused" if view["paused"] else view["status"]
    if status == "Reply rejected":
        status += " · See Settings"
    if not view["enabled"] and configuration_error:
        status = "Off · DeepSeek setup required"
    if view["enabled"] and monitor.provider_mode() == "Mock":
        status += " · Mock"
    body = live_workspace.render_live_ai_feedback_html(cards, status_text="No observations to show.")
    count = sum(len(item["examples"]) for item in observations)
    st.markdown(
        f'<div class="live-feedback-shell"><div class="monitor-status" role="status">'
        f'{html.escape(status)} <button type="button" id="monitor-new-feedback" data-count="{count}" hidden>New feedback ↓</button>'
        f'</div>{body}</div>', unsafe_allow_html=True,
    )


render = st.fragment(run_every=1)(_render)
