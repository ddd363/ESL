# Phase 2 live teaching monitor

The monitor starts **Off** on startup, for each new lesson, and when opening a saved lesson. The switch sits in the Live feedback header. The existing `./run_app.sh` launcher uses DeepSeek by default with the configured key, endpoint and live model. Missing or malformed configuration appears in the feedback status and Settings. Development can select the local provider with `ESL_MONITOR_PROVIDER=mock`. A synthetic utterance such as “We discussed about the issue” produces a predictable mock language card after it settles.

## Phase 1 lifecycle verification

The targeted pre-implementation gate passed all four checks across the two corrections. An authenticated late Pause returned 409 after Resume and both tracks completed. Queued legacy feedback and utterance work and a prepared SDK request were blocked after authoritative End. Lease closure also fenced automatic dispatch before audio drain. A request already sent completed independently of End, and explicit retrospective work remained authorized.

Chromium replayed delayed Pause after Resume. Duplicate Resume and End acknowledgements matched, the delayed Pause returned 409, and FFmpeg decoded all 135,552 submitted samples on each track across seven sequences.

## What changed

| Source | Responsibility |
|---|---|
| [live_monitor.py](../live_monitor.py) | Capture-scoped worker, DeepSeek and mock providers, transport fence, per-lesson budgets, usage, atomic storage |
| [monitor_analysis.py](../monitor_analysis.py) | Speaker-specific sentence eligibility, default prompt, request construction, response validation, recurrence and revision reconciliation |
| [monitor_ui.py](../monitor_ui.py) | Feedback fragment, On/Off, filters, settings, review actions, errors, payload preview and copy option |
| [live_runtime.py](../live_runtime.py) | Shares authoritative capture transitions with the monitor and signals final transcript publication |
| [app.py](../app.py), [live_workspace.py](../live_workspace.py), [recorder component](../components/audio_recorder/index.html) | Existing layout and transcript export integration, selectable evidence cards, feedback reading anchor and new-feedback indicator |
| [.gitignore](../.gitignore), [monitor tests](../tests/test_live_monitor.py), [privacy tests](../tests/test_privacy_containment.py) | Data containment and mocked regressions |

### Defaults and limits

| Control | Default |
|---|---|
| Provider | DeepSeek with the existing API credentials and live configuration |
| Automatic monitoring | Off |
| Poll and context window | 20 seconds; up to 90 seconds of preceding dialogue |
| Analysis | Student language, student performance and teacher feedback, all enabled |
| Sensitivity | Selective, typically zero to two findings. Balanced and Detailed are available |
| Historical context | None. Bounded prior findings or a teacher-selected note excerpt can be enabled per lesson |
| Attempts and tokens | 120 attempts and 300,000 tokens per lesson, configurable |
| Concurrency and backlog | One request at a time, up to eight new sections and twelve preceding sections per batch, 180 seconds of new-speech backlog |
| Retry | One retry for a transient failure, with a three-second backoff and a fresh authorization and budget check |

Cost estimates use the published **peak** cache-hit, cache-miss and output rates for `deepseek-flash` verified on December 2, 2026. A different live model still tracks usage and shows that a cost estimate is unavailable. The provider uses non-thinking mode and JSON output. The threshold reserves capacity for the full output allowance and a conservative input estimate. Unknown usage from a sent failure consumes its allowance. Connection failures count against the attempt limit, and the UI distinguishes total attempts from sent requests. [Model and pricing](https://api-docs.deepseek.com/quick_start/pricing/) · [Thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/) · [JSON output](https://api-docs.deepseek.com/guides/json_mode/)

### Lifecycle and evidence

The dedicated worker reads detached `transcript_revision.json` snapshots and uses finalized canonical words and segment IDs. The capture binds each batch to the lesson, capture generation and activation. The worker checks admission, dispatch, the HTTP/1.1 header-send boundary, retry, and publication. The body and response I/O run outside lifecycle locks. Browser events mirror the server state.

An activation starts at the current capture position, with a small allowance for audio still in transit. The first activation may include earlier dialogue as context. Re-enabling limits both analysis and context to the new activation. Pause gates new submissions and permits a previously sent result to publish while its activation remains authorized. Off and authoritative End reject unpublished observations from that activation. Accounting for previously sent requests can still be saved after revocation. There is no automatic post-End analysis.

The prompt is editable and can be reset in Settings. Its response contract is a JSON object with an `observations` array. Each item has a category, priority, reference IDs, observation, action and issue family. Empty arrays are valid. The application derives excerpts and timestamps from canonical evidence, rejects malformed replies and disputed evidence, and treats dialogue and notes as analytical data. It validates each finding independently and keeps valid siblings. Canonical quotes must match cited speech, while clearly introduced teaching examples can use new wording. Settings shows validation diagnostics without storing the raw reply. Repeat examples count distinct supporting utterances. A later revision can update a supporting example or retract it. Save, dismiss, mark addressed and restore are separate from evidence validity.

Accepted observations, evidence, action state, recurrence, processing checkpoints and usage are atomically written to the lesson's `live_monitor.json`. Older lessons open without migration. The last valid record is recoverable after a failed replacement. Prompt and application settings are stored locally under `outputs/`. Historical disclosure and selected note text are kept per lesson in session memory. The request preview stays local and is cleared when monitoring is switched off or its configuration changes. Payloads use generic speakers, relative times, bounded dialogue, current teaching context, and recent findings. Dialogue, objectives and selected notes can include identifying information. Audio, paths, the roster and credentials are absent from the request body.

The canonical transcript stays accessible in the main page and in Copy lesson context regardless of feedback filters. A copy setting adds accepted observations when selected. The Open WebUI snapshot endpoint returned canonical words in recording and pause and no active lesson after End in a synthetic bridge smoke test.

## Verification

### Automated

- The full isolated suite ran **313 tests**, with **310 passes** and **three existing skips** requiring real lesson fixtures. Syntax checks and `git diff --check` passed.
- The SDK and mocked transport recorded zero sends when Off, when there was no newly eligible dialogue, or when End intervened before dispatch. A production-path HTTP transport test held TCP setup until after authenticated End, then observed **zero HTTP writes**. Separate tests covered Pause, failed-write recovery, stale completions, revoked retries, two-activation context isolation, uncertain evidence, revisions and teacher actions.
- Synthetic activity fixtures exercised IELTS, professional and technical English, interviews, conversation, targeted language practice and system design. Those fixtures verify payload and response handling. Pedagogical judgment by the live model is a separate pilot outcome.

### Chromium

- The 352 × 764 teaching viewport retained the **107 px** recording toolbar and **60/40** split. The transcript kept the same reading anchor and **2.72 px** offset through a late timestamp revision. Feedback and transcript scrolling were independent. Full tools retained upload and speaker drafts, and the short viewport retained its 57/43 fallback.
- With monitoring Off, the delayed PCM regression completed all **424,832 samples per track** across 19 sequences. The clipboard contained the canonical revision, early/middle/late transcript text and the synthetic student note. The forced component remount retained divider operation.
- With monitoring enabled, stalled, toggled Off and back On, and budget-limited in one capture, Chromium sent **three mocked HTTP requests** with **zero retries**. The stalled failure recorded one unknown-usage allowance. Audio continued while that request was blocked. Both tracks decoded to exactly **2,829,184 samples** across 119 sequences. Accepted observations and the saved action survived the Full tools round trip and historical reopening. Filters made zero sends and the optional clipboard export included accepted feedback.

- In a separate Chromium scenario, a custom prompt survived reload and reset to the default. A new observation arrived while the feedback pane was scrolled to 195 px. The reading position and transcript scroll held, and the new-feedback indicator moved to the latest observation when clicked.

In the monitor browser fixture, the synthetic ASR update appeared in the transcript after 0.79 seconds and in feedback after 10.16 seconds with a five-second monitor setting. The ordinary committed transcript interval during that capture was 5.0–6.0 seconds, consistent with the five-second autosave interval and the one-second watcher. The existing publication path was sufficient.

[Narrow live panel](phase2-monitor/monitor-narrow.png) · [Settings disclosure](phase2-monitor/monitor-settings.png) · [Wide live panel](phase2-monitor/monitor-wide.png) · [Incoming feedback while reading](phase2-monitor/monitor-reading.png)

### Performance replay

The accelerated 75-minute replay published 900 canonical revisions and ran 225 polls over 6,075 synthetic words. It temporarily raised the budgets for the replay. On this host, canonical grouping and publication took 66.1 ms median and 184.9 ms at the 95th percentile. Monitor snapshot reading and evidence validation took 31.2 ms median and 93.5 ms at the 95th percentile. Poll, mock response and associated writes took 10.1 ms median and 18.7 ms at the 95th percentile. End-of-speech to mock poll was 8.39 seconds median and 18.39 seconds maximum. Peak process RSS was 69.8 MiB, the final canonical snapshot was 1.34 MiB and the monitor file was 233.4 KiB. The replay sent 225 mock requests with 409,576 mock input tokens and 25,425 mock output tokens. These figures exclude real network and provider latency.

## Owner testing and rollback

The remaining owner checks are the physical audio devices, authenticated ChatGPT sidebar retrieval, and usefulness during a live lesson. Browser verification used fake microphones and loopback-only fixtures. The provider-default change was verified through the existing launcher and a mocked SDK transport. It made **zero real DeepSeek requests**. Each capture still needs explicit activation. Lesson use will establish feedback quality, latency and usefulness.

The [Phase 2 rollback patch](phase2-monitor/phase2.patch.gz) is based on the worktree immediately after the targeted Phase 1 checks. Stop the app after ending and verifying any active recording. From the repository root, run `gzip -dc docs/phase2-monitor/phase2.patch.gz | git apply --check --reverse -` and, if it passes, `gzip -dc docs/phase2-monitor/phase2.patch.gz | git apply --reverse -`. Restart the app and reopen the browser tab. Keep local audio, transcripts, and monitor records. The patch reverses only the Phase 2 source and test changes over the verified Phase 1 baseline.
