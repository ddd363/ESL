# Live lesson chats in Open WebUI

Open WebUI is the teaching interface. Streamlit remains the recorder and runs its existing transcription pipeline. Teaching mode is opt-in through the launcher. The bridge is pinned to Open WebUI **0.13.5** and runs a single Open WebUI worker on loopback.

## Launch

1. Have the existing Open WebUI 0.13.5 environment, FFmpeg, and the existing ESL Conda environment available. The launcher uses `~/open-webui-env/bin/python` by default. Set `ESL_OPEN_WEBUI_PYTHON` if your existing environment is elsewhere. Keep the DeepSeek key in `.env.project1.local` or export it before launch.
2. From the repository, start both applications with the exact email you will use in Open WebUI.

   ```bash
   ESL_TEACHING_TEACHER_EMAIL=teacher@example.com ./run_teaching.sh
   ```

3. Open **http://127.0.0.1:8091/**. On a new installation, create the local Open WebUI account with this email. If another account is already administering the instance, approve the teaching account there. The bridge creates **ESL Live Lesson** and **Teaching references** for the configured account after it is active.
4. Open **Workspace → Knowledge → Teaching references**. On first launch the bridge imports `dimensions.md` and `stock exercises.docx` from the Obsidian vault’s `NEW EXERCISE BANK` folder. Allow time for local indexing before the first lesson. Maintain subsequent edits and additional files in this native collection. Set `ESL_TEACHING_REFERENCE_DIR` to use a different source folder, or to an empty string for manual uploads only.
5. Select the student in Streamlit at **http://127.0.0.1:8501/** and start recording. Keep the recorder tab open. The lesson appears in the native Open WebUI sidebar. Ask questions there as usual.

Use `ESL_TEACHING_INTERVAL_S` to change the default 30-second publication interval for new recordings. The clock is captured audio time. Questions flush available transcript immediately and can update a partially published interval. Updates that arrive during a reply wait for the reply to finish. No periodic inference runs.

## Student context

- The bridge looks in the selected student’s Obsidian folder for `profile.md`, then `Lesson Notes.md`, then `<roster name> Lesson Notes.md`. Override the root with `ESL_TEACHING_VAULT_ROOT`. For other note names use `student-profiles.json` in the Open WebUI data directory or set `ESL_TEACHING_PROFILE_MAP` to the mapping file. Map exact roster names to approved Markdown paths relative to the student vault root.
- Put an optional lesson objective in the recording’s `lesson.json` under `objective` before its chat is created. The bridge adds a bounded read-only profile excerpt and findings from up to three earlier same-student lessons with completed feedback. Missing profiles and missing prior analyses are skipped.
- Native chats permanently store transcript messages and the selected student context. DeepSeek receives those messages when the teacher asks a question. Keep the teaching collection curated and avoid importing the entire vault.

## Shutdown and maintenance

End the lesson in Streamlit and let the recording finalize. Check the final transcript has reached its Open WebUI chat, then press **Ctrl-C** in the launcher terminal. The launcher stops both local processes. Open WebUI history and the SQLite transcript outbox stay in `~/.local/share/esl-open-webui/` by default. Keep that directory with its database, uploads, vector index, and outbox when backing up. The recorder’s ignored `audio/*/teaching_session.json` files provide the recording identities and final handoff for recovery.

Alternate settings include `ESL_OPEN_WEBUI_DATA_DIR`, `ESL_OPEN_WEBUI_PORT`, `ESL_RECORDER_PORT`, `ESL_OPEN_WEBUI_PYTHON`, and `ESL_TEACHING_MODEL`. The last setting selects the DeepSeek base model when the native preset is first created. Change an existing preset in Workspace → Models. Use the version pin and rerun the browser suite before changing Open WebUI.

The pre-send flush includes finalized words available from the recorder at the time of the question. If the recorder becomes unavailable mid-lesson, existing chat messages remain saved and the bridge rejects a new question until it can read a live or finalized snapshot. Managed lesson chats support sending new questions on the live conversation tail. Native regeneration and branching are disabled for these chats.

## Compact transcript view for Chrome

In `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select `integrations/open_webui/transcript_view`. Reload the lesson chat at `http://127.0.0.1:8091/`. The extension is scoped to that address. If your launcher uses a different Open WebUI port, update the port in the extension’s `manifest.json` and reload it in Chrome.

Consecutive transcript messages appear as a single block. The current block stays open and older blocks have an expand control. Timestamps display `MM:SS` and show the full range on hover. Student lines have stronger emphasis. Disabling the extension and reloading restores the original view. Saved chat messages and provider requests use their existing content and IDs throughout.

## Verification

Use Python 3.12 with the pinned Open WebUI package and `playwright==1.65.2`, plus Google Chrome at its standard macOS path. These commands use isolated local accounts, temporary directories, and ports.

```bash
PYTHONPATH="$PWD" python -B integrations/open_webui/verify_browser.py
PYTHONPATH="$PWD" python -B integrations/open_webui/simulate_lesson.py
PYTHONPATH="$PWD" python -B integrations/open_webui/verify_transcript_view.py
```

The first command replays the Option 3 browser suite against a local mock. The second sends synthetic inputs to real DeepSeek and records latency and usage. It advances 60 minutes of audio time faster than wall time, feeds fixture ASR at the provider boundary, records both PCM tracks through the existing ingestion server, and uses a synthetic document and local fixture embeddings to exercise native knowledge retrieval. It does not use the microphones or pay for ASR calls. The third loads the unpacked extension in Playwright’s existing Chromium build, exercises a synthetic lesson against a local mock, and writes before-and-after screenshots to the printed run directory.
