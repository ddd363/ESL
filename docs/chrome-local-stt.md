# Chrome local transcription in the ESL application

## Run a lesson

1. Launch the ESL app as usual with `./run_app.sh` and open it in Google Chrome.
2. Choose the student and select **Chrome local** in the recorder's **Transcription** selector. **Cloud consensus** is the default for a fresh page.
3. Click **Prepare local** before the first lesson on this origin. Chrome may need internet access to install or register the `en-US` Command pack. Choose the teacher microphone and BlackHole under **Mics** as usual.
4. Start the lesson. The recorder shows local recognition status for each track. A recognizer failure is reported independently of audio saving. Pause, Resume and End use the existing recording controls.
5. To use the browser's native punctuation, check **Chrome native punctuation** before Start. The default preserves Chrome's raw decoder output and uses the standalone word-preserving punctuation model if installed. On a fresh checkout, run [SetupPunctuation.command](../components/local_speech_prototype/SetupPunctuation.command) once to install that optional model. Both punctuation paths process text on this Mac.

DeepSeek remains separately controlled by the Live feedback switch. If enabled, it sends eligible transcript text and the selected teaching context to DeepSeek. Chrome local still sends no audio to a cloud transcription provider. Copy lesson context and Open WebUI keep their existing controls for sharing lesson text.

## Engine and transcript boundaries

The engine is bound to the authorized lesson when capture starts. Recording uses the same teacher/student tracks, PCM sequence and sample acknowledgements, disk writer, and browser recovery backups in both modes. Chrome receives clones of the recording tracks. Muting or aborting a clone never stops the source track. Local Pause and End fence new monitoring dispatch before the bounded recognizer drain. The existing audio boundary and finalization still own recording completion.

Cloud stream creation, chunk dispatch, watchdog recovery, and cloud audio jobs for saved Chrome lessons are gated by the capture engine or saved provenance. An unavailable Chrome model leaves a visible gap while recording continues. There is no automatic engine change. In a mid-lesson change, provider offsets, pending audio, existing consent, and already-issued provider requests would all need a new explicitly authorized boundary. Pause and Resume keep the current engine. For the pilot, finish the capture and select the other engine for the next capture.

Local canonical revisions contain speaker-labelled segments and empty cloud word arrays. Each segment has a stable speaker/attempt/result ID, untouched `raw_text`, separate display text and lines, and approximate observation anchors on the per-track recorded sample clock. These anchors locate when Chrome showed the result. They do not locate each spoken word or describe exactly where a sentence began and ended. No word times or confidence scores are inferred. Unconfirmed boundary speech is kept in transcription diagnostics and excluded from the canonical dialogue.

The existing live transcript and feedback panes retain their own scroll containers. The canonical export, Obsidian sync, ChatGPT lesson-context copy, and Open WebUI handoff consume the local segment text with provenance. Historical cloud lessons continue to use the existing word pipeline and historical local lessons reopen from their canonical segment revisions.

## Transcript presentation

Consecutive Chrome results from the same speaker flow into paragraphs. The pane uses sentence and clause boundaries when available and a size limit for long unpunctuated passages. Speaker labels appear at changes of speaker. The first result time is shown in the group, and the other original result times remain on their segment anchors and available on hover. Interim speech stays in a lightly shaded Live block. The browser can reflow the text at narrower widths, while the scroll controller tracks the original segment and word offset within it.

| Punctuation approach | What the comparison showed |
| --- | --- |
| Chrome native | Worked offline in installed Chrome 158.0.8127.108. It marked questions and statements, but attached “Yesterday” to the preceding question in the synthetic test. Native marks are preserved when this option is selected. |
| Local model | The existing model adds useful periods and question marks, but also proposed a comma in “I, buy two book”. The reader accepts only aligned punctuation additions and filters obvious artifacts such as commas splitting a subject from its verb or a question word from its auxiliary. Ambiguous sentence boundaries can still be misplaced. |
| Deterministic formatting | Capitalizes sentence starts, skips common abbreviations when finding boundaries, and wraps long passages without adding guessed sentence endings. It also works when the optional local model is unavailable. |

These changes affect the reader only. The raw recognized words, grammar, canonical revisions, timestamps, DeepSeek evidence and lesson-context copy retain their existing data. Formatting makes no network requests. At 360 px and 1,024 px, the Chrome fixture kept the held reading anchor within 0.15 px through interim replacements and final insertions in both themes.

## Provisional DeepSeek coaching

Chrome can wait about a minute before finalizing continuous speech. With monitoring enabled, a window of 20 interim words becomes eligible after remaining identical for at least two seconds with four words following it. The existing monitor interval and authorization still govern submission. For a provisional window, DeepSeek can select from a small set of general coaching prompts. The application displays the selected prompt as provisional. It rejects provisional grammar findings, quotes, high-priority claims, and findings that mix final and interim citations.

Each window has a stable ID and text fingerprint. The same window is submitted once even if Chrome repeats it. An exact final match confirms the evidence without another submission for the same window. A changed or withdrawn hypothesis retracts a dependent suggestion. Provisional suggestions are omitted from the copied lesson context. A monitored synthetic test exercised this before any final existed. The timing and usefulness of actual DeepSeek replies during teaching still need a lesson trial.

## Check a practical lesson

- In **Session health**, inspect each track's approximate first interim from recognizer open, final delay from the first interim, latest restart gap, final count, errors and unconfirmed count. These are observations on the recording clock and browser event intervals, not word-level latency.
- In **Live feedback settings**, compare the latest evidence-to-reply delay and request time with the observation. Check whether a stable-interim coaching suggestion appeared before a long final and whether it was later confirmed or withdrawn.
- During Pause and End, stop speaking and wait for the save acknowledgement. Check both recordings and the canonical transcript after reopening the lesson. Short gaps and final-word loss can still happen after a forced restart or a drain timeout.
- Chrome's local model and the app have previously been tested with synthetic streams. Physical devices, the usual conferencing load, and authenticated ChatGPT/Open WebUI use should be checked in a representative lesson.

## Verification

Installed Chrome exercised the real Streamlit recorder with two synthetic inputs and external browser requests blocked. Cloud consensus was the initial selection. Chrome local captured both speakers, resumed after Pause, preserved raw grammar, and published a labelled lesson-context copy and a complete canonical revision. A second capture used native punctuation and forced the student recognizer to fail. The teacher transcription and both audio tracks continued. Recorded sample counts matched the server writer counters, and the two Ogg tracks per capture decoded within one sample of those counts after resampling.

Both captures produced an Obsidian export in an isolated vault and a closed Open WebUI teaching handoff. The existing Obsidian overwrite guard kept the complete note and wrote a sidecar for the second, incomplete transcript from the same minute. The Python suite passed 320 tests with three fixture-dependent skips, and seven standalone JavaScript tests passed. The local-engine tests used configured mock cloud providers and observed zero streamer creation calls. The DeepSeek tests used a mock responder.

## Scoped rollback

Finish the current recording, then restart the production launcher with:

```sh
ESL_ENABLE_CHROME_STT=0 ./run_app.sh
```

This disables new Chrome local captures at both the recorder and ingestion endpoint. Previously saved local lessons remain readable and retain their engine metadata. Start the launcher without that setting to re-enable the selector.
