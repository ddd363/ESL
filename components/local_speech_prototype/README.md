# Chrome on-device speech prototype

**Recommendation.** Pilot standalone local captions. Keep the existing cloud consensus for teaching feedback and the official lesson transcript. Chrome kept two recognizers running for an hour offline on the 8 GB M1 MacBook Air. Muted finalization improved the last words in paired tests, and an unexpected restart can still split a phrase. The installed build offered only Command quality and exposed no usable word timing or confidence. A full lesson under the normal workload remains to be tested.

## Launch and test both inputs

1. Double-click [Launch.command](Launch.command) in Finder, or run `./components/local_speech_prototype/Launch.command` from the repository. The base prototype needs Google Chrome and Python 3. The launcher opens `http://127.0.0.1:8769/` and uses the optional local punctuation model if installed. Keep the Terminal window open. If that port is in use, pass `--port 8770` and use the new address consistently.
2. While online, choose **Command** under **English (US) model** and click **Install pack** if Chrome offers it. Wait for **Local pack ready**. Click **Check pack** if Chrome reports that a download is in progress.
3. Click **Enable / refresh inputs** and allow microphone access for the loopback page. Choose **MacBook Air Microphone** or your teaching microphone under Teacher and **BlackHole 2ch** under Student. Both devices were visible to macOS on the test machine.
4. Send only the remote participant's playback to BlackHole. For a conference, select BlackHole as the conferencing app's speaker, or use an existing macOS Multi-Output Device with BlackHole and your headphones if you also need to hear the participant. Leave the conferencing microphone on the teacher's physical mic. Use headphones to reduce speaker bleed into the teacher input.
5. Click **Start**. Speak a short phrase and send a different phrase to BlackHole. The matching meters should move and each phrase should appear only in its own pane. Try overlapping speech. Then try **Pause** and **Resume**. Pause and End mute both inputs immediately. The app gives Chrome about 1.3 seconds of silence to finish pending speech, then asks it to stop and releases the inputs. Resume reopens the same selections. After **End**, use **Export JSON** before starting another session or closing the tab.
6. For a conference-free test, generate an invented line with `say -v Rishi -o /tmp/esl-local-student.aiff 'Yesterday I buy two book at the market.'`. Route a local player to BlackHole or the Multi-Output Device and play that file while you speak a different line into the teacher mic.

### Offline check

After **Local pack ready**, leave Chrome and the launcher running. Start transcribing, then turn off Wi-Fi and disconnect any other internet connection. Use the microphone and local file playback for this test. The loopback page remains available. Speak fresh phrases into both routes and check that both panes continue. Try Pause and Resume while disconnected.

A cold browser start is a separate check. If Chrome shows **Local pack setup required**, use **Install pack** and confirm **Local pack ready** before a session. Chrome can mask cached pack availability until the origin requests installation. [Web Speech API download masking](https://webaudio.github.io/web-speech-api/#download-masking)

## Punctuation and long results

On December 4, 2026, stock Chrome **158.0.8127.107** on this Mac exposed `unspokenPunctuation`, with a default of `false`. Setting it to `true` added punctuation in offline `en-US` Command recognition from an existing audio track. It kept deliberately ungrammatical phrases such as “I am agree” and “She did not went” in these fixtures. It also repeatedly attached “Yesterday” to the preceding question. In a shorter comparison, the first punctuated final arrived about 3.1 seconds after the first unpunctuated final. [Chrome 151 release notes](https://developer.chrome.com/release-notes/151#web-speech-api-unspoken-punctuation)

In the continuous-speech comparison, both settings returned their first final at about **63.5 seconds** after the start request. The raw final had 184 words and the punctuated final had 178. Chrome kept listening throughout. The native switch changed formatting and the distribution of words across results. It did not provide a reliable per-sentence final boundary.

The prototype splits display text on sentence boundaries and limits unbroken lines to **24 words**, preferring a nearby clause break when available. Long interim text wraps as it arrives. The optional model adds punctuation to finals and supplies additional sentence breaks. Neither operation tells Chrome to stop, restart, or finalize early. A displayed group keeps its Chrome result timestamp. The line breaks have no independent audio timestamps.

The selected English Edge-Punct-Casing INT8 model weighs **7.1 MiB** plus vocabulary. A one-thread CPU evaluation on this Mac took about **7 ms** for 24 words and **21 ms** for 184 words, excluding browser transport. The 268 MB quantized Horizon Labs model is another local option and was not benchmarked here. The Sherpa package returns punctuation and casing. The prototype extracts only the suggested `.`, `,`, and `?` marks after aligning the model output to Chrome’s exact word sequence. If alignment fails, it displays the original recognizer output with line breaks. Punctuation can still place a sentence or question boundary incorrectly, especially in continuous speech. [Sherpa pre-trained models](https://k2-fsa.github.io/sherpa/onnx/punctuation/pretrained_models.html) · [Horizon Labs model card](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)

The model is installed on the test Mac. On a fresh checkout, run [SetupPunctuation.command](SetupPunctuation.command) once while online, then restart [Launch.command](Launch.command). Setup downloads the model and installs its pinned runtime in a private environment under this prototype. Model inference runs offline. Without the model, the launcher still runs and displays short lines. Each exported final keeps Chrome’s untouched `text` and provides its formatted `displaySegments` separately.

With the browser’s internet access blocked, the updated prototype displayed its two 184-word finals as 26 teacher lines and 20 student lines. The interim display wrapped before either final arrived, and each recognizer started only once. The exported punctuation matched every original token exactly apart from added marks. Chrome itself still makes recognition and normalization choices, such as recognizing “one hundred twenty three” as `123` with either native-punctuation setting.

## Capabilities on the installed Chrome

Tested on December 3, 2026 with installed Google Chrome **158.0.8127.107**, macOS **26.5.2**, Apple M1 MacBook Air, **8 GB** RAM. Browser tests used isolated Chrome profiles and synthetic audio. macOS detected the physical microphone and BlackHole. The headless tests supplied Web Audio tracks to Chrome and did not capture from either physical route.

| Check | Result |
| --- | --- |
| On-device enforcement | Chrome accepted and retained `processLocally = true`. All app recognition starts also require that setting to read back as true. |
| Language pack | `en-US` Command reported `downloadable` in a fresh profile. The install call returned `true`, and availability then returned `available`. The language and engine directories occupied about 220 MiB in the test profile. |
| Quality options | Chrome exposed Command, Dictation and Conversation. Command was available after installation. Dictation and Conversation both reported `unavailable` on this installation. |
| Existing audio track | `start(track)` accepted live Web Audio `MediaStreamTrack` inputs. Different text from each source reached only its corresponding recognizer in the controlled test. |
| Two simultaneous sessions | Two independent recognizers ran in one tab with overlapping inputs. Aborting one left the other running. |
| Continuous and interim results | Both recognizers delivered multiple finals across several utterances in a single attempt, along with changing interim hypotheses. |
| Timing and confidence | JavaScript delivery time is usable for a rough transcript timeline. The installed build exposed neither word offsets nor `speechStartTime` and `speechEndTime` on recognition results. The result alternative had a confidence field, but every final in the benchmark returned `1.0`, including wrong and clipped text. |
| Grammar fidelity | The app keeps Chrome’s raw text and derives the display by adding punctuation and line breaks. Chrome exposed no verbatim or grammar-correction setting in the tested API. The synthetic sample preserved the six deliberately ungrammatical constructions, including “I am agree” and “She did not went”. Chrome also changed “every day” to “everyday”. This does not establish fidelity on human learner speech. |

The quality setting is a model capability requirement. Selecting a higher quality does not make Chrome install one it reports unavailable. [Chrome 150 release notes](https://developer.chrome.com/release-notes/150#web-speech-api-on-device-recognition-quality)

## Privacy and offline verification

The Python server binds only to IPv4 loopback and serves fixed assets. With the optional punctuation model enabled, the browser sends final text to the same loopback origin for in-memory inference. The server accepts this request only from the prototype's own origin and returns punctuation marks. The Content Security Policy blocks external page connections and blocks all page connections when punctuation is disabled. Audio passes to Chrome through the two live tracks. Chrome can contact its component service during pack setup. Transcripts and diagnostics are retained in the page until the user downloads JSON locally.

The test harness checked external HTTPS access in a temporary browser profile, then switched the profile's proxy to reject external requests and closed its open proxy tunnels. The same HTTPS check failed. Chrome's tab was also set to offline and reported `navigator.onLine === false`. In a separate app test, both recognizers delivered new finals after the same cutoff mid-session without restarting. That test also verified interim output, Pause and Resume, release of both tracks, independent restart after an abort, and the downloaded JSON contents. The Mac's network connection was kept available for other applications.

A separate cold-start probe used a fresh loopback origin with the pack files already on disk. Chrome initially reported Command as `downloadable`. Starting immediately produced `language-not-supported`. In a repeat with the browser offline, calling `install()` for that origin returned `true` and made the cached pack `available` within the next 750 ms check. The prototype gates Start on the pack state and displays errors on a lane if Chrome loses the capability during a session.

## Initial performance and reliability

The benchmark used two independent Web Audio destinations on the actual installed Chrome build. macOS `say` rendered short phrases with local US, UK, Indian, Irish, and South African English voices. The dual run scheduled the student clips about 380 ms after teacher clips, producing substantial overlap. Onset and end latency compare the requested Web Audio playback times with the instant JavaScript handled a recognition event. These are approximate fixture measurements and exclude real conferencing and audio-device latency.

| Short offline run | Final results | Median first interim from onset | Median final from clip end |
| --- | --- | --- | --- |
| Single track, 29.5 s | 5 of 6 clips had a final. The last stayed interim. | 0.69 s | 0.94 s |
| Dual track, 57.5 s | 24 of 24 clips had a final. Two finals delivered on stop each dropped the last word. | Teacher 0.59 s, student 0.66 s | Teacher 0.86 s, student 0.90 s. The stop-triggered tail results took 3.36–3.51 s. |
| Dual track, 3 min 49 s | 96 of 96 clips had a final. Neither recognizer ended early. Both stop-triggered finals again lost their last word. | Teacher 0.61 s, student 0.64 s | Teacher 0.86 s, student 0.89 s. The stop-triggered tail results took 6.57–6.70 s. |

- **Resource use.** Sampling the isolated Chrome process tree every 3 seconds gave median CPU of **5.3% of one core** for the single run, **7.8%** for the short dual run and **12.3%** for the longer dual run. Observed peaks were **17.9%**, **30.9%** and **37.5%**. Summed process RSS medians were **930 MiB**, **690 MiB**, and **907 MiB**, with a **1,453 MiB** peak in the longer dual run. RSS can count shared pages repeatedly and moved considerably as Chrome warmed up. These are browser totals, including the harness tab and helpers, and do not measure incremental recognizer memory.
- **Restart behavior.** In a separate forced-abort run, audio restarted about **350 ms** after the teacher ended and **303 ms** after the student ended. The teacher abort was mid-utterance. “The blue bicycle is beside the library” came back as “Is beside the library”. The student abort was between clips and subsequent speech came through. No unsolicited duplicate finals appeared. The app logs restarts and deduplicates final result indices within each attempt. It preserves legitimate repeated text across attempts, and it has no audio replay buffer to recover missed speech.
- **Silence.** Both recognizers stayed open through 34 seconds of initial silence and finalized the first phrase after it on each track. The last teacher phrase stayed interim, and the last student word was clipped on stop.
- **Timestamp precision.** Export uses relative monotonic event-delivery times in milliseconds and includes pauses. The browser's result event timestamp differed from callback time by as much as 33 seconds for the first finals after the silence. Callback time identifies when the result arrived. Use it to inspect latency and restart gaps. Use the recorded audio clock for word or utterance alignment in any future integration.
- **Synthetic accuracy.** In the short dual run, case- and punctuation-insensitive word error was 1 edit over 76 teacher reference words and 5 edits over 78 student reference words. Four student edits came from two instances of Chrome joining “every day” into “everyday”. The student side used regional synthetic voices and deliberate grammar errors. Human learner accents, hesitations, overlapping voices on a single route, background noise and code-switching remain unmeasured.

### 60–90-minute lesson check

This prototype is suitable for a supervised captioning trial. Before using it for lesson feedback, run a representative 60–90-minute session with the normal Chrome tabs, video call and ESL application open. Include long silences, rapid turns, overlap, and a few deliberately ungrammatical sentences. Export the JSON and compare it with a locally retained reference recording or a hand-marked sample. Check per-speaker latency, misses, duplicates, unexpected end-to-restart intervals, learner-word accuracy and preservation of marked grammar errors. Compare Activity Monitor CPU, memory pressure and swap against the same workload without the prototype. The synthetic runs establish continuity for the test inputs. They leave reliability and memory headroom under this workload unverified.

## Follow-up on stop and restart behavior

### Graceful finalization

Pause and End disable the live audio tracks immediately. Chrome receives silence for up to 1.3 seconds before the app calls `stop()`. The app then waits up to 1.8 seconds for Chrome's end event before aborting. This caps the normal browser-side wait at about 3.1 seconds. Each input is released independently when it finishes. The app never reopens a recognizer during an intentional pause or end.

In three paired offline runs of “She did not went to the office,” immediate `stop()` returned “She did not went to the” every time. The 1.3-second quiet drain returned the complete sentence in all three. Stop was requested approximately 180 ms before, 150 ms after, and 750 ms after the scheduled end of the clip. In a separate isolation check, a distinct phrase played after the cutoff appeared in the unmuted control and never appeared in the muted track's interim or final results. This confirms that the drain did not process fresh speech after the cutoff in this browser test.

Five more pairs used three phrases and delays up to 5.5 seconds after the scheduled clip end. Across all eight pairs, immediate Stop produced two complete finals, four clipped finals and two missing finals. Muted finalization produced eight complete finals. This is a small synthetic sample with repeated phrases.

The drain gives the model time to finish speech it already received. Results can still be incomplete if playback cuts off mid-word, the service terminates unexpectedly, or Chrome has no recoverable hypothesis. A final supplied by Chrome remains in `results`. If Chrome never finalizes the last hypothesis, or returns a shortened final with a fuller matching interim at Pause or End, the app keeps the last usable interim as **Unconfirmed**. These lines have their own `provisionalResults` array in the export. `alternativeToFinal` identifies an alternative for the same attempt and result index. Confirm or discard it against the source audio before using it as evidence.

### Unexpected restarts

The app reopens the affected recognizer on the next timer turn after the first unexpected end. Repeated quick failures still back off and eventually surface an error. The second recognizer keeps running. The previous attempt's last interim is kept as unconfirmed if Chrome had yet to finalize it. The export reports `recognition-gap` with the attempt IDs and gap in milliseconds between audio events. This is a browser event interval and cannot identify the precise samples missed.

| Forced mid-phrase abort | Previous 250 ms retry | Immediate retry |
| --- | --- | --- |
| 950 ms into the same clip | 315 ms to new audio start | 63 ms |
| 1,300 ms into the same clip | 295 ms to new audio start | 82 ms |

In the updated app, forcing an abort while the teacher said “The blue bicycle is beside the library” produced an unconfirmed “The” and a new final “Bicycle is beside the library” after a 67 ms restart gap. The student track continued uninterrupted. A shorter gap reduces exposure, but even a fast restart loses decoder context. The prototype does not join fragments across attempts. A rolling replay buffer or overlapping recognizers could provide some of that context, with added latency and a risk of duplicate or reordered text. Chrome has no resume-from-sample or replay cursor. Without reliable timing and deduplication, neither approach is justified for live captions on this machine.

### Segment timing and quality checks

Default Chrome **158.0.8127.107** still exposed only delivery-time timing in actual recognition results. A separate temporary profile with the experimental Web Speech Timestamps feature exposed `speechStartTime` and `speechEndTime` in seconds on the attempt's audio timeline. For a clip scheduled about 1.80–3.58 s into the attempt, Chrome reported 1.71–4.05 s in the muted trial. The range gives a useful coarse location, with timing uncertainty at its edges. It does not locate individual words or describe a restart gap. The prototype keeps the flag-independent delivery clock and never presents it as audio time. [Chromium timestamp implementation](https://chromium.googlesource.com/chromium/src/+/60e7e25285380ae43d1db53677e9bbc665f3c330)

The normal and experimental profiles both reported Dictation and Conversation as `unavailable` for on-device `en-US`, including a test with the two recognizer feature switches enabled in the temporary profile. Command remains the usable model on this installation. Chromium uses separately gated model paths for higher quality, so exposing the quality names is insufficient. The launcher uses stock Chrome settings. [Chrome quality options](https://developer.chrome.com/release-notes/150#web-speech-api-on-device-recognition-quality) · [Chromium model selection](https://chromium.googlesource.com/chromium/src/+/HEAD/chrome/browser/speech/on_device_speech_recognition_util.cc)

### One-hour offline continuity test

The real-time test completed in **60 min 17 s** on December 4, 2026. Two independent Web Audio tracks replayed the synthetic phrase set in 129 rounds, with overlapping teacher and student speech. Default local Command recognition delivered **1,548 finals for 1,548 scheduled clips**, split evenly between the tracks. Each recognizer stayed on its first attempt, with zero errors, unexpected ends, or duplicate finals. One student final lost its last word at the harness's intentional immediate Stop. This run exercised the stock recognition engine. The updated muted drain and recovery were tested separately in the actual prototype.

Median final delivery was **0.79 s** after the scheduled clip end on each lane and the 95th percentile was **0.88 s**. That excludes conferencing and physical input latency. Across 60 one-minute samples, median browser-process CPU was **20.1% of one core**, with a **40.9%** sampled peak. Summed RSS had a **533 MiB** median and **961 MiB** sampled peak. These are headless Chrome process-tree measurements from the test session. A representative 60–90-minute lesson with conferencing, physical devices, and the ESL application is the remaining operational check.

### Lifecycle regression checks

`node --test components/local_speech_prototype/recognition.test.mjs` exercises immediate mute, the bounded stop drain, preserving unconfirmed speech separately, duplicate-final suppression, and fast independent recovery. An isolated Chrome run also tested the actual launcher, two synthetic streams, the mid-session offline cutoff, Pause and Resume, forced abort of one lane, and the downloaded JSON.

## Future integration assessment

Start with an **optional local caption lane** on the existing browser recorder. Keep the cloud word path as the current default until a representative lesson confirms accuracy and stability. Advance to a persisted Local mode once the segment path can preserve transcript and evidence contracts. Hybrid comparison can wait until there is a reason to use Chrome output beyond displaying captions.

| Concern | Integration boundary |
| --- | --- |
| Recording | Add Chrome recognition beside the browser's existing AudioWorklet capture in `components/audio_recorder/index.html`. Attach it to recognition-only clones of the selected teacher and student tracks. That lets Pause or End mute recognition without cutting off production PCM delivery or changing the authoritative last chunk. Keep the existing `TrackRecorder`, chunk acknowledgements, pause accounting and recording manifests. |
| Provider selection and privacy | Store a separate transcription mode for each capture, independent of the existing AudioWorklet capture mode. Preflight the local model and permissions before starting Local. Enforce the selected mode server-side at cloud stream creation, chunk dispatch and automatic recovery. Gate any automatic post-lesson ASR as well. If Chrome fails, keep recording with an explicit transcription gap or error and give the operator control over a new capture. Local mode makes zero cloud speech requests. |
| Transcript persistence | Use locally submitted final segment records keyed by lesson, capture generation, speaker, attempt and result index. Reuse the recorder's authenticated loopback boundary and atomic revision publisher. Persist transcript mode, segment text, timing provenance, optional start/end times on the sample clock, and gaps. The current `segments` entries contain IDs and ranges, so the local representation needs text and metadata. Allow a short, bounded window for finals from already captured audio after Pause or End, independently of the paid dispatch fences. Ignore stale and duplicate submissions. Leave word evidence empty for local segments. |
| DeepSeek monitoring | Phase 2 currently extracts and settles evidence from consensus words and uses timing, sentence IDs and uncertainty to qualify citations. Add a segment-aware reader before enabling it in Local mode. Use stable speaker and evidence IDs, only eligible finals, realistic settlement bounds, and explicit uncertainty for Chrome text. Keep the monitor's activation, privacy controls, dispatch fences and revision behavior. Optional DeepSeek text analysis remains a separate external action controlled by its existing switch. |
| ChatGPT integration | Feed the existing transcript display and **Copy lesson context** from the selected canonical transcript revision. Preserve the current speaker labels, DOM structure, timestamps where available and optional accepted observations. Those outputs already consume turn text. Exclude provisional hypotheses and make timing provenance explicit. Test live and saved lesson retrieval with the existing ChatGPT workflow before switching the canonical Local path on. |

Reliable segment times are sufficient for speaker-labelled captions, coarse playback anchors and the existing text handoff. Chrome's default delivery times are useful only for coarse display. For finer alignment, validate stable browser segment times against each track's acknowledged sample clock across pauses and attempts. A local-only level meter or VAD could supply approximate speech windows, but linking those to Chrome finals would also need validation. `live_consensus.py` requires per-word timing and provider confidence, and `monitor_analysis.py` currently derives sentences from timed words. Fabricating a start and end for each word would undermine both. Build a native segment path, with word-level highlighting and uncertainty-dependent analysis only where supported by evidence.

All implementation for this follow-up lives in the standalone prototype directory.
