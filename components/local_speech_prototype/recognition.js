const QUICK_END_MS = 20_000;
const START_LIMIT_MS = 8_000;
const QUIET_DRAIN_MS = 1_300;
const DRAIN_LIMIT_MS = 1_800;
const MAX_QUICK_RETRIES = 5;

const ERROR_HELP = {
  "language-not-supported": "The selected local pack is unavailable. Check the pack before restarting.",
  network: "Chrome reported a network error in local mode. Check the local pack before restarting.",
  "audio-capture": "Chrome could not use this input. Check the device and reopen it with Pause and Resume.",
  "not-allowed": "Chrome denied recognition. Check the site's microphone permission and macOS privacy settings.",
  "service-not-allowed": "Chrome denied access to its local recognition service.",
};

export const LANGUAGE = "en-US";

export function getLocalRecognition() {
  const Recognition = window.SpeechRecognition ?? window.webkitSpeechRecognition;
  if (!window.isSecureContext || !Recognition ||
      !("processLocally" in Recognition.prototype) ||
      typeof Recognition.available !== "function" || typeof Recognition.install !== "function") {
    throw new Error("This Chrome build or page context does not expose on-device speech recognition.");
  }
  return Recognition;
}

export function packOptions(quality) {
  const options = { langs: [LANGUAGE], processLocally: true };
  if (quality) options.quality = quality;
  return options;
}

function moreCompleteThan(text, finalText) {
  const normalize = (value) => value.toLowerCase().trim().replace(/[.!?…]+$/u, "");
  const partial = normalize(text);
  const final = normalize(finalText);
  return partial.length > final.length && partial.startsWith(final);
}

export class LocalTrackRecognition {
  constructor({ track, quality, status, diagnostic, final, interim, provisional, nativePunctuation = false }) {
    this.track = track;
    this.quality = quality;
    this.nativePunctuation = nativePunctuation;
    this.status = status;
    this.diagnostic = diagnostic;
    this.final = final;
    this.interim = interim;
    this.provisional = provisional;
    this.attempt = 0;
    this.quickEnds = 0;
    this.running = false;
    this.inputEvents = new AbortController();
  }

  start() {
    this.running = true;
    this.track.addEventListener("ended", () => {
      this.fail("The input disconnected. Reconnect it, then Pause and Resume.");
    }, { signal: this.inputEvents.signal });
    this.open();
  }

  open() {
    if (!this.running) return;
    if (this.track.kind !== "audio" || this.track.readyState !== "live") {
      this.fail("The selected input has no live audio track.");
      return;
    }

    let recognition;
    try {
      const Recognition = getLocalRecognition();
      recognition = new Recognition();
      recognition.processLocally = true;
      recognition.lang = LANGUAGE;
      recognition.continuous = true;
      recognition.interimResults = true;
      if ("unspokenPunctuation" in Recognition.prototype) recognition.unspokenPunctuation = this.nativePunctuation;
      if (this.nativePunctuation && recognition.unspokenPunctuation !== true) {
        throw new Error("This Chrome build cannot enable native punctuation.");
      }
      if (this.quality) recognition.quality = this.quality;
      if (recognition.processLocally !== true ||
          (this.quality && recognition.quality !== this.quality)) {
        throw new Error("Chrome could not enforce the requested local recognition settings.");
      }
    } catch (error) {
      this.fail(error.message);
      return;
    }

    const run = {
      recognition,
      attempt: ++this.attempt,
      startedAt: performance.now(),
      listeners: new AbortController(),
      nextFinalIndex: 0,
      partials: new Map(),
    };
    this.run = run;
    const listen = (type, fn) => recognition.addEventListener(type, fn, { signal: run.listeners.signal });
    for (const type of ["start", "audiostart", "speechstart", "speechend", "audioend", "nomatch"]) {
      listen(type, () => this.diagnostic(type, { attempt: run.attempt }));
    }
    listen("audiostart", () => {
      clearTimeout(run.startTimer);
      if (this.gap) {
        const { since, afterAttempt } = this.gap;
        this.diagnostic("recognition-gap", {
          attempt: run.attempt,
          afterAttempt,
          gapMs: Math.round(performance.now() - since),
        });
        this.gap = undefined;
      }
      if (this.running) this.status("Listening locally");
    });
    listen("audioend", () => { run.audioEndedAt = performance.now(); });
    listen("result", (event) => this.receive(run, event));
    listen("error", (event) => {
      this.diagnostic("recognition-error", { attempt: run.attempt, code: event.error, message: event.message });
      if (this.running && !["no-speech", "aborted"].includes(event.error)) {
        this.fail(ERROR_HELP[event.error] ?? `Recognition error: ${event.error}.`);
      }
    });
    listen("end", () => this.closed(run));
    this.status(this.attempt === 1 ? "Starting local recognition…" : "Reopening local recognition…");
    this.diagnostic("start-request", { attempt: run.attempt });
    run.startTimer = setTimeout(() => {
      this.diagnostic("start-timeout", { attempt: run.attempt });
      this.closed(run);
      recognition.abort();
    }, START_LIMIT_MS);

    try {
      recognition.start(this.track);
    } catch (error) {
      this.fail(`Chrome could not accept the selected audio track: ${error.message}`);
    }
  }

  receive(run, event) {
    const partials = new Map();
    const deliveredAt = performance.now();
    for (let index = run.nextFinalIndex; index < event.results.length; index++) {
      const result = event.results[index];
      const alternative = result[0];
      if (!alternative) continue;
      if (!result.isFinal) {
        if (alternative.transcript.trim()) {
          const previous = run.partials.get(index);
          partials.set(index, previous?.text === alternative.transcript ? previous : {
            text: alternative.transcript,
            deliveredAt,
            resultIndex: index,
          });
        }
        continue;
      }
      run.nextFinalIndex = index + 1;
      this.quickEnds = 0;
      this.final({
        text: alternative.transcript,
        attempt: run.attempt,
        resultIndex: index,
        deliveredAt,
      });
      if (run.boundary) {
        const candidate = [run.partials.get(index), run.cutoffPartials.get(index)]
          .filter((partial) => partial && moreCompleteThan(partial.text, alternative.transcript))
          .sort((first, second) => second.text.length - first.text.length)[0];
        if (candidate) this.keepProvisional(run, candidate, run.boundary, true);
      }
    }
    run.partials = partials;
    this.interim(Array.from(partials.values(), ({ text }) => text).join(" "), partials, run.attempt);
  }

  keepProvisional(run, partial, reason, alternativeToFinal = false) {
    this.provisional({ ...partial, attempt: run.attempt, reason, alternativeToFinal });
  }

  detach(run, reason) {
    clearTimeout(run.startTimer);
    clearTimeout(run.quietTimer);
    clearTimeout(run.drainTimer);
    run.listeners.abort();
    this.run = undefined;
    this.interim("");
    if (reason) {
      const unfinished = new Map([...(run.cutoffPartials ?? []), ...run.partials]);
      for (const [index, partial] of unfinished) {
        if (index >= run.nextFinalIndex) this.keepProvisional(run, partial, reason);
      }
    }
    run.finish?.();
  }

  closed(run) {
    this.diagnostic("end", { attempt: run.attempt, expected: !this.running });
    this.detach(run, run.boundary ?? "restart");
    if (!this.running) return;

    this.gap ??= { since: run.audioEndedAt ?? performance.now(), afterAttempt: run.attempt };
    const stable = run.nextFinalIndex > 0 || performance.now() - run.startedAt >= QUICK_END_MS;
    this.quickEnds = stable ? 0 : this.quickEnds + 1;
    if (this.quickEnds > MAX_QUICK_RETRIES) {
      this.fail("Chrome repeatedly ended recognition. Check the input and use Pause and Resume.");
      return;
    }
    const delayMs = this.quickEnds <= 1 ? 0 : 250 * 2 ** (this.quickEnds - 2);
    this.status("Recognition ended. Restarting locally…");
    this.diagnostic("retry-scheduled", { afterAttempt: run.attempt, delayMs });
    this.retryTimer = setTimeout(() => this.open(), delayMs);
  }

  fail(message) {
    this.cancel("input error");
    this.status(message, true);
    this.diagnostic("track-error", { message });
  }

  cancel(reason) {
    this.running = false;
    clearTimeout(this.retryTimer);
    this.inputEvents.abort();
    if (this.run) {
      const { recognition } = this.run;
      this.detach(this.run, this.run.boundary ?? reason);
      recognition.abort();
    }
    this.track.stop();
  }

  async stop(boundary) {
    this.running = false;
    clearTimeout(this.retryTimer);
    const run = this.run;
    if (run) {
      // Disabled tracks produce silence while Chrome finishes already submitted speech.
      this.track.enabled = false;
      clearTimeout(run.startTimer);
      run.boundary = boundary;
      run.cutoffPartials = run.partials;
      this.status("Finishing captured speech…");
      this.diagnostic("input-muted", { attempt: run.attempt, boundary });
      await new Promise((finish) => {
        run.finish = finish;
        run.quietTimer = setTimeout(() => {
          run.drainTimer = setTimeout(() => {
            this.diagnostic("drain-timeout", { attempt: run.attempt });
            this.cancel();
          }, DRAIN_LIMIT_MS);
          try {
            run.recognition.stop();
          } catch {
            this.cancel();
          }
        }, QUIET_DRAIN_MS);
      });
    }
    this.cancel();
  }
}
