const QUALITY = "command";
const diagnosticEvents = new Set([
  "start-request", "audiostart", "retry-scheduled", "recognition-gap",
  "recognition-error", "track-error", "start-timeout", "drain-timeout",
]);

export async function prepareLocal(url, install = false) {
  const api = await import(`${url}/local-recognition.js`);
  const Recognition = api.getLocalRecognition();
  const options = api.packOptions(QUALITY);
  if (install && !await Recognition.install(options)) throw new Error("Chrome could not install its English pack.");
  const state = await Recognition.available(options);
  if (state !== "available") throw new Error(`English Command pack is ${state}. Use Prepare local.`);
  return api.LocalTrackRecognition;
}

export function createLocalCapture(request, identity, nativePunctuation, status) {
  const lanes = new Map();
  let epoch = 0;
  let running = false;
  let timer;
  const send = (body, at = epoch, timeout = 1100) =>
    request("/lesson/local", { ...identity, epoch: at, ...body }, timeout);

  function enqueue(lane, body) {
    const at = epoch;
    lane.pending = lane.pending.then(async () => {
      try {
        await send({ source: lane.source, ...body }, at, body.kind === "final" ? 1800 : 1100);
      } catch (error) {
        if (error.status === 409 || body.kind === "interim") return;
        try {
          await send({ source: lane.source, ...body }, at, body.kind === "final" ? 1800 : 1100);
        } catch (retry) {
          if (retry.status !== 409 && epoch === at) status(lane.source, "Transcript delivery unconfirmed", true);
        }
      }
    });
  }

  function start(Recognition, sources, at) {
    epoch = at;
    running = true;
    for (const [source, input] of sources) {
      const lane = lanes.get(source) ?? { source, offset: 0, pending: Promise.resolve() };
      lanes.set(source, lane);
      const track = input.mediaStream?.getAudioTracks()[0]?.clone();
      if (!track) {
        status(source, "No live input", true);
        continue;
      }
      const forwardResult = (kind, result) => enqueue(lane, {
        kind, attempt: lane.offset + result.attempt, index: result.resultIndex, text: result.text,
      });
      lane.recognition = new Recognition({
        track, quality: QUALITY, nativePunctuation,
        status: (message, error) => status(source, message, error),
        diagnostic: (event, details) => {
          if (diagnosticEvents.has(event)) enqueue(lane, {
            kind: "diagnostic", event, attempt: lane.offset + (details.attempt ?? details.afterAttempt ?? lane.recognition.attempt),
            code: details.code, gap_ms: details.gapMs,
          });
        },
        final: (result) => forwardResult("final", result),
        provisional: (result) => forwardResult("unconfirmed", result),
        interim: (_text, partials, attempt) => {
          if (!partials?.size && lane.interims?.length) {
            enqueue(lane, {kind: "clear-interim", attempt: lane.offset + (attempt ?? lane.recognition.attempt)});
          }
          lane.interims = partials ? [...partials.values()].map((result) => ({
            kind: "interim", attempt: lane.offset + attempt, index: result.resultIndex, text: result.text,
          })) : [];
        },
      });
      lane.recognition.start();
    }
    timer = setInterval(() => {
      for (const lane of lanes.values()) {
        if (lane.interimInFlight) continue;
        const at = epoch;
        lane.interimInFlight = true;
        Promise.allSettled((lane.interims ?? []).map(body => send({ source: lane.source, ...body }, at)))
          .finally(() => { lane.interimInFlight = false; });
      }
    }, 850);
  }

  async function stop(action, sequence) {
    clearInterval(timer);
    const fence = send({ kind: "boundary", action, control_seq: sequence }, epoch, 750).catch(() => {});
    running = false;
    const drain = Promise.all([...lanes.values()].map(async (lane) => {
      const current = lane.recognition;
      if (current) {
        await current.stop(action === "end" ? "stop" : "pause");
        lane.offset += current.attempt;
        lane.recognition = undefined;
      }
      await lane.pending;
    }));
    let deadline;
    await Promise.race([Promise.all([fence, drain]), new Promise(resolve => {
      deadline = setTimeout(() => {
        for (const lane of lanes.values()) {
          lane.recognition?.cancel("stop");
          status(lane.source, "Transcript drain unconfirmed", true);
        }
        resolve();
      }, 3750);
    })]).finally(() => clearTimeout(deadline));
  }

  function cancel() {
    clearInterval(timer);
    running = false;
    for (const lane of lanes.values()) lane.recognition?.cancel();
  }

  return { start, stop, cancel, get running() { return running; } };
}
