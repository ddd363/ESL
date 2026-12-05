import assert from "node:assert/strict";
import { test } from "node:test";

import { LocalTrackRecognition } from "./recognition.js";

class TestRecognition extends EventTarget {
  static available() {}
  static install() {}

  get processLocally() { return this.local; }
  set processLocally(value) { this.local = value; }

  start(track) {
    assert.equal(this.processLocally, true);
    assert.equal(this.quality, "command");
    assert.equal(track.readyState, "live");
    this.track = track;
    TestRecognition.starts.push(this);
  }

  stop() { this.stopRequested = true; }

  abort() { this.emit("end"); }

  emit(type, fields = {}) {
    this.dispatchEvent(Object.assign(new Event(type), fields));
  }

  result(...results) {
    this.emit("result", {
      results: results.map(([transcript, isFinal]) => ({ 0: { transcript }, isFinal })),
    });
  }
}

function setup(t) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  globalThis.window = { SpeechRecognition: TestRecognition, isSecureContext: true };
  const calls = TestRecognition.starts = [];
  const track = Object.assign(new EventTarget(), {
    kind: "audio",
    readyState: "live",
    enabled: true,
    stop() { this.readyState = "ended"; },
  });
  const finals = [];
  const provisional = [];
  const diagnostics = [];
  const lane = new LocalTrackRecognition({
    track,
    quality: "command",
    status: () => {},
    diagnostic: (type, details) => diagnostics.push({ type, ...details }),
    interim: () => {},
    final: (result) => finals.push(result),
    provisional: (result) => provisional.push(result),
  });
  lane.start();
  calls[0].emit("audiostart");
  return { lane, track, calls, first: calls[0], finals, provisional, diagnostics };
}

test("End mutes at once, drains finals once, and does not restart", async (t) => {
  const { lane, track, calls, first, finals, provisional } = setup(t);
  first.result(["She did not went to the office", false]);
  const finished = lane.stop("stop");
  assert.equal(track.enabled, false);
  t.mock.timers.tick(1299);
  assert.equal(first.stopRequested, undefined);
  first.result(["She did not went to the office", true]);
  first.result(["She did not went to the office", true]);
  t.mock.timers.tick(1);
  assert.equal(first.stopRequested, true);
  first.emit("end");
  await finished;
  t.mock.timers.tick(5000);
  assert.deepEqual(finals.map(({ text }) => text), ["She did not went to the office"]);
  assert.equal(provisional.length, 0);
  assert.equal(track.readyState, "ended");
  assert.equal(calls.length, 1);
});

test("a shortened final leaves its fuller boundary hypothesis unconfirmed", async (t) => {
  const { lane, first, finals, provisional } = setup(t);
  first.result(["Look at the green notebook", false]);
  const finished = lane.stop("pause");
  first.result(["Look at the green notebook", true], ["Next sentence", false]);
  first.result(["Look at the green notebook", true], ["Next", true]);
  first.emit("end");
  await finished;
  assert.deepEqual(finals.map(({ text }) => text), ["Look at the green notebook", "Next"]);
  assert.deepEqual(provisional.map(({ text, alternativeToFinal, reason }) => [text, alternativeToFinal, reason]),
    [["Next sentence", true, "pause"]]);
});

test("an unexpected end retains the pending hypothesis and reopens the same track", (t) => {
  const { lane, track, first, calls, provisional, diagnostics } = setup(t);
  first.result(["The blue bicycle", false]);
  first.emit("audioend");
  first.emit("end");
  t.mock.timers.tick(0);
  assert.equal(calls.length, 2);
  assert.equal(calls[1].track, track);
  calls[1].emit("audiostart");
  assert.deepEqual(provisional.map(({ text, reason }) => [text, reason]), [["The blue bicycle", "restart"]]);
  assert.ok(diagnostics.some(({ type, afterAttempt, attempt }) =>
    type === "recognition-gap" && afterAttempt === 1 && attempt === 2));
  lane.cancel();
});

test("a stalled drain releases the track and saves unfinished speech", async (t) => {
  const { lane, track, first, provisional, diagnostics } = setup(t);
  first.result(["Yesterday I buy", false]);
  const finished = lane.stop("stop");
  t.mock.timers.tick(1300);
  t.mock.timers.tick(1800);
  await finished;
  assert.ok(diagnostics.some(({ type }) => type === "drain-timeout"));
  assert.equal(provisional[0].reason, "stop");
  assert.equal(track.readyState, "ended");
});
