import assert from "node:assert/strict";
import { test } from "node:test";

import { transcriptLines } from "./transcript.js";

test("model sentence breaks work with lowercase text and keep learner wording", () => {
  const raw = "can you help me I am agree with the answer";
  const marks = ["", "", "", "?", "", "", "", "", "", "."];
  assert.deepEqual(transcriptLines(raw, marks), ["can you help me?", "I am agree with the answer."]);
});

test("long unpunctuated results are split without loss or added punctuation", () => {
  const raw = Array.from({ length: 150 }, (_, index) => `word${index}`).join(" ");
  const lines = transcriptLines(raw);
  assert.ok(lines.every((line) => line.split(" ").length <= 24));
  assert.equal(lines.join(" "), raw);
});

test("supplied marks cannot replace words, split tokens, or overwrite a mark", () => {
  const raw = "Dr. smith paid $3.50 I don't mind";
  assert.deepEqual(transcriptLines(raw, ["?", "rewrite", "", ",", "", "", "."]),
    ["Dr. smith paid $3.50, I don't mind."]);
  assert.deepEqual(transcriptLines(raw, ["?"]), [raw]);
});
