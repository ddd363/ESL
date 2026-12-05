const sentenceSegmenter = new Intl.Segmenter("en-US", { granularity: "sentence" });
const WORDS_PER_LINE = 24;
const MARKS = new Set([".", ",", "?"]);

// The model supplies only marks indexed by word. All text comes from Chrome.
export function transcriptLines(text, marks = []) {
  const words = Array.from(text.matchAll(/\S+/gu));
  const modelAligned = marks.length === words.length;
  const sentenceEnds = new Set(
    Array.from(sentenceSegmenter.segment(text), ({ index, segment }) => index + segment.trimEnd().length),
  );
  const lines = [];
  let line = [];
  let clause = 0;
  for (const [index, match] of words.entries()) {
    const word = match[0];
    const suggestion = modelAligned ? marks[index] : "";
    const mark = MARKS.has(suggestion) && /[\p{L}\p{N}]$/u.test(word) ? suggestion : "";
    line.push(word + mark);
    if (mark === "." || mark === "?" || sentenceEnds.has(match.index + word.length)) {
      lines.push(line.join(" "));
      line = [];
      clause = 0;
    } else if (line.length >= WORDS_PER_LINE) {
      const split = clause >= WORDS_PER_LINE / 2 ? clause : line.length;
      lines.push(line.splice(0, split).join(" "));
      clause = 0;
    } else if (/[,;:]$/u.test(word + mark)) {
      clause = line.length;
    }
  }
  if (line.length) lines.push(line.join(" "));
  return lines;
}
