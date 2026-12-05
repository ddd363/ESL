import base64
from copy import deepcopy
import re
import unittest

from live_workspace import render_live_transcript_html
from transcript_presentation import speaker_paragraphs


def turn(identifier, raw, *, source="student", start=0, shown=None, punctuation="raw"):
    return {
        "source": source, "segment_id": identifier, "raw_text": raw, "text": shown or raw,
        "start": start, "end": start + 3.25, "punctuation": punctuation,
        "display_lines": raw.split(), "timing": "capture_clock_at_result_observation",
    }


def paragraphs(*turns):
    return [" ".join(fragment.text for fragment in paragraph)
            for paragraph in speaker_paragraphs(enumerate(turns))]


class ChromeTranscriptPresentationTests(unittest.TestCase):
    def test_filters_model_artifacts_and_capitalizes_only_sentence_starts(self):
        raw = "where did mr wong put it I think he go home thank you"
        proposed = "where, did mr. wong put it? I, think he go home. thank you."
        original = turn("one", raw, shown=proposed, punctuation="local_restoration")
        self.assertEqual(paragraphs(original), ["Where did mr wong put it? I think he go home. Thank you."])
        self.assertEqual(original["raw_text"], raw)
        self.assertEqual(original["text"], proposed)

    def test_rejects_changed_model_words_and_keeps_native_marks(self):
        self.assertEqual(paragraphs(turn("one", "she go home", shown="she goes home.", punctuation="local_restoration")),
                         ["She go home"])
        native = turn("two", "mr. wong paid $3.50. she don't mind.", punctuation="chrome_native")
        self.assertEqual(paragraphs(native), ["Mr. wong paid $3.50. She don't mind."])

    def test_flows_across_results_and_keeps_each_canonical_anchor_and_copy(self):
        turns = [
            turn("s:1", "she go to"),
            turn("s:2", "the office. they wait.", start=19.25),
            turn("t:1", "what happened?", source="teacher", start=30),
            turn("s:3", "i am agree", start=53),
        ]
        before = deepcopy(turns)
        copy = "[00:00] Student: she go to\n[00:19] Student: the office. they wait."
        markup = render_live_transcript_html(turns, {"student": "and then", "teacher": "yes"}, "fixture", copy,
                                           local_transcript=True)
        self.assertEqual(turns, before)
        self.assertEqual(markup.count('class="local-speaker-run '), 3)
        self.assertEqual(markup.count(">Student:</span>"), 2)
        self.assertEqual(markup.count('<p class="local-paragraph">'), 5)
        self.assertNotIn("<br>", markup)
        self.assertIn(">She go to</span></span> <span", markup)
        self.assertIn(">the office. They wait.</span>", markup)
        self.assertIn('data-turn-id="s:2" data-turn-idx="1" title="Approximate result time ≈00:19"', markup)
        self.assertIn('data-turn-start="19.25" data-turn-end="22.50" data-turn-source="student"', markup)
        self.assertIn('data-turn-count="4"', markup)
        self.assertIn('aria-label="Student interim"', markup)
        payload = re.search(r'data-copy-b64="([^"]+)"', markup)[1]
        self.assertEqual(base64.b64decode(payload).decode(), copy)

    def test_long_unpunctuated_segment_keeps_words_and_distinct_continuation_anchors(self):
        words = [f"word{index}" for index in range(140)]
        original = turn("s:long", " ".join(words), start=8.25)
        laid_out = paragraphs(original)
        self.assertEqual([len(line.split()) for line in laid_out], [64, 64, 12])
        self.assertEqual(" ".join(laid_out).casefold().split(), words)
        markup = render_live_transcript_html([original], {}, "fixture", "", local_transcript=True)
        self.assertEqual(markup.count('data-turn-id="s:long"'), 1)
        for offset in (0, 64, 128):
            self.assertIn(f'data-reading-anchor="s:long@{offset}" data-turn-start="8.25"', markup)

    def test_long_paragraph_prefers_a_sentence_boundary(self):
        first = " ".join(f"first{index}" for index in range(38))
        rest = " ".join(f"next{index}" for index in range(33))
        laid_out = paragraphs(turn("s:long", f"{first}. {rest}"))
        self.assertEqual(laid_out, [first.capitalize() + ".", rest.capitalize()])
