"""Extract punctuation suggestions while preserving the recognizer's text."""

from pathlib import Path
from threading import Lock

MARKS = ".,?"
MODEL_NAME = "sherpa-onnx-online-punct-en-2024-08-06"


def added_marks(original, formatted):
    """Align the words, then keep only supported marks missing from the input."""
    words = original.split()
    proposed = formatted.split()
    if len(words) != len(proposed):
        return []

    marks = []
    for word, suggestion in zip(words, proposed):
        base = suggestion.rstrip(MARKS)
        if word.rstrip(MARKS).casefold() != base.casefold():
            return []
        suffix = suggestion[len(base):]
        marks.append(suffix if word[-1].isalnum() and suffix in {".", ",", "?"} else "")
    return marks


class PunctuationModel:
    def __init__(self, directory: Path):
        import sherpa_onnx

        model = sherpa_onnx.OnlinePunctuationModelConfig(
            cnn_bilstm=str(directory / "model.int8.onnx"),
            bpe_vocab=str(directory / "bpe.vocab"),
            num_threads=1,
            provider="cpu",
        )
        self._engine = sherpa_onnx.OnlinePunctuation(sherpa_onnx.OnlinePunctuationConfig(model))
        self._lock = Lock()

    def marks(self, text):
        with self._lock:
            formatted = self._engine.add_punctuation_with_case(text)
        return added_marks(text, formatted)


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(PunctuationModel(Path(sys.argv[1])).marks(sys.stdin.read())))
