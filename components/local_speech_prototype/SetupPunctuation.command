#!/bin/zsh
set -eu
cd -- "${0:A:h}"
ESL_PUNCT_STAGE=$(mktemp -d)
trap 'rm -rf -- "$ESL_PUNCT_STAGE"' EXIT
ESL_PUNCT_MODEL=sherpa-onnx-online-punct-en-2024-08-06
ESL_PUNCT_ARCHIVE="$ESL_PUNCT_STAGE/model.tar.bz2"

curl -fL --retry 2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/$ESL_PUNCT_MODEL.tar.bz2" -o "$ESL_PUNCT_ARCHIVE"
tar -xjf "$ESL_PUNCT_ARCHIVE" -C "$ESL_PUNCT_STAGE" "$ESL_PUNCT_MODEL/model.int8.onnx" "$ESL_PUNCT_MODEL/bpe.vocab"
(
  cd -- "$ESL_PUNCT_STAGE/$ESL_PUNCT_MODEL"
  shasum -a 256 -c <<'HASHES'
9d611f445fe4a46186080fe161be6059d87d72eb88d3a8cb00c1a06e83a6067e  model.int8.onnx
e118b7ad88c54db562517df49e1cffd4836d166c34fb190fd311d7f34eb238f5  bpe.vocab
HASHES
)
python3 -m venv .punctuation/venv
.punctuation/venv/bin/python -m pip --isolated --disable-pip-version-check --no-cache-dir install sherpa-onnx==2.0.3
mkdir -p ".punctuation/$ESL_PUNCT_MODEL"
cp "$ESL_PUNCT_STAGE/$ESL_PUNCT_MODEL/"{model.int8.onnx,bpe.vocab} ".punctuation/$ESL_PUNCT_MODEL/"
print "Local punctuation installed. Restart the prototype with Launch.command."
