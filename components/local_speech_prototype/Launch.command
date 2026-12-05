#!/bin/zsh
set -eu
cd -- "${0:A:h}"
if [[ -x .punctuation/venv/bin/python ]]; then
    exec .punctuation/venv/bin/python serve.py "$@"
fi
exec python3 serve.py "$@"
