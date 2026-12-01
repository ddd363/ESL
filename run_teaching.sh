#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
umask 077

if [ -f .env.project1.local ]; then
    set -a
    # shellcheck disable=SC1091
    source .env.project1.local
    set +a
fi

: "${ESL_TEACHING_TEACHER_EMAIL:?Set ESL_TEACHING_TEACHER_EMAIL to your Open WebUI login email}"
deepseek_key=${DEEPSEEK_API_KEY:-${DEEPSEEK_API:-}}
if [ -z "$deepseek_key" ]; then
    printf '%s\n' 'Set DEEPSEEK_API_KEY before launching teaching mode.' >&2
    exit 1
fi

state_dir=${ESL_OPEN_WEBUI_DATA_DIR:-"$HOME/.local/share/esl-open-webui"}
webui_port=${ESL_OPEN_WEBUI_PORT:-8091}
recorder_port=${ESL_RECORDER_PORT:-8501}
webui_python=${ESL_OPEN_WEBUI_PYTHON:-"$HOME/open-webui-env/bin/python"}
if [ ! -x "$webui_python" ]; then
    printf 'Open WebUI Python is unavailable at %s. Set ESL_OPEN_WEBUI_PYTHON to an existing Open WebUI 0.13.5 interpreter.\n' "$webui_python" >&2
    exit 1
fi
mkdir -p "$state_dir"
if [ ! -s "$state_dir/local-secret" ]; then
    "$webui_python" -c 'import secrets; print(secrets.token_hex(32))' > "$state_dir/local-secret"
fi
secret=$(cat "$state_dir/local-secret")

"$webui_python" -c 'import socket, sys
ports = [int(value) for value in sys.argv[1:]]
if len(set(ports)) != len(ports):
    raise SystemExit("The recorder, ingestion server, and Open WebUI require distinct local ports.")
for port in ports:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"Local port {port} is already in use. Stop the existing service first.")
' "$webui_port" "${ESL_INGESTION_PORT:-8765}" "$recorder_port"

export ESL_TEACHING_TOKEN
ESL_TEACHING_TOKEN=$(printf '%s' "$secret" | "$webui_python" -c \
    'import hashlib, sys; print(hashlib.sha256(b"esl-recorder:" + sys.stdin.buffer.read()).hexdigest())')
export ESL_TEACHING_AUDIO_ROOT="$PWD/audio"
export ESL_INGESTION_HOST=127.0.0.1
vault_students=${ESL_TEACHING_VAULT_ROOT:-"$HOME/Documents/OBSIDIAN/VAULT/STUDENTS"}
export ESL_TEACHING_REFERENCE_DIR=${ESL_TEACHING_REFERENCE_DIR-"$(dirname "$vault_students")/NEW EXERCISE BANK"}
DATA_DIR="$state_dir/data" STATIC_DIR="$state_dir/static" FROM_INIT_PY=true \
WEBUI_SECRET_KEY="$secret" OPENAI_API_BASE_URLS="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}" \
OPENAI_API_KEYS="$deepseek_key" ENABLE_OLLAMA_API=false WEBUI_AUTH=true \
CORS_ALLOW_ORIGIN="http://127.0.0.1:$webui_port" ENABLE_TITLE_GENERATION=false \
ENABLE_TAGS_GENERATION=false ENABLE_FOLLOW_UP_GENERATION=false ENABLE_AUTOCOMPLETE_GENERATION=false \
ENABLE_RETRIEVAL_QUERY_GENERATION=false ENABLE_CONTEXT_COMPACTION=false ENABLE_MEMORIES=false \
ENABLE_AUTOMATIONS=false ENABLE_WEB_SEARCH=false ENABLE_PERSISTENT_CONFIG=false \
"$webui_python" -B -m uvicorn integrations.open_webui.bridge:app --host 127.0.0.1 --port "$webui_port" &
webui_pid=$!

(
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate project1
    exec python -B -m streamlit run app.py --server.headless=true --server.address=127.0.0.1 --server.port="$recorder_port"
) &
recorder_pid=$!

cleanup() {
    kill "$recorder_pid" "$webui_pid" 2>/dev/null || true
    wait "$recorder_pid" "$webui_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM

printf 'Recorder http://127.0.0.1:%s/\nTeaching chat http://127.0.0.1:%s/\n' "$recorder_port" "$webui_port"
while kill -0 "$recorder_pid" "$webui_pid" 2>/dev/null; do
    sleep 1
done
printf '%s\n' 'A teaching service stopped. See the startup output above.' >&2
exit 1
