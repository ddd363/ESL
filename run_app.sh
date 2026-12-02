#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Export local provider credentials for the app.
if [ -f .env.project1.local ]; then
  set -a
  # shellcheck disable=SC1091
  source .env.project1.local
  set +a
fi

for key in DEEPGRAM_API_KEY REPLICATE_API_TOKEN; do
  if [ -z "${!key:-}" ]; then
    echo "Warning: $key is not set — the app will start but that feature will not work." >&2
  fi
done
if [[ -z ${DEEPSEEK_API_KEY:-${DEEPSEEK_API:-}} ]]; then
  printf '%s\n' 'Warning: Set DEEPSEEK_API_KEY in .env.project1.local to use DeepSeek.' >&2
fi

port=${STREAMLIT_SERVER_PORT:-8510}
address=${STREAMLIT_SERVER_ADDRESS:-127.0.0.1}
base_path=${STREAMLIT_SERVER_BASE_URL_PATH:-}
streamlit=(conda run --no-capture-output -n project1 python -m streamlit run app.py --server.headless=true)

# Read the URL options while passing the original arguments to Streamlit.
pending=
cli_port=false
cli_address=false
for arg in "$@"; do
  if [[ -n $pending ]]; then
    arg="$pending=$arg"
    pending=
  fi
  case "$arg" in
    --) break ;;
    --help) exec "${streamlit[@]}" "$@" ;;
    --server.port|--server.address|--server.baseUrlPath) pending=$arg ;;
    --server.port=*) port=${arg#*=}; cli_port=true ;;
    --server.address=*) address=${arg#*=}; cli_address=true ;;
    --server.baseUrlPath=*) base_path=${arg#*=} ;;
  esac
done
if [[ -n $pending ]]; then
  printf '%s requires a value.\n' "$pending" >&2
  exit 1
fi
if [[ ! $port =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  printf 'Invalid ESL port %s. Use a TCP port from 1 to 65535.\n' "$port" >&2
  exit 1
fi
port=$((10#$port))
if [[ $cli_port == false ]]; then
  streamlit+=("--server.port=$port")
fi
if [[ $cli_address == false ]]; then
  streamlit+=("--server.address=$address")
fi

case "$address" in
  ""|0.0.0.0|::) address=localhost ;;
  *:*) address="[$address]" ;;
esac
base_path=${base_path#/}
base_path=${base_path%/}
url="http://$address:$port${base_path:+/$base_path}/"
app_dir=$(pwd -P)

listener_pids() {
  lsof -nP -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true
}

listeners_are_esl() {
  local pid process target cwd
  for pid in $1; do
    process=$(ps -ww -p "$pid" -o command= 2>/dev/null) || return 1
    case "$process" in
      *" -m streamlit run "*) target=${process#*" -m streamlit run "} ;;
      *"/streamlit run "*) target=${process#*"/streamlit run "} ;;
      "streamlit run "*) target=${process#"streamlit run "} ;;
      *) return 1 ;;
    esac
    case "$target " in
      "$app_dir/app.py "*) ;;
      "app.py "*|"./app.py "*)
        cwd=$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p') || return 1
        [[ $cwd == "$app_dir" ]] || return 1
        ;;
      *) return 1 ;;
    esac
  done
}

report_conflict() {
  printf 'ESL port conflict. TCP port %s is already in use. The listener could not be verified as this ESL app.\n' "$port" >&2
  lsof -nP -iTCP:"$port" -sTCP:LISTEN >&2 || true
  printf 'Choose another port with --server.port=PORT.\n' >&2
}

open_when_ready() {
  local launcher_pid=$1 deadline=$((SECONDS + 45)) state pids
  while (( SECONDS < deadline )); do
    # An exited launcher can still have a PID until its parent reaps it.
    state=$(ps -p "$launcher_pid" -o state= 2>/dev/null) || return 0
    [[ $state != *Z* ]] || return 0
    if curl --noproxy '*' -fsS --max-time 1 "${url}_stcore/health" >/dev/null 2>&1; then
      pids=$(listener_pids)
      if [[ -n $pids ]]; then
        if ! listeners_are_esl "$pids"; then
          report_conflict
          return 1
        fi
        open -a "Google Chrome" "$url"
        return
      fi
    fi
    sleep 0.25
  done
  printf 'ESL did not become ready at %s within 45 seconds. Check the Streamlit output.\n' "$url" >&2
  return 1
}

pids=$(listener_pids)
if [[ -n $pids ]]; then
  if ! listeners_are_esl "$pids"; then
    report_conflict
    exit 1
  fi
  printf 'ESL is already running on port %s.\n' "$port"
  open_when_ready "$$"
  exit
fi

open_when_ready "$$" &
exec "${streamlit[@]}" "$@"
