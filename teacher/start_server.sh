#!/usr/bin/env bash
# Start the teacher HTTP server in the background (Git Bash), then wait until its /health answers
# from the process this script started. Every argument goes to `python -m teacher.server`, for example:
#   teacher/start_server.sh --checkpoint /o/drama3_train_data/models/drama-3-int4
# The server writes its own state file ($PIDFILE: server_pid, port, lock) as soon as its port is bound,
# before the engine loads, so teacher/stop_server.sh can stop it at any time. Killing this script does
# not stop the server. If the server is not ready within D3_START_TIMEOUT seconds (default 1800), this
# script stops it again and exits 1.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${D3_TEACHER_PY:-/o/drama3_train_data/envs/teacher/Scripts/python.exe}
STATE=${D3_TEACHER_STATE:-/o/drama3_train_data/ticket01/server}
LOG="$STATE/server.log"
PIDFILE="$STATE/server.pid"
START_LIMIT=${D3_START_TIMEOUT:-1800}

export TEMP=D:/drama3_data/cache TMP=D:/drama3_data/cache TMPDIR=/o/drama3_train_data/cache
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1

# venv python.exe is a launcher: the real server is its child, with a different PID.
pid_alive() { tasklist //FI "PID eq $1" //FO CSV //NH 2>/dev/null | grep -q "\"$1\""; }
json_field() { printf '%s' "$1" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$2" 2>/dev/null; }
read_state() {  # sets server_pid, port, lock from $PIDFILE
  server_pid=$(sed -n 's/^server_pid=//p' "$PIDFILE" 2>/dev/null)
  port=$(sed -n 's/^port=//p' "$PIDFILE" 2>/dev/null)
  lock=$(sed -n 's/^lock=//p' "$PIDFILE" 2>/dev/null)
}

mkdir -p "$STATE"
if [ -f "$PIDFILE" ]; then
  read_state
  if [ -n "$server_pid" ] && pid_alive "$server_pid"; then
    echo "already running: server_pid=$server_pid (see $PIDFILE). Stop it with teacher/stop_server.sh first."
    exit 1
  fi
  echo "removing stale $PIDFILE (pid ${server_pid:-?} is gone)"
  rm -f "$PIDFILE"
fi

cd "$ROOT" || exit 1
echo "=== $(date '+%Y-%m-%d %H:%M:%S') start: $* ===" >>"$LOG"
log_start=$(( $(wc -l <"$LOG") + 1 ))
state_arg=$(cygpath -m "$PIDFILE")  # the Windows python needs a Windows path
set -m  # own process group: killing this script (and its group) leaves the server to stop_server.sh
"$PY" -u -m teacher.server "$@" --state-file "$state_arg" </dev/null >>"$LOG" 2>&1 &
launcher=$!
set +m
echo "starting teacher server, log: $LOG"

started=$(date +%s)
while :; do
  if ! kill -0 "$launcher" 2>/dev/null; then
    echo "teacher server exited before it was ready. Log from this start:"
    tail -n +"$log_start" "$LOG" | tail -n 40
    exit 1
  fi
  if [ -f "$PIDFILE" ]; then
    read_state
    if [ -n "$port" ] && body=$(curl -sf --noproxy '*' --max-time 3 "http://127.0.0.1:$port/health") \
       && [ "$(json_field "$body" pid)" = "$server_pid" ]; then
      break
    fi
  fi
  if [ $(( $(date +%s) - started )) -ge "$START_LIMIT" ]; then
    echo "teacher server not ready after ${START_LIMIT}s; stopping it"
    bash "$ROOT/teacher/stop_server.sh"
    exit 1
  fi
  sleep 1
done

echo "teacher server up: pid=$server_pid port=$port lock=$lock"
echo "stop it with: teacher/stop_server.sh"
