#!/usr/bin/env bash
# Stop the teacher server that teacher/start_server.sh started, including one that is still loading,
# then confirm that its GPU lock is gone. Only the PID recorded in server.pid is touched, and only when
# /health on the recorded port reports that same PID. The stop is graceful (POST /shutdown); nothing is
# killed. Exit 0 when the process has exited and its lock is gone, or when there is no state file.
set -u

PY=${D3_TEACHER_PY:-/o/drama3_train_data/envs/teacher/Scripts/python.exe}
STATE=${D3_TEACHER_STATE:-/o/drama3_train_data/ticket01/server}
PIDFILE="$STATE/server.pid"
WAIT_LIMIT=600

pid_alive() { tasklist //FI "PID eq $1" //FO CSV //NH 2>/dev/null | grep -q "\"$1\""; }
json_field() { printf '%s' "$1" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$2" 2>/dev/null; }

if [ ! -f "$PIDFILE" ]; then
  echo "no $PIDFILE: no teacher server is recorded here"
  exit 0
fi
server_pid=$(sed -n 's/^server_pid=//p' "$PIDFILE")
port=$(sed -n 's/^port=//p' "$PIDFILE")
lock=$(sed -n 's/^lock=//p' "$PIDFILE")
if [ -z "$server_pid" ] || [ -z "$port" ] || [ -z "$lock" ]; then
  echo "unreadable $PIDFILE; not touching anything"
  exit 1
fi

# /health answers 200 (ready) or 503 (loading, stopping); both carry the pid.
body=$(curl -s --noproxy '*' --max-time 5 "http://127.0.0.1:$port/health")
if [ -n "$body" ]; then
  answered=$(json_field "$body" pid)
  if [ "$answered" != "$server_pid" ]; then
    echo "refusing: port $port is answered by pid ${answered:-?}, not the recorded pid $server_pid"
    exit 1
  fi
elif pid_alive "$server_pid"; then
  echo "refusing: pid $server_pid is alive but nothing answers on port $port; not touching it"
  exit 1
else
  echo "pid $server_pid has already exited"
  if [ -e "$lock" ]; then
    echo "lock still present: $lock (not removed; check that it belongs to this server)"
    exit 1
  fi
  rm -f "$PIDFILE"
  echo "nothing running; lock already gone"
  exit 0
fi

echo "requesting graceful shutdown of pid $server_pid on port $port"
if ! curl -sf --noproxy '*' --max-time 10 -X POST -H "X-D3-Shutdown: 1" "http://127.0.0.1:$port/shutdown" >/dev/null; then
  echo "shutdown request failed; pid $server_pid left running"
  exit 1
fi

waited=0
while pid_alive "$server_pid"; do
  sleep 1
  waited=$((waited + 1))
  if [ "$waited" -ge "$WAIT_LIMIT" ]; then
    echo "pid $server_pid still running after ${WAIT_LIMIT}s; not killed"
    exit 1
  fi
  if [ $((waited % 15)) -eq 0 ]; then echo "waiting for pid $server_pid to exit (${waited}s)"; fi
done

if [ -e "$lock" ]; then
  echo "pid $server_pid exited but the lock is still present: $lock (not removed)"
  exit 1
fi
rm -f "$PIDFILE"
echo "stopped pid $server_pid; lock released: $lock"
