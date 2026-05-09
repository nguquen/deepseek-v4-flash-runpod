#!/usr/bin/env bash
# Supervisor for the RunPod container: launches Caddy (readiness shim +
# reverse proxy on PUBLIC_PORT) alongside the real SGLang server started
# by docker-entrypoint.sh, and exits as soon as either child dies so
# RunPod restarts the worker cleanly.

set -euo pipefail

LOG_DIR="${LOG_DIR:-/data/logs}"
mkdir -p "$LOG_DIR"

CADDYFILE="${CADDYFILE:-/etc/caddy/Caddyfile}"

echo "[runpod-entrypoint] starting caddy on :${PUBLIC_PORT:-8000} -> sglang :${PORT:-30000}"
caddy run --config "$CADDYFILE" --adapter caddyfile 2>&1 | tee -a "$LOG_DIR/caddy.log" &
CADDY_PID=$!

echo "[runpod-entrypoint] starting sglang via docker-entrypoint.sh $*"
/usr/local/bin/docker-entrypoint.sh "$@" &
APP_PID=$!

term() {
	echo "[runpod-entrypoint] received signal, forwarding to children"
	kill -TERM "$CADDY_PID" "$APP_PID" 2>/dev/null || true
}
trap term TERM INT

# Exit on first child death; propagate its exit code so RunPod sees a real failure.
set +e
wait -n "$CADDY_PID" "$APP_PID"
EXIT_CODE=$?
echo "[runpod-entrypoint] one of the children exited (code=$EXIT_CODE), tearing down"
kill -TERM "$CADDY_PID" "$APP_PID" 2>/dev/null || true
wait || true
exit "$EXIT_CODE"
