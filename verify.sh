#!/usr/bin/env bash
# Org gate for this fork (overlay file; upstream runs `make test` against its own Postgres).
# The suite needs PostgreSQL with CREATE DATABASE + CREATE EXTENSION. tests/settings.py falls
# back to zeno's published port 5532, which nothing answers on the gate runner, so the gate
# points LOOKUP_TEST_DB_* at the runner's own test Postgres (127.0.0.1:5432, the throwaway
# test role the service repo's tests/postgres.sh uses). Every value can be overridden from the
# environment; DATABASE_URL, when set, still wins inside tests/settings.py.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
rc=0

export LOOKUP_TEST_DB_HOST="${LOOKUP_TEST_DB_HOST:-127.0.0.1}"
export LOOKUP_TEST_DB_PORT="${LOOKUP_TEST_DB_PORT:-5432}"
export LOOKUP_TEST_DB_USER="${LOOKUP_TEST_DB_USER:-volkanos_test}"
export LOOKUP_TEST_DB_PASSWORD="${LOOKUP_TEST_DB_PASSWORD:-volkanos_test}"
export LOOKUP_TEST_DB_NAME="${LOOKUP_TEST_DB_NAME:-lookup_gate}"

gate_verdict() {
  case "$1" in
    0) ;;
    3|86)
      echo "verify: the gate reached NO verdict (exit $1: ended, or rail lost and local run refused) - NOT a failing suite." >&2
      exit 125 ;;
    *) rc=1 ;;
  esac
}

# `env` carries the DB settings into the command itself, so they reach the suite whether or
# not the gate client forwards the caller's environment to the runner.
SUITE=(env
  "LOOKUP_TEST_DB_HOST=$LOOKUP_TEST_DB_HOST" "LOOKUP_TEST_DB_PORT=$LOOKUP_TEST_DB_PORT"
  "LOOKUP_TEST_DB_USER=$LOOKUP_TEST_DB_USER" "LOOKUP_TEST_DB_PASSWORD=$LOOKUP_TEST_DB_PASSWORD"
  "LOOKUP_TEST_DB_NAME=$LOOKUP_TEST_DB_NAME"
  uv run --python 3.12 --frozen --all-extras --all-groups pytest -q)

echo "== python tests (PostgreSQL at $LOOKUP_TEST_DB_HOST:$LOOKUP_TEST_DB_PORT) =="
if command -v claude-gate-run >/dev/null 2>&1; then
  claude-gate-run --two-rail -- "${SUITE[@]}"
  gate_verdict $?
elif ! command -v uv >/dev/null 2>&1; then
  echo "verify: uv is not installed — the gates could NOT run." >&2
  echo "  This is a GAP, not a pass: https://docs.astral.sh/uv/" >&2
  exit 2
else
  "${SUITE[@]}" || rc=1
fi

echo
if [ "$rc" -eq 0 ]; then
  echo "ALL GATES PASSED"
else
  echo "GATES FAILED — do not push"
fi
exit "$rc"
