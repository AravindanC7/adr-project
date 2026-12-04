#!/usr/bin/env bash
# Live demo (mentor request 3, docs/demo.md): the respondent page plus the presenter panel.
#
#   scripts/run_demo.sh                 start the demo server on 127.0.0.1:8000
#   scripts/run_demo.sh --map FILE      the same with this map (an explicit map always wins and
#                                       must exist; a missing one stops the script)
#   scripts/run_demo.sh reset           clear every demo session (same as the panel's button)
#
# Map, when none is given (--map or ADR_MAP): results/failure_map/demo_frozen.json (the map refit
# on training data with the frozen procedure, scripts/make_demo_frozen_map.py) if it exists,
# otherwise the SYNTHETIC demo map results/failure_map/demo_synthetic.json, built if missing.
# Settings (environment): ADR_MAP (see above),
# ADR_ITEMS (default: the pilot bank server/pilot_items.json when present, else the stub bank), PORT (default 8000), ADR_DEMO_KEY (default: made up here
# and kept in demo_data/.presenter_key so "reset" can find it).
# Sessions go to demo_data/ only. Never run this next to the pilot.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
KEYFILE=demo_data/.presenter_key
mkdir -p demo_data

if [ "${1:-}" = "--map" ]; then
  [ -n "${2:-}" ] || { echo "--map needs a map file" >&2; exit 2; }
  ADR_MAP="$2"
  shift 2
fi

if [ "${1:-start}" = "reset" ]; then
  curl -fsS -X POST -H "X-Presenter-Key: $(cat "$KEYFILE")" "http://127.0.0.1:$PORT/presenter/api/reset"
  echo
  exit 0
fi

FROZEN_MAP=results/failure_map/demo_frozen.json
SYNTHETIC_MAP=results/failure_map/demo_synthetic.json
if [ -n "${ADR_MAP:-}" ]; then
  # A map given explicitly must exist: never build synthetic numbers under the name given.
  if [ ! -f "$ADR_MAP" ]; then
    echo "Map file not found: $ADR_MAP (given explicitly; not building a synthetic map in its place)" >&2
    exit 2
  fi
  MAP_CHOICE="given explicitly"
elif [ -f "$FROZEN_MAP" ]; then
  ADR_MAP="$FROZEN_MAP"
  MAP_CHOICE="frozen refit map (refit on training data, frozen procedure)"
else
  ADR_MAP="$SYNTHETIC_MAP"
  MAP_CHOICE="SYNTHETIC fallback, invented numbers ($FROZEN_MAP not found)"
  [ -f "$ADR_MAP" ] || python scripts/make_demo_map.py --output "$ADR_MAP"
fi
PILOT_BANK=server/pilot_items.json
if [ -n "${ADR_ITEMS:-}" ]; then
  BANK_CHOICE="given explicitly"
elif [ -f "$PILOT_BANK" ]; then
  ADR_ITEMS="$PILOT_BANK"
  BANK_CHOICE="pilot bank questions (no participant responses)"
else
  ADR_ITEMS=server/stub_items.json
  BANK_CHOICE="stub bank ($PILOT_BANK not found)"
fi
KEY="${ADR_DEMO_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(9))')}"
printf '%s' "$KEY" > "$KEYFILE"

unset ADR_PILOT ADR_DATA_DIR ADR_DEBUG_STATE ADR_STUB_MECHANISMS
export ADR_DEMO=1 ADR_DEMO_KEY="$KEY" ADR_DEMO_DATA_DIR=demo_data ADR_MAP ADR_ITEMS ADR_PICK=router ADR_DEMO_PORT="$PORT"
echo "Respondent page:  http://127.0.0.1:$PORT/"
echo "Presenter panel:  http://127.0.0.1:$PORT/presenter.html#key=$KEY"
echo "Map: $ADR_MAP ($MAP_CHOICE)"
echo "Questions: $ADR_ITEMS ($BANK_CHOICE)"
exec uvicorn server.app:app --host 127.0.0.1 --port "$PORT" --no-access-log
