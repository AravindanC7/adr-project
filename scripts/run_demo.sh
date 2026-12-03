#!/usr/bin/env bash
# Live demo (mentor request 3, docs/demo.md): the respondent page plus the presenter panel.
#
#   scripts/run_demo.sh                 start the demo server on 127.0.0.1:8000
#   scripts/run_demo.sh reset           clear every demo session (same as the panel's button)
#
# Settings (environment): ADR_MAP (default: the SYNTHETIC demo map, built if missing),
# ADR_ITEMS (default: the stub bank), PORT (default 8000), ADR_DEMO_KEY (default: made up here
# and kept in demo_data/.presenter_key so "reset" can find it).
# Sessions go to demo_data/ only. Never run this next to the pilot.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
KEYFILE=demo_data/.presenter_key
mkdir -p demo_data

if [ "${1:-start}" = "reset" ]; then
  curl -fsS -X POST -H "X-Presenter-Key: $(cat "$KEYFILE")" "http://127.0.0.1:$PORT/presenter/api/reset"
  echo
  exit 0
fi

if [ -z "${ADR_MAP:-}" ]; then
  ADR_MAP=results/failure_map/demo_synthetic.json
  [ -f "$ADR_MAP" ] || python scripts/make_demo_map.py --output "$ADR_MAP"
fi
KEY="${ADR_DEMO_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(9))')}"
printf '%s' "$KEY" > "$KEYFILE"

unset ADR_PILOT ADR_DATA_DIR ADR_DEBUG_STATE ADR_STUB_MECHANISMS
export ADR_DEMO=1 ADR_DEMO_KEY="$KEY" ADR_DEMO_DATA_DIR=demo_data ADR_MAP ADR_PICK=router ADR_DEMO_PORT="$PORT"
echo "Respondent page:  http://127.0.0.1:$PORT/"
echo "Presenter panel:  http://127.0.0.1:$PORT/presenter.html#key=$KEY"
echo "Map: $ADR_MAP"
exec uvicorn server.app:app --host 127.0.0.1 --port "$PORT" --no-access-log
