# Live demo (mentor request 3, docs/demo.md): the respondent page plus the presenter panel.
#
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\scripts\run_demo.ps1 [-Map results\failure_map\demo_synthetic.json] [-Items server\pilot_items.json]
#   .\scripts\run_demo.ps1 -Reset        clear every demo session (same as the panel's button)
#
# Map, when -Map is not given: results\failure_map\demo_frozen.json (the map refit on training
# data with the frozen procedure, scripts\make_demo_frozen_map.py) if it exists, otherwise the
# SYNTHETIC demo map results\failure_map\demo_synthetic.json, built if missing. -Map always wins
# and must exist: a missing -Map file stops the script.
#
# Questions, when -Items is not given: server\pilot_items.json (the pilot bank's questions, no
# participant responses) if it exists, otherwise the stub bank.
#
# Sessions go to demo_data\ only. Never run this next to the pilot.

param(
    [string]$Map = "",
    [string]$Items = "",
    [int]$Port = 8000,
    [switch]$Reset
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$keyFile = "demo_data\.presenter_key"
New-Item -ItemType Directory -Force demo_data | Out-Null

if ($Reset) {
    $key = Get-Content $keyFile -Raw
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/presenter/api/reset" -Headers @{ "X-Presenter-Key" = $key }
    return
}

$frozenMap = "results\failure_map\demo_frozen.json"
$syntheticMap = "results\failure_map\demo_synthetic.json"
if ($Map) {
    # A map given explicitly must exist: never build synthetic numbers under the name given.
    if (-not (Test-Path -LiteralPath $Map -PathType Leaf)) {
        [Console]::Error.WriteLine("Map file not found: $Map (given explicitly; not building a synthetic map in its place)")
        exit 2
    }
    $mapChoice = "given explicitly"
} elseif (Test-Path $frozenMap) {
    $Map = $frozenMap
    $mapChoice = "frozen refit map (refit on training data, frozen procedure)"
} else {
    $Map = $syntheticMap
    $mapChoice = "SYNTHETIC fallback, invented numbers ($frozenMap not found)"
    if (-not (Test-Path $Map)) { python scripts\make_demo_map.py --output $Map }
}
$pilotBank = "server\pilot_items.json"
if ($Items) {
    $bankChoice = "given explicitly"
} elseif (Test-Path $pilotBank) {
    $Items = $pilotBank
    $bankChoice = "pilot bank questions (no participant responses)"
} else {
    $Items = "server\stub_items.json"
    $bankChoice = "stub bank ($pilotBank not found)"
}
$key = python -c "import secrets; print(secrets.token_urlsafe(9))"
Set-Content -Path $keyFile -Value $key -NoNewline -Encoding ascii

Remove-Item Env:ADR_PILOT, Env:ADR_DATA_DIR, Env:ADR_DEBUG_STATE, Env:ADR_STUB_MECHANISMS -ErrorAction SilentlyContinue
$env:ADR_DEMO = "1"
$env:ADR_DEMO_KEY = $key
$env:ADR_DEMO_DATA_DIR = "demo_data"
$env:ADR_MAP = $Map
$env:ADR_PICK = "router"
$env:ADR_DEMO_PORT = "$Port"
$env:ADR_ITEMS = $Items
Write-Host "Respondent page:  http://127.0.0.1:$Port/"
Write-Host "Presenter panel:  http://127.0.0.1:$Port/presenter.html#key=$key"
Write-Host "Map: $Map ($mapChoice)"
Write-Host "Questions: $Items ($bankChoice)"
uvicorn server.app:app --host 127.0.0.1 --port $Port --no-access-log
