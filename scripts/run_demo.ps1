# Live demo (mentor request 3, docs/demo.md): the respondent page plus the presenter panel.
#
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\scripts\run_demo.ps1 [-Map results\failure_map\demo_synthetic.json] [-Items server\stub_items.json]
#   .\scripts\run_demo.ps1 -Reset        clear every demo session (same as the panel's button)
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

if (-not $Map) {
    $Map = "results\failure_map\demo_synthetic.json"
    if (-not (Test-Path $Map)) { python scripts\make_demo_map.py --output $Map }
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
if ($Items) { $env:ADR_ITEMS = $Items }
Write-Host "Respondent page:  http://127.0.0.1:$Port/"
Write-Host "Presenter panel:  http://127.0.0.1:$Port/presenter.html#key=$key"
Write-Host "Map: $Map"
uvicorn server.app:app --host 127.0.0.1 --port $Port --no-access-log
