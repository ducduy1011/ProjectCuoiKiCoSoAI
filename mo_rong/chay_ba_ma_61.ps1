# Current four-project extension: ONE 61x61 map and exactly THREE random ghosts.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$pythonCandidates = @(
    (Join-Path $env:TEMP 'cuoiki-ml-venv\Scripts\python.exe'),
    (Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe')
)
$selectedPython = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $selectedPython) {
    $installedPython = Get-Command python -ErrorAction SilentlyContinue
    if (-not $installedPython) { throw 'Python 3 is required.' }
    $selectedPython = $installedPython.Source
}
$mode = if ($args.Count) { $args[0] } else { 'demo' }
$scripts = Join-Path $PSScriptRoot 'ba_ma_61'
$folder = if ($args.Count -gt 1) { $args[1] } else {
    $savedRun = Get-Content -LiteralPath (Join-Path $scripts 'current_run.txt') -Encoding UTF8
    Join-Path (Split-Path $PSScriptRoot -Parent) $savedRun
}
switch ($mode) {
    'check' { & $selectedPython -B -u (Join-Path $scripts 'test_scenario.py') }
    'verify' { & $selectedPython -B -u (Join-Path $scripts 'verify.py') --folder $folder }
    'static' { & $selectedPython -B -u (Join-Path $scripts 'static_search.py') --folder $folder }
    { $_ -in 'demo','replay','astar','viewer','figures' } {
        & $selectedPython -B -u (Join-Path $scripts 'present.py') $mode --folder $folder
    }
    'all' {
        & $selectedPython -B -u (Join-Path $scripts 'experiment.py') all
    }
    default { throw 'Choose demo / replay / astar / viewer / figures / check / verify / static / all.' }
}
exit $LASTEXITCODE
