$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'

foreach ($repeat in 1, 2, 3) {
    $methods = if ($repeat -eq 2) { @('P3', 'P2', 'P1', 'B1', 'B0') }
               else { @('B0', 'B1', 'P1', 'P2', 'P3') }
    foreach ($method in $methods) {
        & $python -u benchmark_tracking.py $method --repeat $repeat
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $python summarize_benchmark.py
exit $LASTEXITCODE
