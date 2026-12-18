$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'

$arms = @(
    @('global640', 'B0'),
    @('global640', 'P3'),
    @('global960', 'B0'),
    @('global960', 'P3'),
    @('multiscale', 'B0'),
    @('multiscale', 'P3')
)

foreach ($repeat in 1, 2, 3) {
    $ordered = if ($repeat -eq 2) { $arms[($arms.Length - 1)..0] } else { $arms }
    foreach ($arm in $ordered) {
        $mode = $arm[0]
        $method = $arm[1]
        & $python -u benchmark_tracking.py $method --mode $mode --repeat $repeat --out-dir results/detector_modes/performance
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $python summarize_detector_modes.py
exit $LASTEXITCODE
