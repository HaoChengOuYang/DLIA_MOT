$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'

$arms = @(
    @('global960', 'B0'),
    @('global960', 'P3_fastcond'),
    @('multiscale', 'B0'),
    @('multiscale', 'P3_fastcond')
)

foreach ($repeat in 1, 2, 3) {
    $ordered = if ($repeat -eq 2) { $arms[($arms.Length - 1)..0] } else { $arms }
    foreach ($arm in $ordered) {
        $mode = $arm[0]
        $variant = $arm[1]
        & $python -u benchmark_exp_b.py $variant --mode $mode --repeat $repeat --out-dir results/exp_b/performance
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $python summarize_exp_b.py
exit $LASTEXITCODE
