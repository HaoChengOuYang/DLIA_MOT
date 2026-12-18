$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'

$arms = @(
    @('global640', 'P3_fp16graph'),
    @('global640', 'P3_fastcond'),
    @('global960', 'P3_fp16graph'),
    @('global960', 'P3_fastcond'),
    @('multiscale', 'P3_fp16graph'),
    @('multiscale', 'P3_fastcond')
)

foreach ($repeat in 1, 2, 3) {
    $ordered = if ($repeat -eq 2) { $arms[($arms.Length - 1)..0] } else { $arms }
    foreach ($arm in $ordered) {
        $mode = $arm[0]
        $variant = $arm[1]
        & $python -u benchmark_fast_reid.py $variant --mode $mode --repeat $repeat --out-dir results/fast_reid/performance
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $python summarize_fast_reid.py
exit $LASTEXITCODE
