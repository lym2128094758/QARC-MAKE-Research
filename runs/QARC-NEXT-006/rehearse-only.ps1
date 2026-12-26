param(
    [string] $Assets = 'E:/QARC-Research-Assets',
    [string] $Fit = (Join-Path $Assets 'QARC-NEXT-006'),
    [string] $Out = (Join-Path $Assets ('QARC-NEXT-006-replay-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')))
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$py = Join-Path $Assets 'public-rebuild-v1/.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $Out) { throw 'Use a new rehearsal output directory.' }
New-Item -ItemType Directory -Path $Out | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'protocol.json') -Destination $Out
& $py -B -X utf8 (Join-Path $PSScriptRoot 'test_next006.py') -v
foreach ($model in 'vit', 'rn50', 'siglip') {
    Copy-Item -LiteralPath (Join-Path $Fit "$model-parameters.json") -Destination $Out
    $modelOut = Join-Path $Out "$model-full"
    New-Item -ItemType Directory -Path $modelOut | Out-Null
    Copy-Item -LiteralPath (Join-Path $Fit "$model-full/summary.json") -Destination $modelOut
    & $py -B -X utf8 (Join-Path $PSScriptRoot 'rehearse.py') --assets $Assets --out $Out --model $model
}
& $py -B -X utf8 (Join-Path $PSScriptRoot 'audit_intervals.py') --assets $Assets --out $Out
Write-Output "Completed old-score rehearsal: $Out"
