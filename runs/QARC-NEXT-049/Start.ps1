param([ValidateSet('Annotate','Export','Verify')][string]$Mode='Annotate')
$ErrorActionPreference='Stop'
if (-not $env:QARC_ASSETS) { $env:QARC_ASSETS='E:/QARC-Research-Assets' }
if (-not $env:QARC_REPO) { $env:QARC_REPO='E:/QARC-MAKE-Research' }
$python=Join-Path $env:QARC_ASSETS 'QARC-NEXT-011/venv/Scripts/python.exe'
if ($env:QARC_PYTHON) { $python=$env:QARC_PYTHON }
$env:PYTHONUTF8='1'
& $python -I -B (Join-Path $PSScriptRoot 'review49.py') $Mode
if ($LASTEXITCODE) {throw "Review failed ($LASTEXITCODE)"}
