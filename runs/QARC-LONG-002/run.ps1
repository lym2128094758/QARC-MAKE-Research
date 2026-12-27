param([ValidateSet('Start','Status','Resume','Verify','Report')][string]$Action='Status',
      [string]$Python='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
& $Python -B -u (Join-Path $PSScriptRoot 'queue_long.py') $Action
if($LASTEXITCODE -ne 0){throw "Evidence queue exited $LASTEXITCODE"}
