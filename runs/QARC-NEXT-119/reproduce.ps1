$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Resolve-Path "$PSScriptRoot/../..")
$env:PYTHONUTF8='1'
foreach($script in @('verify.py','smoke.py','analyze.py')){
 python -B "runs/QARC-NEXT-119/$script"
 if($LASTEXITCODE){throw $script}
}
python -B -m qarc_core.study confirm
if($LASTEXITCODE){throw 'confirmation'}
