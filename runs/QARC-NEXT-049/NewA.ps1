param([ValidateSet('Verify','Annotate','Export')][string]$Mode='Verify')
$ErrorActionPreference='Stop'
$py=if($env:QARC_PYTHON){$env:QARC_PYTHON}else{'E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'}
& $py -I -X utf8 -B (Join-Path $PSScriptRoot 'newA.py') $Mode
if($LASTEXITCODE){throw "New cohort review failed ($LASTEXITCODE)"}
