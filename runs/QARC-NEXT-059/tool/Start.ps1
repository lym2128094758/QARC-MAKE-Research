param([ValidateSet('Verify','Annotate','Export')][string]$Mode='Annotate')
$ErrorActionPreference='Stop'
$py=if($env:QARC_PYTHON){$env:QARC_PYTHON}else{'E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'}
& $py -I -B -X utf8 (Join-Path $PSScriptRoot 'launch.py') $Mode
if($LASTEXITCODE){throw "Local review failed ($LASTEXITCODE)"}