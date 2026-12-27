param([ValidateSet('Start','Status','Resume','Verify','Report')][string]$Mode='Start',
      [string]$State=(Join-Path $env:LOCALAPPDATA 'QARC-041-Replay'),[string]$Python='',[string]$Baseline='',[switch]$Full)
$ErrorActionPreference='Stop'
$Root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
New-Item -ItemType Directory -Force $State|Out-Null
if(-not $Python){
 $Python=Join-Path $State 'env/Scripts/python.exe'
 if(-not (Test-Path $Python)){
  if(Get-Command py -ErrorAction SilentlyContinue){& py -3.12 -m venv (Join-Path $State 'env')}
  else {& python -m venv (Join-Path $State 'env')}
  if($LASTEXITCODE){throw 'venv creation failed'}
 }
 $marker=Join-Path $State 'installed.sha'
 $want=(Get-FileHash (Join-Path $PSScriptRoot 'requirements.txt')).Hash
 if(-not (Test-Path $marker) -or (Get-Content $marker -Raw).Trim() -ne $want){
  & $Python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
  if($LASTEXITCODE){throw 'dependency installation failed'}
  Set-Content $marker $want
 }
}
$flags=@('-I','-B',(Join-Path $PSScriptRoot 'queue.py'),$Mode,'--repo',$Root,'--state',$State)
if($Full){$flags+=@('--full','--pin',(Join-Path $PSScriptRoot 'full-sha.json'))}
if($Baseline){$flags+=@('--baseline',$Baseline)}
& $Python @flags
if($LASTEXITCODE){throw 'See queue state and local logs for failing stage'}
