param([string]$Mode='Verify',[string]$Python='')
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 if(!$Python){
  if(!(Test-Path '.venv/Scripts/python.exe')){
   $base=$null
   if(Get-Command py.exe -ErrorAction SilentlyContinue){
    foreach($line in (py.exe -0p)){
     if($line -match '([A-Za-z]:.+python\.exe)\s*$'){
      $candidate=$Matches[1]
      if((Test-Path -LiteralPath $candidate) -and (& $candidate -I -c "import sys;print(sys.version_info[:2]==(3,12))") -eq 'True'){$base=$candidate;break}
     }
    }
   }
   if(!$base){
    $options=@(Get-ChildItem "$env:APPDATA/uv/python/cpython-3.12*/python.exe" -ErrorAction SilentlyContinue | ForEach-Object {$_.FullName})
    $options+='python.exe'
    foreach($opt in $options){
     if((& $opt -I -c "import sys;print(sys.version_info[:2]==(3,12))") -eq 'True'){$base=$opt;break}
    }
   }
   if(!$base){throw 'Requires Python 3.12. Supply -Python with prepared environment.'}
   & $base -I -m venv .venv
   if($LASTEXITCODE){throw 'Install Python 3.12 first'}
  }
  $Python='.venv/Scripts/python.exe'
  if(!(Test-Path '.venv/installed')){
   & $Python -I -m pip install --disable-pip-version-check -r runs/QARC-NEXT-062/requirements.txt
   if($LASTEXITCODE){throw 'pip'}
   New-Item -ItemType File '.venv/installed'|Out-Null
  }
 }
 & $Python -I -B -X utf8 runs/QARC-NEXT-062/replay.py $Mode
 if($LASTEXITCODE){throw 'replay failed, inspect receipts'}
} finally {Pop-Location}
