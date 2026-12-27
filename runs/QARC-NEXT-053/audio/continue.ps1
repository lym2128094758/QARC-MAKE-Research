param(
 [string]$Python='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe',
 [string]$Assets='E:/QARC-Research-Assets/QARC-044-055/audio',
 [int]$WaitForPid=0,
 [ValidateSet('Run','Check','Status')][string]$Mode='Run'
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$h=$PSScriptRoot
if($Mode -eq 'Status'){
 Get-Content -LiteralPath (Join-Path $Assets 'pilot-status.txt') -ErrorAction SilentlyContinue
 & $Python -I -B -c "import os,pathlib,sys;print([(x.name,os.stat(x).st_size) for x in pathlib.Path(sys.argv[1]).glob('labelled.z*')])" $Assets
 return
}
if($Mode -eq 'Check'){
 & $Python -I -B (Join-Path $h 'singapore.py') --mode check
 if($LASTEXITCODE){throw 'pilot check failed'}
 return
}
New-Item -ItemType Directory -Path $Assets -Force|Out-Null
$lock=[IO.File]::Open((Join-Path $Assets 'singapore.lock'),'OpenOrCreate','ReadWrite','None')
$state=Join-Path $Assets 'pilot-status.txt'
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
function Set-PilotStatus([string]$Message) {
 [IO.File]::WriteAllText($state,((Get-Date -Format o)+' '+$PID+' '+$Message))
}
try {
 if($WaitForPid){
   $worker=Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue
   while($worker -and -not $worker.HasExited){
     Set-PilotStatus "waiting for transfer $WaitForPid"
     Start-Sleep -Seconds 45
   }
 }else{
   Set-PilotStatus 'fetch verified archives'
   & $Python -I -B (Join-Path $h 'fetch.py') $Assets *> (Join-Path $Assets "fetch-$stamp.log")
   if($LASTEXITCODE){throw 'fetch failed, do not score partial archives'}
 }
 Set-PilotStatus 'verify all parts, screen, fit and replay'
 & $Python -I -B (Join-Path $h 'singapore.py') --mode run --assets $Assets *> (Join-Path $Assets "fit-$stamp.log")
 if($LASTEXITCODE){throw 'admission or fit failed; inspect fit log'}
 Set-PilotStatus 'offline verification'
 & $Python -I -B (Join-Path $h 'singapore.py') --mode check *> (Join-Path $Assets "check-$stamp.log")
 if($LASTEXITCODE){throw 'verification failed'}
 Set-PilotStatus 'verified, ready for human review'
} catch {
 Set-PilotStatus ('blocked: '+$_.Exception.Message)
 throw
} finally {
 $lock.Dispose()
}
