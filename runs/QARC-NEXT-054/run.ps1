param([ValidateSet('Start','Status','Resume','Verify','Report','Stop')][string]$Mode='Status',[string]$Python='E:/QARC-Research-Assets/QARC-032-042/isolated/Scripts/python.exe',[string]$State='E:/QARC-Research-Assets/QARC-044-055/check',[switch]$Foreground)
$ErrorActionPreference='Stop'
$script=Join-Path $PSScriptRoot 'queue.py'
New-Item -ItemType Directory -Force $State|Out-Null
if(!$Foreground -and $Mode -in 'Start','Resume'){
 $tag=[DateTime]::UtcNow.Ticks
 $p=Start-Process -WindowStyle Hidden -FilePath $Python -ArgumentList @('-I','-B','-X','utf8',('"{0}"' -f $script),$Mode,('"{0}"' -f $State)) -RedirectStandardOutput "$State/$tag.log" -RedirectStandardError "$State/$tag.err" -PassThru
 $p.Id
}else{
 & $Python -I -B -X utf8 $script $Mode $State
 if($LASTEXITCODE){throw "Queue exit $LASTEXITCODE"}
}
