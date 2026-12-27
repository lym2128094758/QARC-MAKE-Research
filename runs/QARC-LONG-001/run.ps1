param(
  [ValidateSet('Start','Resume','Status','Smoke','Prepare','Verify','Aggregate')]
  [string]$Action = 'Status',
  [string]$Assets = 'E:/QARC-Research-Assets',
  [string]$Local = 'E:/QARC-Research-Assets/QARC-LONG-001/state',
  [string]$Python = 'E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe',
  [string]$Freeze,
  [string]$Task,
  [string]$ReuseFreeze
)
$ErrorActionPreference = 'Stop'
if ($Action -eq 'Status') {
    if (Test-Path -LiteralPath "$Local/STATUS.json") {
        $status = Get-Content -Raw -Encoding UTF8 -LiteralPath "$Local/STATUS.json" | ConvertFrom-Json
        $status | Select-Object pid,heartbeat_utc,elapsed_seconds,counts,active,pending,log | ConvertTo-Json -Depth 7
        if (Test-Path -LiteralPath "$Local/remote-receipt.json") {
            Get-Content -Raw -Encoding UTF8 -LiteralPath "$Local/remote-receipt.json"
        }
    } else { 'No queue heartbeat yet.' }
    exit 0
}
$script = Join-Path $PSScriptRoot 'queue_long.py'
if (-not (Test-Path -LiteralPath $Python)) { throw "Python 3.12 environment missing: $Python" }
if ($Action -in @('Start','Resume','Verify') -and -not $Freeze) {
    $Freeze = git -C $PSScriptRoot log -1 --format=%H -- PLAN.json
    if (-not $Freeze) { throw 'Supply the published frozen configuration commit via -Freeze.' }
}
$opts = @('-E','-s','-B','-X','utf8',$script,$Action.ToLowerInvariant(),'--assets',$Assets,'--local',$Local)
if ($Freeze) { $opts += @('--freeze',$Freeze) }
if ($Task) { $opts += @('--task',$Task) }
if ($ReuseFreeze) { $opts += @('--reuse-freeze',$ReuseFreeze) }
if ($Action -in @('Start','Resume')) {
    New-Item -ItemType Directory -Force -Path $Local | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $opts = $opts | ForEach-Object { '"' + $_ + '"' }
    $work = (Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
    $env:QARC_LONG_LOG = Join-Path $Local "queue-$stamp.log"
    $process = Start-Process -FilePath $Python -ArgumentList $opts -WorkingDirectory $work -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Local "queue-$stamp.log") -RedirectStandardError (Join-Path $Local "queue-$stamp.err")
    [pscustomobject]@{Pid=$process.Id; Stdout=(Join-Path $Local "queue-$stamp.log"); Stderr=(Join-Path $Local "queue-$stamp.err"); Status=(Join-Path $Local 'STATUS.json')}
    exit 0
}
& $Python @opts
exit $LASTEXITCODE
