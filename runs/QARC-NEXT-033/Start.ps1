param([ValidateSet("Annotate","Export","Verify","Recover","Audit","Expand")][string]$Mode="Annotate")
$ErrorActionPreference='Stop'
if (-not $env:QARC_ASSETS) { $env:QARC_ASSETS='E:/QARC-Research-Assets' }
if (-not $env:QARC_REPO) { $env:QARC_REPO='E:/QARC-MAKE-Research' }
$python=Join-Path $env:QARC_ASSETS 'QARC-NEXT-011/venv/Scripts/python.exe'
if ($env:QARC_PYTHON) { $python=$env:QARC_PYTHON }
$env:PYTHONUTF8='1'
function Invoke-ReviewProgram([string]$Name,[string[]]$Flags=@()) {
    & $python -I -B (Join-Path $PSScriptRoot $Name) @Flags
    if ($LASTEXITCODE -ne 0) { throw "$Name failed ($LASTEXITCODE)" }
}
switch($Mode){
    'Annotate' { Invoke-ReviewProgram 'blind.py' }
    'Export' { Invoke-ReviewProgram 'recompute.py' }
    'Verify' { Invoke-ReviewProgram 'test_review.py' }
    'Audit' { Invoke-ReviewProgram 'recompute.py' @('--official') }
    'Expand' { Invoke-ReviewProgram 'expand.py' }
    'Recover' {
        $private=Join-Path $env:QARC_ASSETS 'QARC-032-042/private'
        New-Item -ItemType Directory -Path $private -Force | Out-Null
        if (-not (Test-Path (Join-Path $private 'dep/ijson'))) {
            & $python -m pip install --target (Join-Path $private 'dep') 'ijson==3.4.0.post0'
            if ($LASTEXITCODE -ne 0) { throw 'ijson unavailable' }
        }
        $dump="import sys,subprocess,pathlib; d=pathlib.Path(sys.argv[1]); b=subprocess.check_output([sys.executable,'-I',sys.argv[2],str(d.parent/'baseline.csv'),'--blind']); (d/'blind.csv').write_bytes(b)"
        & $python -I -B -c $dump $private (Join-Path $env:QARC_REPO 'runs/QARC-NEXT-031/check.py')
        if ($LASTEXITCODE -ne 0) { throw 'Queue rebuild failed' }
        Invoke-ReviewProgram 'sources.py'
        Invoke-ReviewProgram 'recover.py'
    }
}
