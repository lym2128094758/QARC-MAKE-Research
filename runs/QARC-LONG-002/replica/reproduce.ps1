# Run from the independent research repository. Use a new, empty, local scratch location.
param([Parameter(Mandatory=$true)][string]$Scratch,[string]$Python="python")
$ErrorActionPreference = "Stop"
function Assert-ReplicaExit([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "Failure at $Step (exit $LASTEXITCODE)" }
}
$HomeReplica = $PSScriptRoot
$Target = [IO.Path]::GetFullPath($Scratch)
if (Test-Path -LiteralPath $Target) { throw "Use a fresh scratch directory." }
$Project = (& git rev-parse --show-toplevel)
Assert-ReplicaExit "git"
$Tree = Join-Path $Target "work"
$Cache = Join-Path $Target "wheels"
$Environment = Join-Path $Target "venv"
$Receipt = Join-Path $Target "receipt"
$Commit = 'fafbebd69e88e73e1c84b187c8e1f527c7c0f5b4'
$Lock = Join-Path $HomeReplica "requirements-win312.lock"
New-Item -ItemType Directory -Path $Target,$Cache | Out-Null
& git -C $Project worktree add --detach --no-checkout $Tree $Commit
Assert-ReplicaExit "worktree"
Get-Content -LiteralPath (Join-Path $HomeReplica "sparse.txt") | git -C $Tree sparse-checkout set --no-cone --stdin
Assert-ReplicaExit "sparse checkout"
& git -C $Tree checkout --detach $Commit
Assert-ReplicaExit "checkout"
& $Python -I -c "import platform;assert platform.python_version()=='3.12.14' and platform.system()=='Windows' and platform.machine()=='AMD64'"
Assert-ReplicaExit "Python version"
& $Python -I -m venv $Environment
Assert-ReplicaExit "venv"
$Interpreter = Join-Path $Environment "Scripts/python.exe"
& $Interpreter -I -m pip download --only-binary=:all: --no-deps --disable-pip-version-check --index-url https://pypi.org/simple -d $Cache --require-hashes -r $Lock
Assert-ReplicaExit "wheel retrieval"
& $Interpreter -I -m pip install --no-index --find-links $Cache --require-hashes --disable-pip-version-check -r $Lock
Assert-ReplicaExit "locked install"
& $Interpreter -I -m pip check
Assert-ReplicaExit "dependency health"
& $Interpreter -I -B -u (Join-Path $HomeReplica "replicate.py") $Tree $Receipt
Assert-ReplicaExit "reconstruction"
Write-Output "Receipt $Receipt"
