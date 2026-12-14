param([switch]$Preflight, [switch]$Report)
$ErrorActionPreference = "Stop"
$task = $PSScriptRoot
$env:TEMP = Join-Path $task "tmp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$env:PYTHONPYCACHEPREFIX = Join-Path $task "pycache"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TORCH_HOME = Join-Path $task "torch_cache"
$env:XDG_CACHE_HOME = Join-Path $task "cache"
$python = Join-Path (Split-Path $task -Parent) "TASK_007_CPU_CNN/.venv/Scripts/python.exe"
$source = Join-Path $task "stability.py"
$arguments = @()
if ($Preflight) { $arguments += "--preflight" }
if ($Report) { $source = Join-Path $task "summarize.py" }
$log = Join-Path $task ("console-" + (Get-Date -Format "yyyyMMdd-HHmmss-fff") + ".log")
& $python -B -X utf8 -u $source @arguments 2>&1 | Tee-Object -FilePath $log
exit $LASTEXITCODE
