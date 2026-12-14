# TASK-008 — reproduce the fixed protocol

From the project root, with the verified TASK-006 and TASK-007 files present, paste this in PowerShell. It uses only the existing PyTorch CPU environment. No install, internet or PowerShell policy changes are needed.

```powershell
$task = (Resolve-Path TASK_008_CNN_STABILITY).Path
$env:TEMP = Join-Path $task 'tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$env:PYTHONPYCACHEPREFIX = Join-Path $task 'pycache'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:TORCH_HOME = Join-Path $task 'torch_cache'
$env:XDG_CACHE_HOME = Join-Path $task 'cache'
$python = (Resolve-Path 'TASK_007_CPU_CNN/.venv/Scripts/python.exe').Path
$runlog = Join-Path $task ('console-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.log')
& $python -B -X utf8 -u (Join-Path $task 'stability.py') 2>&1 | Tee-Object -FilePath $runlog
if ($LASTEXITCODE -ne 0) { throw 'Training did not complete' }
& $python -B -X utf8 -u (Join-Path $task 'summarize.py')
```

Add `--preflight` after the stability.py argument to validate and freeze inputs without fitting. To resume, rerun the same training command: completed runs are verified against the frozen protocol and their own hashes; only unfinished runs restart. The selection table is immutable and must match after any resume. The report refuses to run without a verified completion marker. It does not execute a training step.

Reports include independent datasets, selection evidence, per-run weighted losses, fold and seed metrics, label and probability audits, and formulas. Weights stay local and are excluded from ZIPs. Each original source image is read only through the allowlisted manifests, and no dataset image is exported.
