# TASK-007 reproducibility

Commands from the project root in PowerShell, with the TASK-006 directory in place:

```powershell
$task = (Resolve-Path TASK_007_CPU_CNN).Path
$runtime = 'C:/Users/Mohammad/AppData/Local/Programs/GapGPT/resources/gap-runtime/python/python.exe'
$env:TEMP = Join-Path $task 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PIP_CONFIG_FILE = 'NUL'
& $runtime -B -m venv --system-site-packages (Join-Path $task '.venv')
$python = Join-Path $task '.venv/Scripts/python.exe'
& $python -B -m pip --disable-pip-version-check --no-cache-dir --log (Join-Path $task 'install.log') install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
& $python -B -X utf8 (Join-Path $task 'preflight.py')
& $python -B -X utf8 -u (Join-Path $task 'train.py') 2>&1 | Tee-Object -FilePath (Join-Path $task 'training.log')
& $python -B -X utf8 (Join-Path $task 'report.py')
```

Python 3.12.13 reuses installed NumPy 2.5.1 and Pillow 12.3.0; the new environment contains PyTorch 2.11.0+cpu. The CPU experiment uses eight intra-op threads, one inter-op thread, and no DataLoader subprocesses, augmentation, CUDA, or pretrained weights. `preflight.json` preserves hashes and fold counts. `config.json` binds the protocol, source table hashes, software versions and training implementation.

A completed fold includes hash-verified final weights, held-fold predictions and training losses. Rerunning `train.py` with unchanged config verifies and skips completed folds; an incomplete fold restarts from its original seed. If resuming, preserve the original run log and write the resumed invocation to a separate log. Weights and the environment remain local.
