$ErrorActionPreference = 'Stop'
$runDir = 'D:\P2_0927_01\outputs\tft_formal_gpu\20261004_200259_ET'
if (Test-Path -LiteralPath (Join-Path $runDir 'queue_state.json')) { throw 'Existing queue: inspect state; use documented explicit resume instead.' }
$runProcess = Start-Process -FilePath 'C:\Python314\python.exe' -ArgumentList @('-B', (Join-Path $runDir 'train_queue.py')) -WorkingDirectory $runDir -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runDir 'stdout.log') -RedirectStandardError (Join-Path $runDir 'stderr.log') -PassThru
@{pid=$runProcess.Id; launched_at=(Get-Date -Format o); command='C:\Python314\python.exe -B train_queue.py'; working_directory=$runDir; window_style='Hidden'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runDir 'launch_record.json') -Encoding UTF8
$runProcess | Select-Object Id,ProcessName,StartTime
