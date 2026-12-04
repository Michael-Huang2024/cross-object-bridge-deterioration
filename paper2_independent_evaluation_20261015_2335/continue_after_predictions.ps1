$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskDeadline = [DateTimeOffset]::Parse('2026-10-16T11:35:23Z')
while (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'predictions_frozen.json'))) {
    if (Test-Path -LiteralPath (Join-Path $taskRoot 'exception_inference.json')) { throw 'Inference exception; automatic scoring stopped.' }
    if ([DateTimeOffset]::UtcNow -ge $taskDeadline.AddMinutes(-3)) { throw 'Task wall-clock limit; automatic scoring stopped.' }
    Start-Sleep -Seconds 30
}
& 'C:\Python314\python.exe' -X utf8 -B (Join-Path $taskRoot 'analyze_independent.py') *> (Join-Path $taskRoot 'analysis_log.txt')
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed; inspect analysis_log.txt; no figures published.' }
& 'C:\Python314\python.exe' -X utf8 -B (Join-Path $taskRoot 'plot_and_report.py') *> (Join-Path $taskRoot 'report_log.txt')
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed; inspect report_log.txt.' }
Write-Output 'Statistics and draft report complete. Final independent QA and visual review remain.'
