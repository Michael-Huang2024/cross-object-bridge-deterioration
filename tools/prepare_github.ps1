# prepare_github.ps1
# Turns D:\P2_0927_1113 into a GitHub-ready repository WITHOUT deleting anything.
# Everything that should not go to GitHub is MOVED into  _not_for_github\  (same relative path),
# and that folder is excluded by .gitignore.  Undo = move the items back.
#
# Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File D:\P2_0927_1113\tools\prepare_github.ps1           # dry run: writes the plan only
#   powershell -ExecutionPolicy Bypass -File D:\P2_0927_1113\tools\prepare_github.ps1 -Apply    # performs the moves

param([switch]$Apply, [long]$MaxFileMB = 50)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$HoldName = '_not_for_github'
$Hold = Join-Path $Root $HoldName
$MaxBytes = $MaxFileMB * 1MB
$Tools = Join-Path $Root 'tools'

# ---------------------------------------------------------------- what stays (relative to repo root)
$Keep = @(
  'README.md', '.gitignore', '.gitattributes', 'tools', 'requirements.txt',
  'src', 'data', 'supplementary_archive',
  'outputs\extended_monthly_source',
  'outputs\incomplete_experiment_design',
  'outputs\incomplete_dataset_build',
  'outputs\tft_formal_gpu',
  'outputs\stage6_d00_results',
  'outputs\stage7_basket_evidence',
  'outputs\tft',
  'outputs\mc_dropout_forward',
  'outputs\configuration_confirmation',
  'outputs\formal_matrix_20261014_0813',
  'outputs\quick_new_direction\20261008_144752_ET',
  'paper2_independent_evaluation_20261015_2335',
  'audit\P2_advisor_aligned_five_case_analysis',
  'audit\P2_advisor_final_evidence_verification',
  'audit\P2_damage_frozen_counterfactual',
  'audit\P2_Q4_final_relevance_verification'
)

# directory names removed anywhere inside kept trees
$ExcludeDirNames = @('cache', '__pycache__', '.ipynb_checkpoints', 'startup_attempt1')
# explicit sub-paths removed inside kept trees (large raw arrays that can be regenerated / shared on request)
$ExcludeRel = @(
  'paper2_independent_evaluation_20261015_2335\predictions',
  'paper2_independent_evaluation_20261015_2335\source',
  'paper2_independent_evaluation_20261015_2335\provenance',
  'paper2_independent_evaluation_20261015_2335\qa_synthetic'
)
# file patterns removed anywhere inside kept trees
$ExcludeFilePatterns = @('*.docx', '*.doc', '*.zip', '*.pyc', '*.lock', 'last.pt', '*.zip.sha256', '*verification.json')

function Get-Rel([string]$full) { return $full.Substring($Root.Length).TrimStart('\') }
function Test-NonAscii([string]$s) { return ($s -match '[^\x00-\x7F]') }

$plan = New-Object System.Collections.Generic.List[object]
function Add-Plan($rel, $action, $reason, $bytes) {
  $plan.Add([pscustomobject]@{ Path = $rel; Action = $action; Reason = $reason; MB = [math]::Round($bytes / 1MB, 2) })
}
function Get-Bytes([string]$full) {
  if (Test-Path -LiteralPath $full -PathType Leaf) { return (Get-Item -LiteralPath $full -Force).Length }
  $s = (Get-ChildItem -LiteralPath $full -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
  if ($null -eq $s) { return 0 } else { return [long]$s }
}

# ---------------------------------------------------------------- pass 1: whitelist by path
function Walk([string]$rel) {
  $dir = if ($rel) { Join-Path $Root $rel } else { $Root }
  foreach ($c in Get-ChildItem -LiteralPath $dir -Force) {
    $cr = if ($rel) { "$rel\$($c.Name)" } else { $c.Name }
    if ($cr -eq $HoldName) { continue }
    if ($Keep -contains $cr) { continue }
    $isParent = $false
    foreach ($k in $Keep) { if ($k.StartsWith("$cr\")) { $isParent = $true; break } }
    if ($isParent -and $c.PSIsContainer) { Walk $cr }
    else { Add-Plan $cr 'move' 'not used by the paper / working material' (Get-Bytes $c.FullName) }
  }
}
Walk ''

# ---------------------------------------------------------------- pass 2: clean inside kept trees
$planned = @{}; foreach ($p in $plan) { $planned[$p.Path] = $true }
function Is-Covered([string]$rel) {
  foreach ($k in $planned.Keys) { if ($rel -eq $k -or $rel.StartsWith("$k\")) { return $true } }
  return $false
}
foreach ($k in $Keep) {
  $full = Join-Path $Root $k
  if (-not (Test-Path -LiteralPath $full)) { continue }
  if (-not (Test-Path -LiteralPath $full -PathType Container)) { continue }
  if ($k -eq 'tools') { continue }
  # directories
  foreach ($d in Get-ChildItem -LiteralPath $full -Recurse -Directory -Force) {
    $r = Get-Rel $d.FullName
    if (Is-Covered $r) { continue }
    if (($ExcludeDirNames -contains $d.Name) -or ($ExcludeRel -contains $r)) {
      Add-Plan $r 'move' 'cache / raw array folder (too large for GitHub)' (Get-Bytes $d.FullName); $planned[$r] = $true
    }
  }
  # files
  foreach ($f in Get-ChildItem -LiteralPath $full -Recurse -File -Force) {
    $r = Get-Rel $f.FullName
    if (Is-Covered $r) { continue }
    $hit = $false
    foreach ($pat in $ExcludeFilePatterns) { if ($f.Name -like $pat) { $hit = $true; break } }
    if ($hit) { Add-Plan $r 'move' 'document / archive / duplicate checkpoint' $f.Length; continue }
    if (($f.Extension -eq '.md') -and ((Test-NonAscii $f.Name) -or ($f.Name -match '_(ZH|CN)\.md$'))) {
      Add-Plan $r 'move' 'internal Chinese working note' $f.Length; continue
    }
    if (Test-NonAscii $r) { Add-Plan $r 'move' 'non-ASCII file name' $f.Length; continue }
    if ($f.Length -gt $MaxBytes) {
      if ($f.Extension -eq '.csv') { Add-Plan $r 'gzip' "csv larger than $MaxFileMB MB -> .csv.gz" $f.Length }
      else { Add-Plan $r 'move' "file larger than $MaxFileMB MB" $f.Length }
    }
  }
}

# ---------------------------------------------------------------- report
$moveMB = ($plan | Where-Object Action -eq 'move' | Measure-Object MB -Sum).Sum
$gzMB = ($plan | Where-Object Action -eq 'gzip' | Measure-Object MB -Sum).Sum
$totalMB = [math]::Round((Get-Bytes $Root) / 1MB, 1)
$holdMB = if (Test-Path $Hold) { [math]::Round((Get-Bytes $Hold) / 1MB, 1) } else { 0 }
$repoMB = [math]::Round($totalMB - $holdMB - $moveMB, 1)

$planCsv = Join-Path $Tools 'github_prep_plan.csv'
$plan | Sort-Object Path | Export-Csv -LiteralPath $planCsv -NoTypeInformation -Encoding UTF8

# secrets scan on text files that stay
$secretHits = New-Object System.Collections.Generic.List[string]
$textExt = @('.py', '.js', '.json', '.md', '.txt', '.yaml', '.yml', '.ps1', '.cfg', '.ini', '.toml')
foreach ($k in $Keep) {
  $full = Join-Path $Root $k
  if (-not (Test-Path -LiteralPath $full)) { continue }
  foreach ($f in Get-ChildItem -LiteralPath $full -Recurse -File -Force -ErrorAction SilentlyContinue) {
    $r = Get-Rel $f.FullName
    if (Is-Covered $r) { continue }
    if (($textExt -contains $f.Extension) -and $f.Length -lt 5MB) {
      $m = Select-String -LiteralPath $f.FullName -Pattern '(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*[:=]|ghp_[A-Za-z0-9]{20,}|password\s*[:=])' -ErrorAction SilentlyContinue | Select-Object -First 1
      if ($m) { $secretHits.Add("$r : line $($m.LineNumber)") }
    }
  }
}

$summary = @(
  "Repository root : $Root",
  "Mode            : $(if ($Apply) {'APPLY'} else {'DRY RUN (nothing changed)'})",
  "Folder size now : $totalMB MB (already in $HoldName : $holdMB MB)",
  "Items to move   : $(@($plan | Where-Object Action -eq 'move').Count)  ($([math]::Round($moveMB,1)) MB)",
  "CSV to gzip     : $(@($plan | Where-Object Action -eq 'gzip').Count)  ($([math]::Round($gzMB,1)) MB before compression)",
  "Estimated repo  : about $repoMB MB before gzip savings",
  "Possible secrets: $($secretHits.Count)"
) + ($secretHits | ForEach-Object { "   $_" })
$summaryTxt = Join-Path $Tools 'github_prep_summary.txt'
$summary | Set-Content -LiteralPath $summaryTxt -Encoding UTF8
$summary | ForEach-Object { Write-Host $_ }
if (-not $Apply) { Write-Host "Plan written to $planCsv"; return }

# ---------------------------------------------------------------- apply
$log = New-Object System.Collections.Generic.List[object]
foreach ($p in ($plan | Sort-Object { $_.Path.Length } -Descending)) {
  $src = Join-Path $Root $p.Path
  $dst = Join-Path $Hold $p.Path
  try {
    if (-not (Test-Path -LiteralPath $src)) { continue }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    if ($p.Action -eq 'gzip') {
      $gzPath = "$src.gz"
      $in = [IO.File]::OpenRead($src); $out = [IO.File]::Create($gzPath)
      $gz = New-Object IO.Compression.GZipStream($out, [IO.Compression.CompressionMode]::Compress)
      $in.CopyTo($gz); $gz.Dispose(); $out.Dispose(); $in.Dispose()
      Move-Item -LiteralPath $src -Destination $dst
      $gzMBnow = [math]::Round((Get-Item -LiteralPath $gzPath).Length / 1MB, 2)
      if ((Get-Item -LiteralPath $gzPath).Length -gt $MaxBytes) {
        Move-Item -LiteralPath $gzPath -Destination "$dst.gz"; $status = "gzip still > $MaxFileMB MB, moved"
      } else { $status = "gzipped ($gzMBnow MB)" }
    } else {
      Move-Item -LiteralPath $src -Destination $dst; $status = 'moved'
    }
  } catch { $status = "FAILED: $($_.Exception.Message)" }
  $log.Add([pscustomobject]@{ Path = $p.Path; Action = $p.Action; MB = $p.MB; Status = $status })
}
$log | Export-Csv -LiteralPath (Join-Path $Hold 'MOVED_LOG.csv') -NoTypeInformation -Encoding UTF8

# remove folders left empty in the repo (they contain nothing, so nothing is lost)
Get-ChildItem -LiteralPath $Root -Recurse -Directory -Force | Where-Object { $_.FullName -notlike "$Hold*" } |
  Sort-Object { $_.FullName.Length } -Descending |
  ForEach-Object { if (-not (Get-ChildItem -LiteralPath $_.FullName -Force)) { Remove-Item -LiteralPath $_.FullName -Force } }

# file manifest of everything that stays
$rows = foreach ($f in Get-ChildItem -LiteralPath $Root -Recurse -File -Force | Where-Object { $_.FullName -notlike "$Hold*" }) {
  [pscustomobject]@{ path = (Get-Rel $f.FullName).Replace('\', '/'); bytes = $f.Length; sha256 = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLower() }
}
$rows | Sort-Object path | Export-Csv -LiteralPath (Join-Path $Root 'FILE_MANIFEST.csv') -NoTypeInformation -Encoding UTF8
$final = [math]::Round((($rows | Measure-Object bytes -Sum).Sum) / 1MB, 1)
$big = @($rows | Where-Object { $_.bytes -gt $MaxBytes }).Count
$fail = @($log | Where-Object { $_.Status -like 'FAILED*' }).Count
$done = @("Done. Repository content: $($rows.Count) files, $final MB. Files over $MaxFileMB MB left: $big. Failed moves: $fail.")
$done | Add-Content -LiteralPath $summaryTxt -Encoding UTF8
Write-Host $done
