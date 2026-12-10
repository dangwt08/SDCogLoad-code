param(
  [Parameter(Mandatory=$true)][string]$Raw,
  [int]$Workers = 6,
  [int]$Limit = 0,
  [string]$Out = 'D:\1 DeepSeek Harness\rppg-hrv\sd_release\bvp'
)
$ErrorActionPreference = 'Continue'
$py      = 'D:\1 DeepSeek Harness\rppg-hrv\.venv\Scripts\python.exe'
$extract = 'D:\1 DeepSeek Harness\rppg-hrv\extract_rppg.py'
$proj    = 'D:\1 DeepSeek Harness\rppg-hrv'
$tmpRoot = Join-Path $Out '_tmp'
New-Item -ItemType Directory -Force -Path $Out, $tmpRoot | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLCONFIGDIR = Join-Path $proj '.mplconfig'
$jobs = @()
foreach ($subj in Get-ChildItem -Path $Raw -Directory | Sort-Object Name) {
  foreach ($f in Get-ChildItem -Path $subj.FullName -File -Filter '*_video.avi') {
    $seg = $f.BaseName -replace '_video$', ''
    if ($seg -notmatch '^\d+-\d+-\d+[TR]$') { continue }
    $dst = Join-Path (Join-Path $Out $subj.Name) ($seg + '_bvp.csv')
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -gt 200)) { continue }
    $jobs += [pscustomobject]@{ Subj = $subj.Name; Seg = $seg; Video = $f.FullName; Dst = $dst; Dir = (Split-Path $dst -Parent) }
  }
}
if ($Limit -gt 0) { $jobs = $jobs | Select-Object -First $Limit }
Write-Output ('[start] pending=' + $jobs.Count + ' workers=' + $Workers)
if ($jobs.Count -eq 0) { return }
$man = Join-Path $Out '_manifest_bvp.csv'
if (-not (Test-Path $man)) { 'subject,segment,rows,duration_s,status,elapsed_s' | Set-Content -Path $man -Encoding UTF8 }
$running = @(); $i = 0; $ok = 0; $fail = 0; $t0 = Get-Date
while ($i -lt $jobs.Count -or $running.Count -gt 0) {
  while ($running.Count -lt $Workers -and $i -lt $jobs.Count) {
    $j = $jobs[$i]
    New-Item -ItemType Directory -Force -Path $j.Dir | Out-Null
    $od = Join-Path $tmpRoot ($j.Subj + '_' + $j.Seg)
    New-Item -ItemType Directory -Force -Path $od | Out-Null
    $lo = Join-Path $od 'out.log'; $le = Join-Path $od 'err.log'
    $a2 = '-u "' + $extract + '" "' + $j.Video + '" --outdir "' + $od + '" --save-signal --no-plots'
    $p = Start-Process -FilePath $py -PassThru -NoNewWindow -RedirectStandardOutput $lo -RedirectStandardError $le -WorkingDirectory $proj -ArgumentList $a2
    $running += [pscustomobject]@{ P = $p; J = $j; Out = $od; T = (Get-Date) }
    $i++
  }
  Start-Sleep -Milliseconds 700
  $still = @()
  foreach ($r in $running) {
    if (-not $r.P.HasExited) { $still += $r; continue }
    try { $r.P.WaitForExit() } catch {}
    $el = [math]::Round(((Get-Date) - $r.T).TotalSeconds, 1)
    $src = Join-Path $r.Out 'bvp_signal.csv'
    if ((Test-Path $src) -and ((Get-Item $src).Length -gt 200)) {
      $rows = (Get-Content $src | Measure-Object -Line).Lines - 1
      $dur = 0.0
      try { $dur = [double](((Get-Content $src -Tail 1) -split ',')[0]) } catch {}
      Move-Item -Force $src $r.J.Dst
      ('{0},{1},{2},{3},ok,{4}' -f $r.J.Subj, $r.J.Seg, $rows, [math]::Round($dur,2), $el) | Add-Content -Path $man -Encoding UTF8
      $ok++
    } else {
      ('{0},{1},0,0.0,fail_rc{2},{3}' -f $r.J.Subj, $r.J.Seg, $r.P.ExitCode, $el) | Add-Content -Path $man -Encoding UTF8
      $fail++
    }
    Remove-Item -Recurse -Force $r.Out -ErrorAction SilentlyContinue
  }
  $running = $still
  $done = $ok + $fail
  if ($done -gt 0 -and ($done % 50) -eq 0 -and $running.Count -gt 0) {
    Write-Output ('[' + $done + '/' + $jobs.Count + '] ok=' + $ok + ' fail=' + $fail + ' elapsed=' + [math]::Round(((Get-Date)-$t0).TotalSeconds,0) + 's')
  }
}
Write-Output ('[done] ok=' + $ok + ' fail=' + $fail + ' elapsed=' + [math]::Round(((Get-Date)-$t0).TotalSeconds,0) + 's')
if ($fail -gt 0) { Write-Output '[warn] see manifest status column; rerun to retry failures' }