param([int]$Seconds = 120, [string]$Out = "memwatch.log")
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
  $c = Get-Counter '\Memory\Committed Bytes','\Memory\Available Bytes','\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
  $v = @{}
  foreach ($s in $c.CounterSamples) { $k = $s.Path.Split('\')[-1]; if ($s.Path -match 'gpu adapter') { $v[$k] = [math]::Max($v[$k], $s.CookedValue) } else { $v[$k] = $s.CookedValue } }
  $e = Get-Process engine -ErrorAction SilentlyContinue | Select-Object -First 1
  "{0:HH:mm:ss} commit {1,6:N2} avail {2,6:N2} vram {3,6:N2} shared {4,6:N2} engineWS {5,6:N2} enginePM {6,6:N2}" -f (Get-Date), ($v['committed bytes']/1GB), ($v['available bytes']/1GB), ($v['dedicated usage']/1GB), ($v['shared usage']/1GB), ($e.WS/1GB), ($e.PM/1GB) | Add-Content $Out
  Start-Sleep -Seconds 3
}
