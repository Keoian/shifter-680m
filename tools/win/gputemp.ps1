# GPU temperature of the adapter named like -Name (default Radeon), in degrees C,
# from D3DKMT adapter performance data (no vendor tool needed).
#   gputemp.ps1                 print the temperature
#   gputemp.ps1 -WaitBelow 74   wait (up to -TimeoutSec) until it is at or below 74 C
param([string]$Name = "Radeon", [double]$WaitBelow = 0, [int]$TimeoutSec = 180)
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class GpuPerf {
  [StructLayout(LayoutKind.Sequential)] public struct LUID { public uint Low; public int High; }
  [StructLayout(LayoutKind.Sequential)] struct OPENLUID { public LUID luid; public uint hAdapter; }
  [StructLayout(LayoutKind.Sequential)] struct QUERY { public uint hAdapter; public int Type; public IntPtr Data; public uint Size; }
  [StructLayout(LayoutKind.Sequential)] struct CLOSE { public uint hAdapter; }
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)] struct ENUM2 { public uint Num; public IntPtr Adapters; }
  [DllImport("gdi32.dll")] static extern int D3DKMTOpenAdapterFromLuid(ref OPENLUID o);
  [DllImport("gdi32.dll")] static extern int D3DKMTQueryAdapterInfo(ref QUERY q);
  [DllImport("gdi32.dll")] static extern int D3DKMTCloseAdapter(ref CLOSE c);
  [DllImport("gdi32.dll")] static extern int D3DKMTEnumAdapters2(ref ENUM2 e);
  // Returns "name|tempC|powerPct" for every adapter.
  public static string[] Read() {
    var e = new ENUM2();
    D3DKMTEnumAdapters2(ref e);
    int sz = 20; // D3DKMT_ADAPTERINFO: hAdapter(4) LUID(8) NumSources(4) bPrecise(4)
    e.Adapters = Marshal.AllocHGlobal(sz * (int)Math.Max(e.Num, 16));
    if (e.Num == 0) e.Num = 16;
    var res = new System.Collections.Generic.List<string>();
    if (D3DKMTEnumAdapters2(ref e) != 0) return res.ToArray();
    for (int i = 0; i < e.Num; ++i) {
      uint h = (uint)Marshal.ReadInt32(e.Adapters, i * sz);
      string name = "";
      IntPtr nb = Marshal.AllocHGlobal(4096 + 8);
      for (int k = 0; k < 4104; k += 4) Marshal.WriteInt32(nb, k, 0);
      var qn = new QUERY { hAdapter = h, Type = 65, Data = nb, Size = 4096 }; // KMTQAITYPE_ADAPTERREGISTRYINFO
      if (D3DKMTQueryAdapterInfo(ref qn) == 0) name = Marshal.PtrToStringUni(nb);
      IntPtr pb = Marshal.AllocHGlobal(64);
      for (int k = 0; k < 64; k += 4) Marshal.WriteInt32(pb, k, 0);
      var qp = new QUERY { hAdapter = h, Type = 62, Data = pb, Size = 64 }; // KMTQAITYPE_ADAPTERPERFDATA
      if (D3DKMTQueryAdapterInfo(ref qp) == 0)
        res.Add(name + "|" + (Marshal.ReadInt32(pb, 56) / 10.0) + "|" + (Marshal.ReadInt32(pb, 52) / 10.0));
      Marshal.FreeHGlobal(pb); Marshal.FreeHGlobal(nb);
      var c = new CLOSE { hAdapter = h }; D3DKMTCloseAdapter(ref c);
    }
    Marshal.FreeHGlobal(e.Adapters);
    return res.ToArray();
  }
}
"@
# Adapter names are not always readable this way; without a match the hottest
# adapter that reports a temperature is taken (the Intel iGPU reports 0).
function Get-Temp {
  $best = $null
  foreach ($r in [GpuPerf]::Read()) {
    $p = $r.Split('|'); $t = [double]$p[1]
    if ($p[0] -match $Name -and $t -gt 0) { return $t }
    if ($t -gt 0 -and ($null -eq $best -or $t -gt $best)) { $best = $t }
  }
  return $best
}
if ($WaitBelow -gt 0) {
  $end = (Get-Date).AddSeconds($TimeoutSec)
  do { $t = Get-Temp; if ($null -eq $t -or $t -le $WaitBelow) { break }; Start-Sleep -Milliseconds 1500 } while ((Get-Date) -lt $end)
}
"{0:N1}" -f (Get-Temp)
