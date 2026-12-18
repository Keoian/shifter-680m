# Claude Code on the local shifter server (Qwen4-35B-A3B on the Radeon Pro 5500M).
#
# Started by the desktop shortcut "Claude Code (Shifter Qwen 4)". Starts the server
# (run-qwen4-8081.bat) if it is not answering, puts its API key (api-key.txt, if there is
# one) where Claude Code sends it, and runs Claude Code with claude-code-shifter.json: every
# model name set to the local model, the 393,216-token context, and auto mode, whose safety
# check runs on the same model (Claude Code's built-in check, CLAUDE_CODE_AUTO_MODE_SERVER=0).
# Your normal Claude Code settings and login are untouched. Extra arguments go to claude.
#
# It runs a frozen copy of Claude Code, %USERPROFILE%\.local\share\shifter\claude-code\claude.exe
# (SHIFTER_CLAUDE_EXE overrides it), with auto-update off in these sessions, while your normal
# claude keeps updating. A new version changes Claude Code's prompts, and this server then reads
# them again (about 40 s for the system prompt, 55 s for the safety check's); to move to one,
# copy it there from %USERPROFILE%\.local\share\claude\versions\<version> and note it in VERSION.txt.
# Without the copy it falls back to claude on PATH.
#
# Start it by path (powershell -Command "& '...\claude-shifter.ps1'"), not with -File.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent (Split-Path -Parent $here)
$base = 'http://127.0.0.1:8081'
$host.UI.RawUI.WindowTitle = 'Claude Code (Shifter Qwen 4)'

function Test-Shifter {
  try { return (Invoke-WebRequest "$base/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { return $false }
}

if (-not (Test-Shifter)) {
  Write-Host 'The shifter server is not running; starting it (about 2 minutes)...'
  Start-Process cmd.exe -ArgumentList '/k', "`"$repo\run-qwen4-8081.bat`"" -WorkingDirectory $repo -WindowStyle Minimized
  $deadline = (Get-Date).AddMinutes(8)
  while (-not (Test-Shifter)) {
    if ((Get-Date) -gt $deadline) {
      Write-Host 'The server did not come up in 8 minutes; see its window.' -ForegroundColor Red
      Read-Host 'Press Enter to close'
      exit 1
    }
    Start-Sleep -Seconds 3
  }
  Write-Host 'Server ready.'
}

$keyFile = Join-Path $repo 'api-key.txt'
if (Test-Path $keyFile) {
  $env:ANTHROPIC_AUTH_TOKEN = (Get-Content $keyFile -TotalCount 1).Trim()
} else {
  $env:ANTHROPIC_AUTH_TOKEN = 'local'  # loopback-only server: any value
}

$claudeExe = $env:SHIFTER_CLAUDE_EXE
if (-not $claudeExe) { $claudeExe = Join-Path $env:USERPROFILE '.local\share\shifter\claude-code\claude.exe' }
if (-not (Test-Path $claudeExe)) {
  Write-Host "No frozen Claude Code at $claudeExe; using claude on PATH (it updates itself)." -ForegroundColor Yellow
  $claudeExe = 'claude'
}

& $claudeExe --settings (Join-Path $here 'claude-code-shifter.json') @args
