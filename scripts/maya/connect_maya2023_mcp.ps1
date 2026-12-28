<#
.SYNOPSIS
    One-click setup & connection verifier for Antigravity <-> Autodesk Maya 2023 MCP.
.DESCRIPTION
    Adapted from GrUViLab agentic_maya shortcut for Project B1 (`proj-b1-mri`).
    1. Detects Python interpreter with maya-mcp (prefers mcp_config.json command, py -3.12, or default py).
    2. Ensures Antigravity's mcp_config.json has the "maya" stdio server configured.
    3. Ensures Maya 2023's userSetup.py auto-starts patched commandPort :7001.
    4. Launches Maya 2023 if not running (or verifies an already-running session).
    5. Runs the read-only end-to-end MCP verification against Maya 2023.
#>
[CmdletBinding()]
param(
    [switch]$NoPause,
    [int]$Port = 7001,
    [int]$StartupTimeoutSeconds = 90
)

$ErrorActionPreference = "Stop"

$ScriptDir      = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnableScript   = Join-Path $ScriptDir "enable_maya2023_commandport.py"
$VerifyScript   = Join-Path $ScriptDir "verify_maya_connection.py"
$MayaExe        = "C:\Program Files\Autodesk\Maya2023\bin\maya.exe"
$MayaUserSetup  = "C:\Autodesk\Maya\2023\scripts\userSetup.py"
$McpConfigPath  = Join-Path $env:USERPROFILE ".gemini\config\mcp_config.json"

function Resolve-MayaMcpPython {
    if (Test-Path $McpConfigPath) {
        try {
            $cfg = Get-Content -Path $McpConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($cfg.mcpServers -and $cfg.mcpServers.maya -and $cfg.mcpServers.maya.command) {
                $cmd = $cfg.mcpServers.maya.command
                if ((Test-Path $cmd) -or (Get-Command $cmd -ErrorAction SilentlyContinue)) {
                    return $cmd
                }
            }
        } catch {}
    }
    foreach ($candidate in @("C:\Program Files\Python\python.exe", "py")) {
        if ((Test-Path $candidate) -or (Get-Command $candidate -ErrorAction SilentlyContinue)) {
            return $candidate
        }
    }
    throw "No Python interpreter found for maya-mcp."
}

function Test-LocalPortOpen {
    param([int]$PortNumber)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $PortNumber, $null, $null)
        if ($async.AsyncWaitHandle.WaitOne(500, $false)) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Project B1: Antigravity <-> Maya 2023 MCP Quick Connect" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$PyExe = Resolve-MayaMcpPython

# 1. Verify maya-mcp package
Write-Host "`n[1/5] Checking maya-mcp package ($PyExe)..." -ForegroundColor Yellow
& $PyExe -c "import maya_mcp; print('      Found maya-mcp', maya_mcp.__version__)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "      maya-mcp not found. Installing via pip..." -ForegroundColor DarkYellow
    & $PyExe -m pip install maya-mcp
    if ($LASTEXITCODE -ne 0) { throw "Failed to install maya-mcp." }
}

# 2. Verify Antigravity mcp_config.json (preserving any other MCP servers)
Write-Host "[2/5] Checking Antigravity MCP config ($McpConfigPath)..." -ForegroundColor Yellow
$mcpDir = Split-Path -Parent $McpConfigPath
if (-not (Test-Path $mcpDir)) { New-Item -ItemType Directory -Path $mcpDir -Force | Out-Null }

$needsConfigWrite = $true
$configObj = $null
if (Test-Path $McpConfigPath) {
    $raw = Get-Content -Path $McpConfigPath -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
    if ($raw -and $raw.Trim().Length -gt 0) {
        try {
            $configObj = $raw | ConvertFrom-Json
            if ($configObj.mcpServers -and $configObj.mcpServers.maya `
                -and $configObj.mcpServers.maya.env `
                -and $configObj.mcpServers.maya.env.MAYA_MCP_CLAUDE_DESKTOP_COMPAT -eq "true") {
                $needsConfigWrite = $false
                Write-Host "      Antigravity mcp_config.json OK." -ForegroundColor Green
            }
        } catch {
            $configObj = $null
        }
    }
}

if ($needsConfigWrite) {
    $mayaEntry = [ordered]@{
        command = $PyExe
        args    = @("-m", "maya_mcp.server")
        env     = [ordered]@{
            MAYA_MCP_CLAUDE_DESKTOP_COMPAT = "true"
        }
    }
    if ($null -eq $configObj) {
        $configObj = [PSCustomObject]@{ mcpServers = [PSCustomObject]@{} }
    }
    if (-not ($configObj.PSObject.Properties.Name -contains "mcpServers")) {
        $configObj | Add-Member -MemberType NoteProperty -Name "mcpServers" -Value ([PSCustomObject]@{})
    }
    if ($configObj.mcpServers.PSObject.Properties.Name -contains "maya") {
        $configObj.mcpServers.maya = $mayaEntry
    } else {
        $configObj.mcpServers | Add-Member -MemberType NoteProperty -Name "maya" -Value $mayaEntry
    }
    $configObj | ConvertTo-Json -Depth 10 | Set-Content -Path $McpConfigPath -Encoding UTF8
    Write-Host "      Updated Antigravity mcp_config.json." -ForegroundColor Green
}

# 3. Verify Maya 2023 userSetup.py auto-start script
Write-Host "[3/5] Checking Maya 2023 auto-start script ($MayaUserSetup)..." -ForegroundColor Yellow
if (Test-Path $MayaUserSetup) {
    Write-Host "      userSetup.py OK." -ForegroundColor Green
} else {
    $mayaScriptsDir = Split-Path -Parent $MayaUserSetup
    if (-not (Test-Path $mayaScriptsDir)) { New-Item -ItemType Directory -Path $mayaScriptsDir -Force | Out-Null }
    $bootstrap = @"
"""Auto-open localhost commandPort :$Port for Maya MCP on Maya 2023 startup."""
import maya.utils as utils

def _bootstrap():
    exec(open(r"$EnableScript", encoding="utf-8").read(), {"__name__": "__main__"})

utils.executeDeferred(_bootstrap)
"@
    Set-Content -Path $MayaUserSetup -Value $bootstrap -Encoding UTF8
    Write-Host "      Installed userSetup.py bootstrap." -ForegroundColor Green
}

# 4. Ensure Maya 2023 is running with port 7001 open
Write-Host "[4/5] Checking Maya 2023 process and commandPort :$Port..." -ForegroundColor Yellow
$mayaProc = Get-Process -Name "maya" -ErrorAction SilentlyContinue
$portOpen = Test-LocalPortOpen -PortNumber $Port

if (-not $mayaProc) {
    if (-not (Test-Path $MayaExe)) {
        throw "Autodesk Maya 2023 not found at $MayaExe"
    }
    Write-Host "      Maya 2023 is not running. Launching Maya 2023..." -ForegroundColor Cyan
    Start-Process -FilePath $MayaExe
    Write-Host "      Waiting up to $StartupTimeoutSeconds seconds for commandPort :$Port..." -ForegroundColor Cyan
    $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        if (Test-LocalPortOpen -PortNumber $Port) {
            $portOpen = $true
            break
        }
        Write-Host "." -NoNewline
    }
    Write-Host ""
    if (-not $portOpen) {
        Write-Host "      Timed out waiting for Maya 2023 port :$Port (Maya may still be loading)." -ForegroundColor Red
    }
} elseif (-not $portOpen) {
    $oneLiner = "exec(open(r`"$EnableScript`", encoding=`"utf-8`").read())"
    try { Set-Clipboard -Value $oneLiner } catch {}
    Write-Host "      Maya 2023 is running, but port :$Port is closed." -ForegroundColor DarkYellow
    Write-Host "      Paste in Maya 2023 Script Editor (Python tab) and press Ctrl+Enter:" -ForegroundColor Cyan
    Write-Host "        $oneLiner" -ForegroundColor White
    if (-not $NoPause) {
        Read-Host "      Press Enter after running it in Maya 2023"
        $portOpen = Test-LocalPortOpen -PortNumber $Port
    }
} else {
    Write-Host "      Maya 2023 is running and port :$Port is open." -ForegroundColor Green
}

# 5. End-to-end read-only MCP verification
Write-Host "[5/5] Running read-only end-to-end MCP verification..." -ForegroundColor Yellow
$exitCode = 1
if ($portOpen) {
    & $PyExe $VerifyScript
    $exitCode = $LASTEXITCODE
} else {
    Write-Host "      Skipping live Maya check because port :$Port is not open yet." -ForegroundColor Red
}

Write-Host ""
if ($exitCode -eq 0) {
    Write-Host "READY! You can now use Maya MCP tools directly in Antigravity." -ForegroundColor Green
} else {
    Write-Host "Connection check did not complete (exit code $exitCode). See messages above." -ForegroundColor Red
}

if (-not $NoPause) {
    Write-Host ""
    Read-Host "Press Enter to close this window"
}
exit $exitCode
