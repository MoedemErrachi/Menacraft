$ErrorActionPreference = "Continue"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $scriptRoot ".backend_processes.json"
$targetPorts = @(8000, 8001, 8002)
$stoppedPids = @{}

function Stop-TrackedProcess {
    param(
        [int]$Pid,
        [string]$Reason
    )

    if ($stoppedPids.ContainsKey($Pid)) {
        return
    }

    $proc = Get-Process -Id $Pid -ErrorAction SilentlyContinue
    if (-not $proc) {
        return
    }

    try {
        Stop-Process -Id $Pid -Force -ErrorAction Stop
        $stoppedPids[$Pid] = $true
        Write-Host "Stopped PID $Pid ($Reason)." -ForegroundColor Green
    } catch {
        Write-Warning "Failed to stop PID $Pid ($Reason): $($_.Exception.Message)"
    }
}

Write-Host "Stopping backend services..." -ForegroundColor Cyan

if (Test-Path $pidFile) {
    try {
        $state = Get-Content -Path $pidFile -Raw | ConvertFrom-Json
        foreach ($entry in @($state.processes)) {
            if ($null -ne $entry.parent_pid) {
                Stop-TrackedProcess -Pid ([int]$entry.parent_pid) -Reason ([string]$entry.name)
            }
        }
    } catch {
        Write-Warning "Could not read PID state file: $($_.Exception.Message)"
    }

    Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
}

# Fallback by port in case PID file is stale or missing.
foreach ($port in $targetPorts) {
    try {
        $listeners = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    } catch {
        $listeners = @()
    }

    foreach ($listener in @($listeners)) {
        $pid = [int]$listener.OwningProcess
        if ($stoppedPids.ContainsKey($pid)) {
            continue
        }

        $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $pid" -ErrorAction SilentlyContinue
        $cmd = [string]$procInfo.CommandLine
        $isBackendUvicorn = $cmd -match "uvicorn" -and $cmd -match "--port\s+$port"

        if ($isBackendUvicorn) {
            Stop-TrackedProcess -Pid $pid -Reason "port $port listener"
        }
    }
}

if ($stoppedPids.Count -eq 0) {
    Write-Host "No backend processes were found to stop." -ForegroundColor Yellow
} else {
    Write-Host "Stopped $($stoppedPids.Count) backend process(es)." -ForegroundColor Cyan
}
