param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $scriptRoot ".backend_processes.json"

$services = @(
    [pscustomobject]@{
        Name = "Multimodal Backend"
        Key = "backend"
        WorkingDir = Join-Path $scriptRoot "backend"
        App = "app.main:app"
        Port = 8000
    },
    [pscustomobject]@{
        Name = "Context Backend"
        Key = "backend_context"
        WorkingDir = Join-Path $scriptRoot "backend_context"
        App = "main:app"
        Port = 8001
    },
    [pscustomobject]@{
        Name = "Similar Author Backend"
        Key = "backend_similar_author"
        WorkingDir = Join-Path $scriptRoot "backend_similar_author"
        App = "main:app"
        Port = 8002
    }
)

function Test-PortListening {
    param([int]$Port)

    try {
        $listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        return ($listeners | Measure-Object).Count -gt 0
    } catch {
        return $false
    }
}

function Start-BackendWindow {
    param(
        [Parameter(Mandatory = $true)]
        $Service,
        [Parameter(Mandatory = $true)]
        [string]$PythonCommand
    )

    $command = "Set-Location -Path `"$($Service.WorkingDir)`"; & `"$PythonCommand`" -m uvicorn $($Service.App) --host 0.0.0.0 --port $($Service.Port) --reload"

    return Start-Process -FilePath "powershell" -ArgumentList @("-NoExit", "-Command", $command) -PassThru
}

$started = @()

Write-Host "Starting backend services..." -ForegroundColor Cyan

foreach ($service in $services) {
    if (-not (Test-Path $service.WorkingDir)) {
        Write-Warning "Skipping $($service.Name): folder not found -> $($service.WorkingDir)"
        continue
    }

    if (Test-PortListening -Port $service.Port) {
        Write-Warning "Skipping $($service.Name): port $($service.Port) is already in use."
        continue
    }

    try {
        $proc = Start-BackendWindow -Service $service -PythonCommand $PythonExe
        $started += [pscustomobject]@{
            key = $service.Key
            name = $service.Name
            port = $service.Port
            parent_pid = $proc.Id
            working_dir = $service.WorkingDir
            app = $service.App
            started_at = (Get-Date).ToString("o")
        }

        Write-Host "Started $($service.Name) on port $($service.Port) (PID $($proc.Id))." -ForegroundColor Green
    } catch {
        Write-Warning "Failed to start $($service.Name): $($_.Exception.Message)"
    }
}

if ($started.Count -gt 0) {
    $state = [pscustomobject]@{
        created_at = (Get-Date).ToString("o")
        python_exe = $PythonExe
        processes = $started
    }

    $state | ConvertTo-Json -Depth 6 | Set-Content -Path $pidFile -Encoding UTF8
    Write-Host "Saved process state: $pidFile" -ForegroundColor DarkCyan
}

Write-Host "\nHealth endpoints:" -ForegroundColor Cyan
Write-Host "- backend (8000): http://localhost:8000/health"
Write-Host "- backend_context (8001): http://localhost:8001/health"
Write-Host "- backend_similar_author (8002): http://localhost:8002/"
