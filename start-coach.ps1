$ErrorActionPreference = "Stop"

$RootDir = "C:\chess-coach"
$WebDir  = Join-Path $RootDir "web"
$VenvPy  = Join-Path $RootDir ".venv\Scripts\python.exe"
$Ports   = @(8081, 8000, 5173)

# Prevent tethering/system proxy interference on local loopback traffic
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"

function Stop-StaleServices {
    Write-Host "[cleanup] Clearing stale processes on ports $($Ports -join ', ') and orphaned Stockfish..." -ForegroundColor DarkGray
    Get-Process -Name "stockfish*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    foreach ($port in $Ports) {
        $pids = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($procId in $pids) {
            if ($procId -and $procId -ne $PID) {
                & taskkill.exe /PID $procId /T /F 2>$null | Out-Null
            }
        }
    }
}

function Wait-HttpReady {
    param(
        [string]$Name,
        [string]$Url,
        [System.Diagnostics.Process]$Process,
        [int]$TimeoutSec = 60
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    Write-Host -NoNewline "[wait] $Name ($Url) "
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            Write-Host " FAILED" -ForegroundColor Red
            throw "$Name exited unexpectedly with code $($Process.ExitCode). Check its console window."
        }
        $code = & curl.exe -s --noproxy "*" -o NUL -w "%{http_code}" $Url 2>$null
        if ($code -eq "200") {
            Write-Host " READY" -ForegroundColor Green
            return
        }
        Write-Host -NoNewline "."
        Start-Sleep -Seconds 1
    }
    Write-Host " TIMEOUT" -ForegroundColor Red
    throw "Timed out waiting for $Name after ${TimeoutSec}s."
}

# Pre-flight validation
if (-not (Get-Command "llama-server" -ErrorAction SilentlyContinue)) {
    throw "llama-server not found in PATH."
}
if (-not (Test-Path $VenvPy)) {
    throw "Python venv not found at $VenvPy"
}

Stop-StaleServices

$procs = @()
try {
    # 1. llama-server on 8081 (Qwen4 24GB VRAM config + deepseek reasoning split)
    Write-Host "[start] llama-server on :8081..." -ForegroundColor Cyan
    $llamaArgs = @(
        "-hf", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
        "--no-mmproj",
        "--port", "8081",
        "-c", "8192",
        "-np", "1",
        "-ngl", "99",
        "-fa", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "--reasoning-format", "deepseek",
        "--no-reasoning-preserve"
    )
    $llamaProc = Start-Process -FilePath "llama-server" -ArgumentList $llamaArgs -WorkingDirectory $RootDir -PassThru
    $procs += $llamaProc

    # 2. FastAPI backend on 8000
    Write-Host "[start] FastAPI (uvicorn) on :8000..." -ForegroundColor Cyan
    $apiArgs = @("-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8000", "--timeout-keep-alive", "65")
    $apiProc = Start-Process -FilePath $VenvPy -ArgumentList $apiArgs -WorkingDirectory $RootDir -PassThru
    $procs += $apiProc

    # 3. Vite frontend on 5173
    Write-Host "[start] Vite dev server on :5173..." -ForegroundColor Cyan
    $viteProc = Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", "npm run dev -- --port 5173 --strictPort") -WorkingDirectory $WebDir -PassThru
    $procs += $viteProc

    # Wait until all 3 services are actually ready (prevents 503 Loading model)
    Wait-HttpReady -Name "FastAPI"      -Url "http://127.0.0.1:8000/api/health" -Process $apiProc   -TimeoutSec 30
    Wait-HttpReady -Name "Vite"         -Url "http://localhost:5173/"           -Process $viteProc  -TimeoutSec 30
    Wait-HttpReady -Name "llama-server" -Url "http://127.0.0.1:8081/health"     -Process $llamaProc -TimeoutSec 180

    Write-Host "`nAll services ready. Opening http://localhost:5173/" -ForegroundColor Green
    Start-Process "http://localhost:5173/"

    Write-Host "Press ENTER (or Ctrl+C) in this window to shut down all 3 servers cleanly." -ForegroundColor Yellow
    [void](Read-Host)
}
finally {
    Write-Host "`n[shutdown] Stopping llama-server, FastAPI, Vite, and Stockfish..." -ForegroundColor Yellow
    foreach ($p in $procs) {
        if ($p -and -not $p.HasExited) {
            & taskkill.exe /PID $p.Id /T /F 2>$null | Out-Null
        }
    }
    Get-Process -Name "stockfish*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Write-Host "[shutdown] Done." -ForegroundColor Green
}
