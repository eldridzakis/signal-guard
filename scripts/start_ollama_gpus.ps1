<#
.SYNOPSIS
Starts or stops the two pinned Ollama servers used by the local-Ollama replication.

.DESCRIPTION
Server k listens on 127.0.0.1:(11435 + k) and sees only GPU k. CUDA_DEVICE_ORDER=PCI_BUS_ID makes the CUDA index
match nvidia-smi's index, so GPU name and UUID recorded by scripts/local_ollama.py match the slot. Each server
serves one request at a time and keeps one model loaded. OLLAMA_MODELS is left unset, so both servers share the
default model store. Logs go to Data/local_ollama/ollama_gpu<k>.log.

-Stop kills only the processes that own those ports when their image is ollama.

.EXAMPLE
pwsh scripts/start_ollama_gpus.ps1

.EXAMPLE
pwsh scripts/start_ollama_gpus.ps1 -Stop
#>
[CmdletBinding()]
param([switch]$Stop)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $repo 'Data\local_ollama'
$basePort = 11435
$ports = @(0, 1) | ForEach-Object { $basePort + $_ }

function Get-Listeners([int]$Port) {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
}

if ($Stop) {
    foreach ($port in $ports) {
        foreach ($conn in Get-Listeners $port) {
            $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
            if ($null -eq $proc) { continue }
            if ($proc.ProcessName -ine 'ollama') {
                Write-Warning "port $port is owned by $($proc.ProcessName) (pid $($proc.Id)), not ollama; leaving it alone"
                continue
            }
            Stop-Process -Id $proc.Id -Force
            Write-Host "stopped ollama pid $($proc.Id) on port $port"
        }
    }
    return
}

foreach ($port in $ports) {
    if (Get-Listeners $port) {
        throw "port $port is already in use; run with -Stop first"
    }
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

foreach ($k in @(0, 1)) {
    $port = $basePort + $k
    $log = Join-Path $logDir "ollama_gpu$k.log"
    $envVars = @{
        CUDA_DEVICE_ORDER        = 'PCI_BUS_ID'
        CUDA_VISIBLE_DEVICES     = "$k"
        OLLAMA_HOST              = "127.0.0.1:$port"
        OLLAMA_NUM_PARALLEL      = '1'
        OLLAMA_MAX_LOADED_MODELS = '1'
        OLLAMA_KEEP_ALIVE        = '-1'
    }
    # The child inherits the environment at launch, so set it only for the Start-Process call.
    $saved = @{}
    foreach ($name in $envVars.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $envVars[$name], 'Process')
    }
    try {
        $cmdLine = "/c ollama serve > `"$log`" 2>&1"
        Start-Process -FilePath 'cmd.exe' -ArgumentList $cmdLine -WindowStyle Hidden | Out-Null
    } finally {
        foreach ($name in $envVars.Keys) {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
}

foreach ($port in $ports) {
    $deadline = (Get-Date).AddSeconds(60)
    while ($true) {
        try {
            $version = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/version" -TimeoutSec 3
            Write-Host "port $port answers: ollama $($version.version)"
            break
        } catch {
            if ((Get-Date) -gt $deadline) {
                throw "ollama on port $port did not answer /api/version within 60 s (see $logDir)"
            }
            Start-Sleep -Seconds 2
        }
    }
}
