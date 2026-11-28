$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Get-FreeLoopbackPort([int]$start, [int]$end) {
    for ($port = $start; $port -le $end; $port++) {
        $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $port)
        try {
            $listener.Start()
            $listener.Stop()
            return $port
        }
        catch {
            $listener.Stop()
        }
    }
    throw "No available port found between $start and $end."
}

Push-Location $projectRoot
try {
    $python = Get-Command python -ErrorAction Stop
    $npm = Get-Command npm.cmd -ErrorAction Stop
    if (-not (Test-Path "node_modules")) {
        throw "Frontend dependencies are missing. Run 'npm install' from the project folder, then start again."
    }
    & $python.Source -c "import fastapi, uvicorn, chromadb, httpx"
    if ($LASTEXITCODE -ne 0) {
        throw "Backend dependencies are missing. Run 'python -m pip install -r requirements.txt', then start again."
    }
    if (-not (Test-Path ".env")) {
        Copy-Item ".env.example" ".env"
        Write-Host "Created .env from .env.example. Add a private Gemini or Groq API key there to enable LLM answers and scanned-PDF OCR."
    }

    $apiPort = Get-FreeLoopbackPort 8000 8099
    $frontendPort = Get-FreeLoopbackPort 5173 5199
    $powershell = Join-Path $PSHOME "powershell.exe"
    $escapedRoot = $projectRoot.Replace("'", "''")
    $escapedPython = $python.Source.Replace("'", "''")
    $apiCommand = "Set-Location -LiteralPath '$escapedRoot'; & '$escapedPython' -m uvicorn app.main:app --host 127.0.0.1 --port $apiPort"
    $apiEncodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($apiCommand))
    $apiWindow = Start-Process -FilePath $powershell `
        -ArgumentList @("-NoExit", "-EncodedCommand", $apiEncodedCommand) -PassThru

    $apiUrl = "http://127.0.0.1:$apiPort"
    $apiReady = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri "$apiUrl/health" -TimeoutSec 2
            $apiReady = $true
            break
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $apiReady) {
        throw "API did not become ready in its PowerShell window."
    }

    $previousProxyTarget = $env:VITE_API_PROXY_TARGET
    $env:VITE_API_PROXY_TARGET = $apiUrl
    try {
        $escapedNpm = $npm.Source.Replace("'", "''")
        $frontendCommand = "`$env:VITE_API_PROXY_TARGET='$apiUrl'; Set-Location -LiteralPath '$escapedRoot'; & '$escapedNpm' run dev -- --host 127.0.0.1 --port $frontendPort --strictPort"
        $frontendEncodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($frontendCommand))
        $frontendWindow = Start-Process -FilePath $powershell `
            -ArgumentList @("-NoExit", "-EncodedCommand", $frontendEncodedCommand) -PassThru
    }
    finally {
        $env:VITE_API_PROXY_TARGET = $previousProxyTarget
    }

    $frontendUrl = "http://127.0.0.1:$frontendPort"
    $frontendReady = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $response = Invoke-WebRequest -Uri $frontendUrl -TimeoutSec 2 -UseBasicParsing
            if ($response.StatusCode -eq 200) {
                $frontendReady = $true
                break
            }
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }
    if (-not $frontendReady) {
        throw "Frontend did not become ready in its PowerShell window."
    }

    Write-Host ""
    Write-Host "PCCOE Knowledge Assistant is ready:"
    Write-Host "  App:     $frontendUrl"
    Write-Host "  API docs: $apiUrl/docs"
    Write-Host "  API window PID: $($apiWindow.Id)   Frontend window PID: $($frontendWindow.Id)"
    if ($health.provider -eq "mock") {
        Write-Warning "The API is using the no-key fallback, not an LLM. Add GEMINI_API_KEY or GROQ_API_KEY to .env, then rerun this launcher."
    }
    try {
        $crawl = Invoke-RestMethod -Uri "$apiUrl/api/scraper/status" -TimeoutSec 5
        Write-Host "  Crawl:   $($crawl.status), processed $($crawl.processed), failed $($crawl.failed), queued $($crawl.queued)"
    }
    catch {
        Write-Warning "Could not read crawler status yet. Check $apiUrl/api/scraper/status."
    }
}
finally {
    Pop-Location
}
