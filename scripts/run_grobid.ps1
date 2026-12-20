$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $root "configs\ingestion.yaml"
$image = $null
foreach ($line in Get-Content -Path $configPath) {
    $trimmed = ($line -split "#", 2)[0].Trim()
    if ($trimmed -match "^grobid_image:\s*(.+)$") {
        $image = $Matches[1].Trim().Trim('"').Trim("'")
    }
}
if (-not $image) { throw "grobid_image est absent de configs/ingestion.yaml." }
$existing = docker images --format "{{.Repository}}:{{.Tag}}" | Where-Object { $_ -eq $image }
if (-not $existing) {
    docker pull $image
    if ($LASTEXITCODE -ne 0) { throw "Le pull de $image a échoué." }
}
$running = docker ps --filter "name=grobid-rke" --format "{{.Names}}"
if ($running -ne "grobid-rke") {
    $stopped = docker ps -a --filter "name=grobid-rke" --format "{{.Names}}"
    if ($stopped -eq "grobid-rke") {
        docker start grobid-rke | Out-Null
    } else {
        docker run -d --name grobid-rke --init --ulimit core=0 -p 8070:8070 $image | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { throw "Le démarrage du conteneur GROBID a échoué." }
}
$alive = $false
for ($i = 0; $i -lt 90; $i++) {
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8070/api/isalive" -UseBasicParsing -TimeoutSec 5
        if ($response.Content.Trim().ToLower() -eq "true") { $alive = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $alive) { throw "GROBID n'est pas disponible sur http://localhost:8070/api/isalive." }
$version = (Invoke-WebRequest -Uri "http://localhost:8070/api/version" -UseBasicParsing -TimeoutSec 10).Content.Trim()
Write-Host "GROBID prêt. image=$image version=$version"
