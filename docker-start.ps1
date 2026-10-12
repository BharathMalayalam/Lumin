Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Lumin AI - Running Model Server in Docker" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Docker daemon is not running. Please start Docker Desktop and re-run this script." -ForegroundColor Red
    Exit 1
}

Write-Host "[1/3] Building and starting Mistral inference server container..." -ForegroundColor Yellow
docker compose up -d mistral-server

Write-Host "`n[2/3] Checking / Downloading model weights inside Docker container volume..." -ForegroundColor Yellow
docker compose --profile setup run --rm model-downloader

Write-Host "`n===================================================" -ForegroundColor Green
Write-Host "[SUCCESS] Mistral Server is running in Docker at:" -ForegroundColor Green
Write-Host "          http://localhost:8010/v1" -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Green
Write-Host ""
Write-Host "TIP: You can now safely delete the local 'mistral_models' folder" -ForegroundColor Yellow
Write-Host "     to reclaim ~14.5 GB of host storage!" -ForegroundColor Yellow
