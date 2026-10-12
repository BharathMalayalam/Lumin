@echo off
echo ===================================================
echo   Lumin AI - Running Model Server in Docker
echo ===================================================
echo.

docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker engine is not running. Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo [1/3] Building and starting Mistral inference server container...
docker compose up -d mistral-server

echo.
echo [2/3] Checking / Downloading model weights inside Docker container volume...
docker compose --profile setup run --rm model-downloader

echo.
echo ===================================================
echo [SUCCESS] Mistral Server is running in Docker at:
echo           http://localhost:8010/v1
echo ===================================================
echo.
echo TIP: You can now safely delete the local "mistral_models" folder
echo      to reclaim ~14.5 GB of host storage!
echo.
pause
