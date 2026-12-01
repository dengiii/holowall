# Builds a standalone HoloWall.exe (no Python needed on the target PC).
# Run from the repository root in PowerShell:  .\scripts\build.ps1
# Output: dist\HoloWall\HoloWall.exe

$ErrorActionPreference = "Stop"

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

pyinstaller --noconfirm --clean --windowed `
    --name HoloWall `
    --paths src `
    --collect-all mediapipe `
    --collect-data trimesh `
    --hidden-import pystray._win32 `
    src\holowall\__main__.py

Write-Host ""
Write-Host "Built dist\HoloWall\HoloWall.exe"
