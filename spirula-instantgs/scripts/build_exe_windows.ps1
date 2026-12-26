# Build dist\spgs.exe on Windows (PyInstaller cannot cross-compile from Linux/macOS).
# Usage (PowerShell, from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\build_exe_windows.ps1
# Optional mirror:
#   $env:PIP_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
$Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$PipArgs = @()
if ($env:PIP_INDEX_URL) { $PipArgs = @("-i", $env:PIP_INDEX_URL) }

& $Py -m pip install @PipArgs "numpy>=1.24" "Pillow>=9.0" "opencv-python-headless>=4.5"
& $Py -m PyInstaller --version 2>$null
if ($LASTEXITCODE -ne 0) { & $Py -m pip install @PipArgs pyinstaller }

if (Test-Path build\pyinstaller) { Remove-Item -Recurse -Force build\pyinstaller }
if (Test-Path dist\spgs.exe) { Remove-Item -Force dist\spgs.exe }

& $Py -m PyInstaller `
  --noconfirm --clean --onefile --name spgs `
  --paths "$Root" `
  --exclude-module tkinter --exclude-module matplotlib --exclude-module PyQt5 `
  --exclude-module PySide6 --exclude-module IPython --exclude-module pytest `
  --exclude-module scipy --exclude-module pandas `
  --distpath "$Root\dist" --workpath "$Root\build\pyinstaller" --specpath "$Root\build" `
  "$Root\scripts\spgs_cli.py"

Write-Host "built: dist\spgs.exe"
& .\dist\spgs.exe --version
& .\dist\spgs.exe --help | Select-Object -First 12