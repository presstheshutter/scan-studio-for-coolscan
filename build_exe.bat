@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_CMD="
where py >nul 2>&1
if %errorlevel% equ 0 (
    set "PYTHON_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel% equ 0 (
        set "PYTHON_CMD=python"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [오류] Python 실행 파일을 찾을 수 없습니다. Python 3를 설치하고 PATH에 등록해 주세요.
    pause
    exit /b 1
)

%PYTHON_CMD% -m PyInstaller --noconfirm --clean --windowed --onefile --name "ScanStudioForCoolscan" ^
  --add-data "LICENSE;." ^
  --add-data "NOTICE;." ^
  --add-data "THIRD_PARTY_LICENSES.md;." ^
  --hidden-import coolscan.usb_transport ^
  --hidden-import coolscan.scsi_transport ^
  --exclude-module matplotlib ^
  --exclude-module scipy ^
  --exclude-module pandas ^
  --exclude-module sklearn ^
  --exclude-module IPython ^
  --exclude-module jupyter ^
  --exclude-module tkinter ^
  --exclude-module _tkinter ^
  --exclude-module sympy ^
  --exclude-module trimesh ^
  --exclude-module onnxruntime ^
  --exclude-module fitz ^
  --exclude-module pymupdf ^
  --exclude-module build123d ^
  --exclude-module OCP ^
  --exclude-module openpyxl ^
  --exclude-module networkx ^
  --exclude-module pytest ^
  --exclude-module PySide6 ^
  --exclude-module PySide2 ^
  --exclude-module PyQt6 ^
  main.py
if errorlevel 1 (
    pause
    exit /b 1
)
echo.
echo 빌드 완료: dist\ScanStudioForCoolscan.exe
pause
