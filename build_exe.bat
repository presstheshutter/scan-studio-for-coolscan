@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_CMD="
py -3 --version >nul 2>&1
if %errorlevel% equ 0 (
    set "PYTHON_CMD=py -3"
) else (
    python --version >nul 2>&1
    if %errorlevel% equ 0 (
        set "PYTHON_CMD=python"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [오류] Python 실행 파일을 찾을 수 없습니다. Python 3를 설치하고 PATH에 등록해 주세요.
    pause
    exit /b 1
)

for /f "usebackq delims=" %%v in (`%PYTHON_CMD% -c "import coolscan; print(coolscan.__version__)"`) do set "APP_VERSION=%%v"
if "%APP_VERSION%"=="" (
    echo [오류] coolscan.__version__ 을 읽지 못했습니다.
    pause
    exit /b 1
)

%PYTHON_CMD% build_version_info.py --output build\version_info.txt
if errorlevel 1 (
    echo [오류] 버전 정보 파일 생성에 실패했습니다.
    pause
    exit /b 1
)

setlocal enabledelayedexpansion
set "VCRUNTIME_ARGS="
for %%d in (msvcp140.dll msvcp140_1.dll vcruntime140.dll vcruntime140_1.dll) do (
    if exist "%SystemRoot%\System32\%%d" set "VCRUNTIME_ARGS=!VCRUNTIME_ARGS! --add-binary "%SystemRoot%\System32\%%d;.""
)

%PYTHON_CMD% -m PyInstaller --noconfirm --clean --windowed --onefile ^
  --name "ScanStudioForCoolscan_v%APP_VERSION%" ^
  --version-file "build\version_info.txt" ^
  --add-data "LICENSE;." ^
  --add-data "NOTICE;." ^
  --add-data "THIRD_PARTY_LICENSES.md;." ^
  !VCRUNTIME_ARGS! ^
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
    endlocal
    pause
    exit /b 1
)
%PYTHON_CMD% -c "import sys; from PyInstaller.archive.readers import CArchiveReader; toc = CArchiveReader(sys.argv[1]).toc; sys.exit(0 if any(k.replace(chr(92), '/').lower().endswith('/platforms/qwindows.dll') for k in toc) else 1)" "dist\ScanStudioForCoolscan_v%APP_VERSION%.exe"
if errorlevel 1 (
    echo [오류] 빌드된 EXE 내부에 Qt Windows 플랫폼 플러그인(qwindows.dll)이 누락되었습니다.
    endlocal
    pause
    exit /b 1
)
endlocal
echo.
echo 빌드 완료: dist\ScanStudioForCoolscan_v%APP_VERSION%.exe
pause
