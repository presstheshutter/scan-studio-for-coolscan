@echo off
chcp 65001 >nul
cd /d "%~dp0"

py -3 --version >nul 2>&1
if %errorlevel% equ 0 (
    py -3 main.py %*
    goto :done
)

python --version >nul 2>&1
if %errorlevel% equ 0 (
    python main.py %*
    goto :done
)

echo [오류] Python 실행 파일을 찾을 수 없습니다. Python 3를 설치하고 PATH에 등록해 주세요.
pause
exit /b 1

:done
if errorlevel 1 pause
