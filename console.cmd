@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
where py >nul 2>&1 && (py -3.12 -V >nul 2>&1 && goto python)
where uv >nul 2>&1 || goto missing
uv run --no-project --python 3.12 console.py %*
goto done
:python
py -3.12 console.py %*
:done
if errorlevel 1 (
  pause
  exit /b 1
)
exit /b 0
:missing
echo Install uv and add it to PATH.
pause
exit /b 1
