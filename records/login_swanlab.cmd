@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\swanlab.exe" (
  echo SwanLab is not installed in the project .venv.
  echo Please follow records\README_SwanLab.md.
  pause
  exit /b 1
)
echo Sign in to your own SwanLab account.
echo Find your API Key at https://swanlab.cn/settings
echo Paste it only into the login prompt below, then press Enter.
".venv\Scripts\swanlab.exe" login
set "taskExitCode=%ERRORLEVEL%"
if not "%taskExitCode%"=="0" (
  echo Login did not complete. You can run this file again.
) else (
  echo Login command completed.
)
pause
exit /b %taskExitCode%

