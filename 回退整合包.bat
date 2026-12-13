@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "target=%~1"
if not defined target set /p "target=请输入已停止服务的旧版整合包目录并回车 "
if not defined target exit /b 1
set "target=%target:"=%"
"%target%\runtime\python.exe" -I -B -X utf8 "%~dp0scripts\studio_upgrade.py" "%target%\." --rollback
set "rc=%errorlevel%"
if not "%YUE2_NO_PAUSE%"=="1" pause
exit /b %rc%
