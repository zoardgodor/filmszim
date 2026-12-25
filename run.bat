@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "V=venv"
set "BASEPY=python"
where py >nul 2>nul && set "BASEPY=py -3"
if not exist %V%\Scripts\python.exe echo Virtuális környezet létrehozása (%V%)...
if not exist %V%\Scripts\python.exe %BASEPY% -m venv %V%
if not exist %V%\Scripts\python.exe goto fail
%V%\Scripts\python deps.py || goto fail
echo Indítás...
%V%\Scripts\python filmszim.py || goto fail
exit /b 0
:fail
echo HIBA történt, lásd a fenti kimenetet.
pause
exit /b 1
