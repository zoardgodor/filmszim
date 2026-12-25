@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "V=venv-build"
set "BASEPY=python"
where py >nul 2>nul && set "BASEPY=py -3"
if not exist %V%\Scripts\python.exe echo Virtuális környezet létrehozása (%V%)...
if not exist %V%\Scripts\python.exe %BASEPY% -m venv %V%
if not exist %V%\Scripts\python.exe goto fail
%V%\Scripts\python deps.py build || goto fail
echo PyInstaller build...
%V%\Scripts\python -m PyInstaller --noconfirm --clean --windowed --name filmszim --add-data "profiles:profiles" --add-data "presets:presets" --add-data "LICENSE:." --collect-all rawpy --collect-all pillow_heif filmszim.py || goto fail
echo Kész: dist\filmszim\filmszim.exe
pause
exit /b 0
:fail
echo HIBA történt, lásd a fenti kimenetet.
pause
exit /b 1
