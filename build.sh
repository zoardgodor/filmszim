#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
V=venv-build
[ -x $V/bin/python ] || { echo "Virtuális környezet létrehozása ($V)..."; python3 -m venv $V; }
command -v objdump >/dev/null || { echo "Hiányzik a binutils (Fedora: sudo dnf install binutils, Mint: sudo apt install binutils)"; exit 1; }
$V/bin/python deps.py build
echo "PyInstaller build..."
$V/bin/python -m PyInstaller --noconfirm --clean --windowed --name filmszim \
  --add-data "profiles:profiles" --add-data "presets:presets" --add-data "LICENSE:." \
  --collect-all rawpy --collect-all pillow_heif filmszim.py
echo "Kész: dist/filmszim/filmszim"
