#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
V=venv
[ -x $V/bin/python ] || { echo "Virtuális környezet létrehozása ($V)..."; python3 -m venv $V; }
$V/bin/python deps.py
echo "Indítás..."
exec $V/bin/python filmszim.py
