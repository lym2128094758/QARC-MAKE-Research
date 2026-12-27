#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3.12 -m venv .venv; fi
if [ ! -f .venv/installed ]; then
 .venv/bin/python -I -m pip install --disable-pip-version-check -r runs/QARC-NEXT-062/requirements.txt
 touch .venv/installed
fi
exec .venv/bin/python -I -B -X utf8 runs/QARC-NEXT-062/replay.py "${1:-Verify}"
