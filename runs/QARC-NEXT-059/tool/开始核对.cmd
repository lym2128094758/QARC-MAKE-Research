@echo off
setlocal
if not defined QARC_PYTHON set "QARC_PYTHON=E:\QARC-Research-Assets\QARC-NEXT-011\venv\Scripts\python.exe"
"%QARC_PYTHON%" -I -B -X utf8 "%~dp0launch.py" Annotate
if errorlevel 1 pause
