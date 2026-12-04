@echo off
cd /d "%~dp0"
echo aultrai web UI: http://localhost:5173/
start "" "http://localhost:5173/"
python -m http.server 5173
