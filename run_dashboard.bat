@echo off
cd /d "%~dp0"
echo Starting Helpify Multilingual Emergency Voice Alert System...
echo Open http://127.0.0.1:8080 in your browser.
start "" http://127.0.0.1:8080
python src\server.py --host 127.0.0.1 --port 8080
pause
