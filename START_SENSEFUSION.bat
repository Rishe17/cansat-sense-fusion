@echo off
title Cognitive CanSat - SenseFusion Mission Control
cd /d "%~dp0"
echo Starting Cognitive CanSat SenseFusion on http://127.0.0.1:8088 ...
".venv\Scripts\python.exe" launch.py
pause
