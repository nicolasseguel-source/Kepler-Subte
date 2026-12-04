@echo off
cd /d "%~dp0"
title Kepler Subte
set PYTHONUTF8=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
where py >nul 2>&1 && (
  py -3 lanzar_kepler.py
) || (
  python lanzar_kepler.py
)
if errorlevel 1 pause
