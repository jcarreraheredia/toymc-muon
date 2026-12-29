@echo off
chcp 65001 >nul
cd /d "%~dp0"
title MuonToy - Aplicacion Web Interactiva

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY_EXE=python"
    ) else (
        where py >nul 2>nul
        if %errorlevel%==0 (
            set "PY_EXE=py -3"
        ) else (
            echo [ERROR] No se encontro Python 3. Ejecuta instalar_windows.bat primero.
            pause
            exit /b 1
        )
    )
)

%PY_EXE% -c "import streamlit, plotly" >nul 2>nul
if errorlevel 1 (
    echo [AVISO] Faltan streamlit o plotly en este entorno.
    set /p INSTALL_NOW="Deseas instalar las dependencias de requirements.txt ahora? (S/N): "
    if /i "%INSTALL_NOW%"=="S" (
        %PY_EXE% -m pip install -r requirements.txt
        if errorlevel 1 (
            echo [ERROR] No se pudieron instalar las dependencias.
            pause
            exit /b 1
        )
    ) else (
        echo Cancelado. Ejecuta instalar_windows.bat para configurar el entorno.
        pause
        exit /b 1
    )
)

echo Iniciando MuonToy en http://localhost:8501 ...
echo (Cierra esta ventana cuando termines de usar la app.)
echo.
%PY_EXE% -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 (
    echo.
    echo [ERROR] La aplicacion se detuvo con un error.
    pause
    exit /b 1
)
