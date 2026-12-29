@echo off
chcp 65001 >nul
cd /d "%~dp0"
title MuonToy - Instalador para Windows

echo ========================================================
echo   MuonToy - Instalacion inicial en Windows
echo ========================================================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo [ERROR] No se encontro Python 3 instalado en el sistema.
        echo Descargalo desde https://www.python.org/downloads/ y marca
        echo "Add Python to PATH" durante la instalacion.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creando entorno virtual en .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Entorno virtual .venv ya existe.
)

echo [2/3] Actualizando pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Instalando dependencias de requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Ocurrio un problema al instalar dependencias.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Instalacion completada correctamente.
echo   Ya puedes hacer doble clic en iniciar_app.bat
echo ========================================================
echo.
pause
