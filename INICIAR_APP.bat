@echo off
title Reconocimiento de Personas
cd /d "%~dp0"

rem --- 1. Si hay un entorno copiado de otro computador y no funciona, se borra ---
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import torch, cv2, yaml, PIL" >/dev/null 2>&1
    if errorlevel 1 (
        echo El entorno .venv no funciona en este computador. Se va a crear de nuevo...
        rmdir /s /q .venv
    )
)

rem --- 2. Primera vez: crear el entorno e instalar las librerias (10 a 15 minutos) ---
if not exist ".venv\Scripts\python.exe" (
    set "PY="
    for %%v in (3.12 3.11 3.13 3.10) do (
        if not defined PY (
            py -%%v -c "pass" >/dev/null 2>&1 && set "PY=py -%%v"
        )
    )
    call :crear_entorno
    if errorlevel 1 exit /b 1
)

rem --- 3. Revisar que este el modelo entrenado ---
if not exist "models\modelo_reconocimiento.pt" (
    echo.
    echo Falta el modelo: copia modelo_reconocimiento.pt dentro de la carpeta models
    pause
    exit /b 1
)

rem --- 4. Abrir la aplicacion ---
echo Abriendo la aplicacion...
".venv\Scripts\python.exe" -m src.app
if errorlevel 1 pause
exit /b 0

:crear_entorno
rem Respaldo: Python instalado sin el lanzador "py" (por ejemplo desde Microsoft Store)
if not defined PY python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo.
    echo No se encontro Python 3.10, 3.11, 3.12 ni 3.13.
    echo Instala Python 3.12 desde https://www.python.org/downloads/ marcando "Add python.exe to PATH"
    echo y vuelve a abrir este archivo.
    pause
    exit /b 1
)
echo Preparando el entorno por primera vez con %PY% (tarda de 10 a 15 minutos)...
%PY% -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -c "import torch, cv2, yaml, PIL" >/dev/null 2>&1
if errorlevel 1 (
    echo.
    echo La instalacion no termino bien. Revisa la conexion a internet y vuelve a abrir este archivo.
    rmdir /s /q .venv
    pause
    exit /b 1
)
echo Entorno listo.
exit /b 0
