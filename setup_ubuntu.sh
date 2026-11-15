#!/usr/bin/env bash
# ==============================================================================
# setup_ubuntu.sh - Preparación de entorno para muontoy en Ubuntu
# ==============================================================================
set -e

echo "=== Configurando entorno para muontoy en Ubuntu ==="

# 1. Comprobar Python 3
if ! command -v python3 &> /dev/null; then
    echo "[!] Python 3 no está instalado. Instalándolo con apt..."
    sudo apt update && sudo apt install -y python3 python3-pip python3-venv
fi

# 2. Comprobar módulo venv
if ! python3 -m venv --help &> /dev/null; then
    echo "[!] python3-venv no está instalado. Instalándolo con apt..."
    sudo apt update && sudo apt install -y python3-venv
fi

# 3. Crear entorno virtual si no existe
if [ ! -d ".venv" ]; then
    echo "[+] Creando entorno virtual en .venv..."
    python3 -m venv .venv
else
    echo "[i] Entorno virtual .venv ya existe."
fi

# 4. Activar entorno virtual
echo "[+] Activando entorno virtual..."
source .venv/bin/activate

# 5. Instalar dependencias
echo "[+] Instalando dependencias desde requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

# 6. Ejecutar pruebas unitarias para certificar instalación
echo "[+] Verificando la instalación con pytest..."
python3 -m pytest -q

echo ""
echo "=================================================================="
echo " [OK] Instalación completada con éxito."
echo " Para activar el entorno en futuras sesiones ejecute:"
echo "     source .venv/bin/activate"
echo " Para ejecutar la demo automática ejecute:"
echo "     ./run_demo.sh"
echo "=================================================================="
