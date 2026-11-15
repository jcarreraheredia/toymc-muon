#!/usr/bin/env bash
# ==============================================================================
# run_demo.sh - Demostración guiada de muontoy para presentación
# ==============================================================================
set -e

# Activar venv si existe y no está activo
if [ -z "$VIRTUAL_ENV" ] && [ -d ".venv" ]; then
    echo "[+] Activando entorno virtual .venv..."
    source .venv/bin/activate
fi

echo "=================================================================="
echo "          DEMOSTRACIÓN DE MUONTOY v1.0 (Monte Carlo Muones)       "
echo "=================================================================="
echo ""

echo ">>> PASO 1: Verificación de calidad y tests físicos (pytest)"
python3 -m pytest -q
echo ""

echo ">>> PASO 2: Simulación cósmica estándar (5000 eventos, geometría 4 capas X-Y)"
python3 -m muontoy run --config configs/default.yaml --events 5000 --out results/demo_cosmic
echo ""

echo ">>> PASO 3: Análisis interactivo de los resultados"
python3 scripts/analyze_run.py --dir results/demo_cosmic
echo ""

echo ">>> PASO 4: Barrido sistemático de pitch entre barras (scan)"
python3 -m muontoy scan --config configs/default.yaml --param pitch_cm --values "5.0, 5.2, 5.5, 6.0" --events 1500 --out results/demo_scan
echo ""

echo "=================================================================="
echo " [OK] Demo completada con éxito."
echo " Las figuras y resúmenes se encuentran en:"
echo "   - Simulación cósmica: results/demo_cosmic/plots/"
echo "   - Gráfica de barrido: results/demo_scan/scan_pitch_cm.png"
echo "=================================================================="
