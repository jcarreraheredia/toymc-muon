# Guía de Instalación y Ejecución en Ubuntu (v2.0)

Esta guía permite desplegar y ejecutar **muontoy v2.0** (ramas `main` y `volcano-ml`) en Ubuntu 20.04, 22.04 o 24.04 LTS.

---

## 1. Requisitos Previos del Sistema

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-venv git
```

*(Opcional: para usar GPU NVIDIA en entrenamiento PyTorch, verifica `nvidia-smi` y los controladores CUDA del sistema).*

---

## 2. Instalación Automática (Recomendada)

```bash
chmod +x setup_ubuntu.sh run_demo.sh
./setup_ubuntu.sh
```

El script crea un entorno virtual aislado en `.venv` (compatible con PEP 668), instala dependencias y valida la instalación con `pytest`.

---

## 3. Instalación Manual Paso a Paso

### Opción A: CPU (más liviana y rápida de instalar)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python3 -m pytest -q
```

### Opción B: GPU NVIDIA (CUDA 12.6)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
python3 -m pytest -q
```

---

## 4. Ejecución de Simulaciones, ML y Aplicación Web

### Aplicación web interactiva (Streamlit + Plotly)

```bash
python3 -m streamlit run app.py --server.address 127.0.0.1
```

Para exposición pública en red o contenedor, activa el modo de solo lectura en disco:

```bash
MUONTOY_PUBLIC_MODE=1 python3 -m streamlit run app.py
```

### Comandos principales CLI

```bash
# 1. Simulación volcánica Cotopaxi con volcán 3D, blindaje Pb y Residual DNN
python3 -m muontoy run --config configs/volcano_cotopaxi_ml.yaml --events 500 --seed 12345 --out results/volcano_cotopaxi_ml

# 2. Simulación estándar (barras X-Y-X-Y, Landau, cos^10 theta)
python3 -m muontoy run --config configs/default.yaml --events 5000 --out results/default_bars

# 3. Otras geometrías de centelladores
python3 -m muontoy run --config configs/triangular_bars.yaml --events 500 --out results/triangular_bars
python3 -m muontoy run --config configs/tubes.yaml --events 500 --out results/tubes
python3 -m muontoy run --config configs/pyramids.yaml --events 500 --out results/pyramids
python3 -m muontoy run --config configs/hexagons.yaml --events 500 --out results/hexagons
python3 -m muontoy run --config configs/tiles.yaml --events 500 --out results/tiles

# 4. Análisis estadístico de una corrida guardada
python3 scripts/analyze_run.py --dir results/default_bars

# 5. Barrido paramétrico (ej. pitch entre barras)
python3 -m muontoy scan --config configs/default.yaml --param pitch_cm --values "5.0,5.2,5.5,6.0" --events 1500 --out results/scan_pitch
```

### Reproducir dataset multi-geometría y entrenamiento ML

```bash
# Pipeline completo en un solo comando (dataset 60k + entrenamiento + diagrama + pytest)
python3 scripts/reproduce_all.py --events-per-geometry 10000 --seed 42 --device auto

# O paso a paso:
python3 -m muontoy dataset --all-geometries --events-per-geometry 10000 --seed 42 --out datasets/volcano_ml_multigeom_60k
python3 scripts/train_ml.py --dataset datasets/volcano_ml_multigeom_60k --out models --device auto --cv --logo
python3 scripts/generate_ml_diagram.py
```

---

## 5. Notas de Seguridad y Pruebas

- Todos los archivos `.pt` y `.npz` se cargan de forma segura (`weights_only=True`, `allow_pickle=False`).
- La suite `python3 -m pytest -q` incluye `tests/test_security.py` además de las pruebas físicas, geométricas, volcánicas y de ML.
- Los resultados de referencia curados están indexados en [`results/README.md`](../results/README.md).
