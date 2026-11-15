# Guía Rápida de Instalación y Ejecución en Ubuntu

Esta guía está diseñada para desplegar y correr **muontoy** en una máquina con sistema operativo Ubuntu (20.04, 22.04 o 24.04 LTS) recién instalada.

---

## 1. Requisitos Previos del Sistema (Ubuntu)

Asegúrate de contar con Python 3 (versión 3.10 o superior) y las herramientas de entornos virtuales. Abre una terminal y ejecuta:

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-venv git
```

---

## 2. Instalación Automática (Recomendada)

El paquete incluye un script automatizado que prepara el entorno virtual e instala todas las dependencias necesarias:

```bash
chmod +x setup_ubuntu.sh run_demo.sh
./setup_ubuntu.sh
```

El script:
1. Comprueba la presencia de Python 3 y `python3-venv`.
2. Crea el entorno virtual aislado en `.venv`.
3. Instala los paquetes requeridos (`numpy`, `matplotlib`, `PyYAML`, `tqdm`, `pytest`, `scipy`).
4. Ejecuta los 33 tests automáticos (`pytest`) para garantizar que la física y la geometría funcionan al 100%.

---

## 3. Instalación Manual Paso a Paso (Alternativa)

Si prefieres realizar la configuración manualmente:

```bash
# 1. Crear el entorno virtual
python3 -m venv .venv

# 2. Activar el entorno virtual
source .venv/bin/activate

# 3. Actualizar pip e instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verificar que todo está en orden
python3 -m pytest -q
```

---

## 4. Ejecución de la Demostración

### Opción A: Demostración Guiada en un Solo Comando
```bash
./run_demo.sh
```
Este script ejecutará:
- Validación de 33 tests unitarios y físicos.
- Simulación cósmica completa con 5,000 eventos.
- Inspección estadística interactiva con `analyze_run.py`.
- Barrido sistemático de separación entre barras (*pitch scan*).

### Opción B: Comandos Individuales en Terminal

1. **Simulación estándar (Flujo Cósmico):**
   ```bash
   python3 -m muontoy run --config configs/default.yaml --events 5000 --out results/default
   ```

2. **Simulación de haz vertical de calibración (4 GeV):**
   ```bash
   python3 -m muontoy run --config configs/beam.yaml --out results/beam
   ```

3. **Simulación de detector con geometría de baldosas (tiles 3x3):**
   ```bash
   python3 -m muontoy run --config configs/tiles.yaml --out results/tiles
   ```

4. **Análisis estadístico e inspección de salidas:**
   ```bash
   python3 scripts/analyze_run.py --dir results/default
   ```

5. **Barrido de parámetros de diseño (Scan):**
   ```bash
   python3 -m muontoy scan --config configs/default.yaml --param pitch_cm --values "5.0, 5.2, 5.5, 6.0" --events 2000 --out results/scan_pitch
   ```

---

## 5. Visualización de Gráficas

Las gráficas generadas en formato PNG se guardan en la subcarpeta `plots/` de cada corrida (ejemplo: `results/default/plots/`).

En Ubuntu Desktop puedes visualizarlas directamente con el visor de imágenes del sistema:
```bash
eog results/default/plots/geometry_3d.png &
```
O abrir la carpeta en el explorador de archivos:
```bash
xdg-open results/default/plots/
```
