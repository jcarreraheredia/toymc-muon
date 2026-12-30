# Guía de despliegue en Streamlit Community Cloud (MuonToy v2.0)

**Demo en vivo:** [https://toymc-muon.streamlit.app/](https://toymc-muon.streamlit.app/) (rama `main`, modo público de solo lectura activo)

Esta guía documenta la puesta en marcha pública y gratuita de **MuonToy** (`jcarreraheredia/toymc-muon`) en [Streamlit Community Cloud](https://share.streamlit.io/) sin necesidad de instalar nada localmente.

---

## 1. Pasos exactos en `share.streamlit.io`

1. Ingresa a [https://share.streamlit.io/](https://share.streamlit.io/) e inicia sesión con tu cuenta de **GitHub**.
2. Pulsa **Create app** y completa los campos principales:
   - **Repository:** `jcarreraheredia/toymc-muon`
   - **Branch:** `main` (o `volcano-ml`, sincronizadas; usa `simple-geometry` si deseas un despliegue ultraligero sin PyTorch).
   - **Main file path:** `app.py`
   - **App URL (opcional):** `muontoy-cotopaxi` (u otro subdominio libre).
3. Abre **Advanced settings** antes de pulsar **Deploy!**:
   - **Python version:** selecciona **`3.12`**.
     > **Importante:** Streamlit Community Cloud ignora archivos `runtime.txt` y `.python-version`. La versión de Python debe elegirse obligatoriamente en este menú desplegable.
   - **Secrets:** agrega:
     ```toml
     MUONTOY_PUBLIC_MODE = "1"
     ```
4. Pulsa **Deploy!** y espera entre 2 y 4 minutos mientras se instalan las dependencias desde `requirements.txt` (que ya incluye PyTorch **CPU-only**).

---

## 2. Configuraciones ya integradas en el repositorio

- **`requirements.txt` con rueda PyTorch CPU-only:** la primera línea declara `--extra-index-url https://download.pytorch.org/whl/cpu` para evitar que `pip` descargue la rueda CUDA completa (>2.5 GB), previniendo errores de memoria (OOM) y tiempos muertos en la nube.
- **`.streamlit/config.toml` compatible con nube y local:**
  - Sin puerto fijo (`port` gestionado automáticamente por el contenedor en la nube; `8501` por defecto en local).
  - Sin `headless = true` (así `iniciar_app.bat` sigue abriendo el navegador automáticamente en Windows).
  - `maxUploadSize = 15` MB, `enableXsrfProtection = true` y `gatherUsageStats = false`.
- **Modo público seguro (`PUBLIC_MODE`):** se activa automáticamente cuando `MUONTOY_PUBLIC_MODE = "1"` o cuando existe `/mount/src`:
  - Deshabilita escritura en `results/` en disco compartido (mantiene todas las descargas directas CSV/JSON/NPZ).
  - Acota cargas computacionales por visitante: `3,000` muones en el slider principal, `2,000` eventos/punto en barridos, `600` eventos/geometría en el comparador de costos y `150` eventos en el estrés personalizado ML.
- **Caché ligera con `@st.cache_data`:** la simulación inicial de demostración (`300` eventos) y los JSON de reportes ML (`ml_evaluation_report.json` y `ml_robustness_report.json`) se cachean para reducir consumo de CPU/RAM en arranques fríos.

---

## 3. Presupuesto real de almacenamiento y memoria

| Recurso | Tamaño / límite | Estado |
| --- | ---: | --- |
| Repositorio rastreado en Git (total) | `6.1 MB` | Adecuado |
| Checkpoint `models/muon_dnn_volcano.pt` | `88.6 KB` | `weights_only=True` |
| Artefacto edge `models/muon_dnn_volcano.pt2` | `175.2 KB` | `torch.export` CPU/CUDA |
| Subida de modelos volcánicos externos | `15 MB` máx. | Validado en app + TOML |
| Rueda PyTorch | CPU-only (`whl/cpu`) | Evita rueda CUDA >2.5 GB |

---

## 4. Alternativa ultraligera sin PyTorch

Si solo necesitas mostrar las 6 geometrías de centelladores (sin volcán ML ni `torch`), despliega la rama **`simple-geometry`** en una segunda app desde `share.streamlit.io`: carga más rápido y consume aún menos memoria RAM.

---

## 5. Solución de problemas frecuentes

- **Error `OOM` o despliegue lento:** verifica que la app apunte a `main` actualizado (con `--extra-index-url https://download.pytorch.org/whl/cpu` en la línea 1 de `requirements.txt`).
- **Incompatibilidad de paquetes con Python 3.13:** borra y vuelve a crear la app seleccionando **Python 3.12** en *Advanced settings*.
- **Cambios en reportes JSON no visibles:** usa el menú de Streamlit **Clear cache** -> **Rerun** (los helpers de JSON también invalidan caché por `st_mtime_ns`).
- **Seguridad al cargar artefactos:** `models/muon_dnn_volcano.pt` usa `weights_only=True`, los `.npz/.npy` usan `allow_pickle=False` y `tests/test_cloud_readiness.py` verifica que la inferencia CPU funcione sin CUDA.
