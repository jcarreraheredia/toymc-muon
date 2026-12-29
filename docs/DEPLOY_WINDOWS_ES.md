# Guía de despliegue en Windows y en la nube (MuonToy Web v2.0)

Esta aplicación web de **MuonToy** está construida con **Streamlit + Plotly** (`streamlit>=1.50,<2.0`) e integra las capacidades completas de la versión **v2.0** (ramas `main` y `volcano-ml` sincronizadas): **Modo Libro (Guiado)** de 5 capítulos, **Modo Laboratorio (Libre)** con 6 geometrías de centelladores, blindaje multi-placa de plomo, volcán 3D heterogéneo con cargador multi-formato (`.asc`, `.csv`, `.xyz`, `.npz`, `.npy`, `.tif/.tiff`, `.obj`, `.stl`), y el panel **Evaluación ML (PyTorch)** con visualizador animado capa por capa y validación cruzada / Leave-One-Geometry-Out.

---

## Opción 1: Uso local con doble clic en Windows (la más sencilla)

1. **Primera vez (instalar dependencias):** haz doble clic en [`instalar_windows.bat`](../instalar_windows.bat).
   - Creará un entorno virtual aislado en `.venv` (sin afectar otros proyectos).
   - Instalará automáticamente todo lo listado en `requirements.txt`.
   - Para habilitar aceleración **CUDA** en GPU NVIDIA (ej. GTX 1650), instala PyTorch con el índice CUDA correspondiente dentro de `.venv`:
     ```powershell
     .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
     ```
2. **Cada vez que quieras abrir la app:** haz doble clic en [`iniciar_app.bat`](../iniciar_app.bat).
   - Por seguridad, `iniciar_app.bat` enlaza el servidor únicamente a `127.0.0.1` (`http://localhost:8501`), evitando exponer el puerto en redes Wi-Fi públicas.
   - Para cerrarla, basta con cerrar la ventana negra de consola.

---

## Opción 2: Compartir en la red local del laboratorio

Para que otros computadores o tablets conectados al mismo Wi-Fi / LAN privado abran la app:

```powershell
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Luego averigua la IP local de tu PC con `ipconfig` (campo *Dirección IPv4*, por ejemplo `192.168.1.25`) y abre desde otro equipo:

```text
http://192.168.1.25:8501
```

Si compartes la app con terceros en red, activa el modo público para deshabilitar la escritura compartida en `results/` (se mantienen los botones de descarga directa al navegador):

```powershell
$env:MUONTOY_PUBLIC_MODE = "1"
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

---

## Opción 3: Despliegue gratuito en la nube (Streamlit Community Cloud)

1. Entra a [https://share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub.
2. Haz clic en **Create app**, elige:
   - Repositorio: `jcarreraheredia/toymc-muon`
   - Rama: `main` (o `volcano-ml`, sincronizadas) — o `simple-geometry` si prefieres un despliegue ultraligero sin PyTorch.
   - Archivo principal: `app.py`
3. En **Advanced settings**:
   - Selecciona **Python 3.12** (mejor compatibilidad con ruedas CPU de PyTorch).
   - Añade la variable de entorno:
     ```toml
     MUONTOY_PUBLIC_MODE = "1"
     ```
4. **Nota sobre PyTorch en Streamlit Cloud:** en Linux gratuito, `pip install torch` puede descargar la rueda CUDA completa (>2 GB). Si el contenedor se queda sin memoria durante la compilación:
   - Despliega la rama **`simple-geometry`** (cero PyTorch, carga en menos de 1 minuto), o
   - Usa un índice CPU explícito (`--extra-index-url https://download.pytorch.org/whl/cpu`) en el entorno de despliegue.
5. La plataforma detecta automáticamente `/mount/src` y `.streamlit/config.toml` (`maxUploadSize = 15` MB) y activa el modo seguro de solo lectura en disco.

---

## Opción 4: GitHub Codespaces (entorno completo en navegador)

Desde GitHub (`https://github.com/jcarreraheredia/toymc-muon`), pulsa **Code -> Codespaces -> Create codespace on main**, instala PyTorch CPU y ejecuta:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
MUONTOY_PUBLIC_MODE=1 python -m streamlit run app.py
```

Codespaces reenvía automáticamente el puerto `8501` a una URL HTTPS privada en tu navegador.

---

## Medidas de seguridad y robustez incluidas (v2.0)

- **Deserialización segura:** el checkpoint `models/muon_dnn_volcano.pt` se carga estrictamente con `torch.load(..., weights_only=True)` y todos los arreglos `.npz`/`.npy` con `allow_pickle=False`.
- **Protección de archivos subidos:** límite de `15 MB` (`maxUploadSize = 15`), borrado inmediato de archivos temporales en bloque `try/finally`, tope de celdas DEM (`4M`), vóxeles (`16.7M`), triángulos (`50k`), puntos CSV (`500k`) y protección contra *decompression bombs* en Pillow.
- **Protección de interfaz:** escape HTML en etiquetas dinámicas, validación numérica y tope de `15` puntos en barridos, historial de sesión acotado a `10` corridas y modo público de solo lectura (`MUONTOY_PUBLIC_MODE=1`).
- **Enlace local seguro:** `iniciar_app.bat` escucha solo en `127.0.0.1` por defecto.
- **CI con privilegios mínimos:** `.github/workflows/ci.yml` declara `permissions: contents: read`.

---

## Solución de problemas frecuentes

- **El puerto 8501 ya está en uso:** ejecuta `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502`.
- **Error `ImportError` tras actualizar de rama:** cierra completamente la ventana negra anterior de Streamlit y vuelve a abrir `iniciar_app.bat` para limpiar módulos en caché.
- **Tarda unos segundos al abrir:** la primera carga ejecuta automáticamente una simulación de demostración de 300 eventos para mostrar el telescopio 3D y las gráficas al instante.
