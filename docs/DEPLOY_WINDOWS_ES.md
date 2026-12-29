# Guía rápida de despliegue en Windows (MuonToy Web)

Esta aplicación web de **MuonToy** está construida con **Streamlit + Plotly** (`streamlit>=1.50`) e incluye dos modos: **Modo Libro (Guiado)** de 5 capítulos interactivos y **Modo Laboratorio (Libre)** con vista limpia, visor 3D multi-traza, historial de sesión y Planificador Volcánico en sub-pestañas de ancho completo.

---

## Opción 1: Uso local con doble clic (la más sencilla)

1. **Primera vez (instalar dependencias):** haz doble clic en [`instalar_windows.bat`](../instalar_windows.bat).
   - Creará un entorno virtual aislado en `.venv` (sin afectar otros proyectos).
   - Instalará automáticamente todo lo listado en `requirements.txt`.
2. **Cada vez que quieras abrir la app:** haz doble clic en [`iniciar_app.bat`](../iniciar_app.bat).
   - Se abrirá automáticamente tu navegador en `http://localhost:8501`.
   - Para cerrarla, basta con cerrar la ventana negra de consola.

> **Nota:** Si ya tienes `streamlit`, `plotly`, `torch` y demás paquetes instalados globalmente en tu Python, `iniciar_app.bat` funcionará directamente sin necesidad de correr `instalar_windows.bat`.

---

## Opción 2: Compartir en la red local del laboratorio

Para que otros computadores o tablets conectados al mismo Wi-Fi / LAN abran la app:

```powershell
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Luego averigua la IP local de tu PC con `ipconfig` (campo *Dirección IPv4*, por ejemplo `192.168.1.25`) y abre desde otro equipo:

```text
http://192.168.1.25:8501
```

---

## Opción 3: Despliegue gratuito en la nube (Streamlit Community Cloud)

Si quieres compartir un enlace público con tu equipo o asesores sin dejar tu PC encendido:

1. Inicializa un repositorio Git y súbelo a GitHub (verificando que `results/` siga ignorado en `.gitignore`).
2. Entra a [https://share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub.
3. Haz clic en **New app**, elige tu repositorio, rama principal y archivo:
   ```text
   app.py
   ```
4. Pulsa **Deploy**. Streamlit leerá automáticamente `requirements.txt` y `.streamlit/config.toml` y publicará la app en una URL `https://<tu-app>.streamlit.app`.

---

## Solución de problemas frecuentes

- **El puerto 8501 ya está en uso:** ejecuta `python -m streamlit run app.py --server.port 8502`.
- **Advertencia de Windows Firewall en red local:** permite el acceso en *Redes privadas* si vas a usar la Opción 2.
- **Tarda unos segundos al abrir:** la primera carga ejecuta automáticamente una simulación de demostración de 300 eventos para que veas el telescopio 3D y las gráficas al instante.
