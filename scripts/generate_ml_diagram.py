"""Genera el diagrama arquitectónico en alta resolución (300 DPI) de MuonResidualDNN.

Lee las métricas reales desde `models/ml_evaluation_report.json` para etiquetar
número de parámetros, dispositivo (CUDA/CPU), geometrías y desempeño en test.
Salida: `docs/arquitectura_ml_muontoy.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    facecolor: str,
    edgecolor: str,
    title_color: str = "#FFFFFF",
    header_h: float = 0.62,
    header_color: str | None = None,
    fontsize_title: float = 9.0,
    fontsize_body: float = 7.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(box)

    hc = header_color or edgecolor
    hdr = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        linewidth=0.0,
        facecolor=hc,
        zorder=3,
    )
    ax.add_patch(hdr)
    # Tapa recta inferior del encabezado
    ax.add_patch(plt.Rectangle((x - 0.055, y + h - header_h - 0.05), w + 0.11, 0.18, facecolor=hc, edgecolor="none", zorder=3))

    ax.text(
        x + w / 2.0,
        y + h - header_h / 2.0 + 0.02,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )

    body_top = y + h - header_h - 0.18
    body_bot = y + 0.14
    n = max(len(lines), 1)
    step = (body_top - body_bot) / n
    for i, line in enumerate(lines):
        yy = body_top - (i + 0.5) * step
        ax.text(
            x + w / 2.0,
            yy,
            line,
            ha="center",
            va="center",
            fontsize=fontsize_body,
            color="#1E293B",
            zorder=4,
        )


def _draw_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = "#334155", lw: float = 1.8) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=color,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(arr)


def generate_diagram(
    report_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    rep_file = report_path or (ROOT / "models" / "ml_evaluation_report.json")
    out_file = output_path or (ROOT / "docs" / "arquitectura_ml_muontoy.png")

    report: dict = {}
    if rep_file.exists():
        report = json.loads(rep_file.read_text(encoding="utf-8"))

    spec = report.get("architecture_spec", {})
    dnn = report.get("models", {}).get("residual_dnn", {})
    gbdt = report.get("models", {}).get("gbdt", {})
    cls = report.get("models", {}).get("classical_cuts", {})

    total_params = spec.get("total_params", 17_985)
    t_cal = spec.get("temperature", dnn.get("temperature", 1.0))
    thr = spec.get("threshold", dnn.get("threshold", 0.5))
    dev_used = str(report.get("device_used", "cpu")).upper()
    gpu_name = report.get("cuda_device_name") or "CPU"
    geoms = report.get("trained_geometries", ["bars", "triangular_bars", "tubes", "pyramids", "hexagons", "tiles"])
    n_train = report.get("dataset_summary", {}).get("n_train", 0)
    n_test = report.get("dataset_summary", {}).get("n_test", 0)

    fig, ax = plt.subplots(figsize=(16.5, 7.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, 18.0)
    ax.set_ylim(0.0, 7.6)
    ax.axis("off")

    # Título principal
    ax.text(
        9.0,
        7.12,
        "Arquitectura del Clasificador MuonResidualDNN (PyTorch) — Supresión de Fondo en Muografía Volcánica",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        9.0,
        6.68,
        "Flujo completo desde 16 observables físicos (+4 invariantes geométricos = 20D) hasta P(muón) ∈ [0, 1] · Galgóczi et al. (2024)",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#475569",
    )

    y_mid = 3.55
    box_h = 3.25
    y0 = y_mid - box_h / 2.0

    # Etapa 1: 16 Entradas agrupadas
    in_dim = int(spec.get("input_dim", 20))
    _draw_box(
        ax, 0.35, y0, 2.25, box_h,
        f"1. Entrada ({in_dim} features)",
        [
            "Geometría / Plomo (4):",
            "chi2_3d, chi2_xz, chi2_yz, kink",
            "Topología / Calorim. (9):",
            "layers, span, mult, edep, pe",
            "ToF / Ángulo (3):",
            "tof_ns, tof_sig, theta_reco",
            "Invariantes (+4) -> 20D:",
            "pe/lay, edep/lay, Δmult, pe/E",
        ],
        facecolor="#EFF6FF", edgecolor="#1D4ED8", fontsize_body=6.8,
    )

    # Etapa 2: Normalización Z-score
    _draw_box(
        ax, 3.05, y0 + 0.55, 1.80, 2.15,
        "2. Z-Score",
        [
            "x_norm = (x - μ) / σ",
            "Ajustado SOLO",
            "en conjunto train",
            "(sin fuga de datos)",
            f"Dimensión: {in_dim}",
        ],
        facecolor="#F0FDFA", edgecolor="#0F766E",
    )

    # Etapa 3: Proyección inicial
    _draw_box(
        ax, 5.30, y0 + 0.45, 2.05, 2.35,
        "3. Proyección",
        [
            f"Linear({in_dim} → 64)",
            "BatchNorm1d(64)",
            "Activación: SiLU",
            "f(u) = u · σ(u)",
            "Dimensión: 64",
        ],
        facecolor="#EEF2FF", edgecolor="#4338CA",
    )

    # Etapa 4: Bloque Residual 1
    _draw_box(
        ax, 7.80, y0, 2.20, box_h,
        "4. Bloque Res. 1",
        [
            "Linear(64 → 64)",
            "BatchNorm1d(64)",
            "SiLU + Dropout(0.15)",
            "Linear(64 → 64)",
            "BatchNorm1d(64)",
            "Salida: SiLU(h + F1(h))",
        ],
        facecolor="#F5F3FF", edgecolor="#6D28D9",
    )

    # Etapa 5: Bloque Residual 2
    _draw_box(
        ax, 10.45, y0, 2.20, box_h,
        "5. Bloque Res. 2",
        [
            "Linear(64 → 64)",
            "BatchNorm1d(64)",
            "SiLU + Dropout(0.15)",
            "Linear(64 → 64)",
            "BatchNorm1d(64)",
            "Salida: SiLU(h + F2(h))",
        ],
        facecolor="#F5F3FF", edgecolor="#6D28D9",
    )

    # Etapa 6: Cabeza y calibración por temperatura
    _draw_box(
        ax, 13.10, y0 + 0.45, 2.05, 2.35,
        "6. Logit y Calibración",
        [
            "Linear(64 → 1)",
            "Logit crudo: z",
            f"Temperatura: T = {t_cal:.2f}",
            "P(μ) = σ(z / T)",
            "Ajustado en val (NLL)",
        ],
        facecolor="#FFFBEB", edgecolor="#B45309",
    )

    # Etapa 7: Decisión final
    _draw_box(
        ax, 15.60, y0 + 0.45, 2.05, 2.35,
        "7. Clasificación",
        [
            f"Umbral: P ≥ {thr:.2f}",
            "P ≥ umbral → Señal",
            "(muón volcánico)",
            "P < umbral → Fondo",
            "(4 subtipos filtrados)",
        ],
        facecolor="#F0FDF4", edgecolor="#15803D",
    )

    # Flechas principales horizontales
    _draw_arrow(ax, 2.66, y_mid, 2.98, y_mid)
    _draw_arrow(ax, 4.91, y_mid, 5.23, y_mid)
    _draw_arrow(ax, 7.41, y_mid, 7.73, y_mid)
    _draw_arrow(ax, 10.06, y_mid, 10.38, y_mid)
    _draw_arrow(ax, 12.71, y_mid, 13.03, y_mid)
    _draw_arrow(ax, 15.21, y_mid, 15.53, y_mid)

    # Conexiones skip (residuales) curvas superiores
    for x_start, x_end, label in [
        (7.72, 10.08, "Conexión Skip (+h)"),
        (10.37, 12.73, "Conexión Skip (+h)"),
    ]:
        arc = FancyArrowPatch(
            (x_start, y0 + box_h + 0.08),
            (x_end, y0 + box_h + 0.08),
            connectionstyle="arc3,rad=-0.28",
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color="#9333EA",
            linewidth=2.0,
            linestyle="--",
            zorder=5,
        )
        ax.add_patch(arc)
        ax.text(
            0.5 * (x_start + x_end),
            y0 + box_h + 0.66,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#7E22CE",
        )

    # Banner inferior con métricas reales y configuración de entrenamiento
    banner = FancyBboxPatch(
        (0.35, 0.35),
        17.30,
        1.15,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        linewidth=1.2,
        edgecolor="#CBD5E1",
        facecolor="#E2E8F0",
        zorder=2,
    )
    ax.add_patch(banner)

    line1 = (
        f"Parámetros entrenables: {total_params:,}  |  Loss: BCEWithLogitsLoss  |  "
        f"Optimizador: AdamW + CosineAnnealingLR + Early Stopping  |  Dispositivo: {dev_used} ({gpu_name})"
    )
    ens = report.get("models", {}).get("ensemble_dnn_gbdt", {})
    if dnn:
        ens_txt = f"  |  Ens. AUC = {ens.get('roc_auc', 0):.4f}" if ens else ""
        line2 = (
            f"Geometrías ({len(geoms)}): {', '.join(geoms)}  |  Train/Test: {n_train:,}/{n_test:,}  |  "
            f"DNN AUC = {dnn.get('roc_auc', 0):.4f} · ECE = {dnn.get('ece', 0):.4f} · Rech@95% = {100*dnn.get('bkg_rej_at_95_eff', 0):.1f}%{ens_txt}  |  "
            f"GBDT = {gbdt.get('roc_auc', 0):.4f}  |  Clásicos = {cls.get('roc_auc', 0):.4f}"
        )
    else:
        line2 = f"Geometrías ({len(geoms)}): {', '.join(geoms)}  |  Ejecuta scripts/train_ml.py para poblar métricas reales."

    ax.text(9.0, 1.12, line1, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(9.0, 0.70, line2, ha="center", va="center", fontsize=7.6, color="#334155", zorder=4)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    saved = generate_diagram()
    print(f"Diagrama guardado en: {saved}")
