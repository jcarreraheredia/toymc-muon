"""Pipeline reproducible de un solo comando para muontoy (rama volcano-ml).

Pasos:
1. Muestra hardware, versión de Python, PyTorch y estado CUDA.
2. Genera el dataset unificado de 6 geometrías (por defecto 60,000 eventos).
3. Entrena y evalúa PyTorch Residual DNN + GBDT + cortes clásicos (con CV y LOGO).
4. Regenera el diagrama arquitectónico HD `docs/arquitectura_ml_muontoy.png`.
5. Ejecuta `pytest -q` (opcional con --skip-tests).
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from muontoy.dataset import generate_multigeometry_dataset
from muontoy.ml import train_and_benchmark
from scripts.generate_ml_diagram import generate_diagram


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce el dataset 6-geometrías, entrenamiento ML y diagrama HD.")
    parser.add_argument("--events-per-geometry", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dataset-out", default="datasets/volcano_ml_multigeom_60k")
    parser.add_argument("--models-out", default="models")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    print("=== Entorno de reproducción muontoy (volcano-ml) ===")
    print(f"Python:   {platform.python_version()} ({platform.platform()})")
    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA:     {torch.cuda.is_available()} (GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'})")
    print(f"Semilla:  {args.seed}")

    ds_dir = ROOT / args.dataset_out
    models_dir = ROOT / args.models_out

    print(f"\n[1/4] Generando dataset unificado ({args.events_per_geometry} x 6 geometrías) en {ds_dir}...")
    generate_multigeometry_dataset(
        n_events_per_geometry=args.events_per_geometry,
        seed=args.seed,
        output_dir=ds_dir,
        show_progress=True,
    )

    print(f"\n[2/4] Entrenando Residual DNN, GBDT y cortes clásicos (CV + LOGO) en {models_dir}...")
    out = train_and_benchmark(
        ds_dir,
        output_dir=models_dir,
        device=args.device,
        seed=args.seed,
        run_cv=True,
        run_logo=True,
    )
    dnn = out["report"]["models"]["residual_dnn"]
    print(f"      Listo ({out['report']['device_used']}): ROC-AUC={dnn['roc_auc']:.4f}, Rech@95%={dnn['bkg_rej_at_95_eff']:.2%}")

    print("\n[3/4] Regenerando diagrama arquitectónico HD...")
    diag_path = generate_diagram(
        report_path=models_dir / "ml_evaluation_report.json",
        output_path=ROOT / "docs" / "arquitectura_ml_muontoy.png",
    )
    print(f"      Guardado en: {diag_path}")

    if not args.skip_tests:
        print("\n[4/4] Ejecutando suite pytest...")
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=str(ROOT))
        if rc != 0:
            return rc

    print("\nReproducción completa exitosa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
