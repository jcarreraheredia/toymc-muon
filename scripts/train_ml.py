"""Script de entrenamiento y evaluación de modelos ML para supresión de fondo volcánico."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muontoy.ml import train_and_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena MuonResidualDNN (PyTorch), GBDT y cortes clásicos.")
    parser.add_argument("--dataset", default="datasets/volcano_ml_45k", help="Carpeta o archivo dataset.npz.")
    parser.add_argument("--out", default="models", help="Carpeta de salida para checkpoint y reporte JSON.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Dispositivo PyTorch.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = train_and_benchmark(
        args.dataset,
        output_dir=args.out,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    rep = out["report"]
    print()
    print(f"Dispositivo PyTorch: {rep['device_used']} (CUDA disponible: {rep['cuda_available']})")
    print(f"Dataset test:        {rep['dataset_summary']['n_test']} eventos")
    print("-" * 78)
    print(f"{'Modelo':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'Brier':>8} {'Rech@95%':>10}")
    print("-" * 78)
    for key, label in [
        ("residual_dnn", "PyTorch Residual DNN"),
        ("gbdt", "GBDT (Sklearn)"),
        ("classical_cuts", "Cortes clásicos"),
    ]:
        m = rep["models"][key]
        print(
            f"{label:<22} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} {m['f1']:>8.4f} "
            f"{m['brier']:>8.4f} {m['bkg_rej_at_95_eff']:>9.2%}"
        )
    print("-" * 78)
    print(f"Checkpoint guardado en: {out['checkpoint_path']}")
    print(f"Reporte guardado en:    {out['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
