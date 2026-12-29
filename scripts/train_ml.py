"""Script de entrenamiento y evaluación multi-geometría para supresión de fondo volcánico."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from muontoy.ml import train_and_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena MuonResidualDNN (PyTorch CUDA), GBDT y cortes clásicos.")
    parser.add_argument("--dataset", default="datasets/volcano_ml_multigeom_60k", help="Carpeta o archivo dataset.npz.")
    parser.add_argument("--out", default="models", help="Carpeta de salida para checkpoint y reporte JSON.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Dispositivo PyTorch.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", action="store_true", help="Ejecutar validación cruzada estratificada (3 folds).")
    parser.add_argument("--logo", action="store_true", help="Ejecutar validación Leave-One-Geometry-Out.")
    args = parser.parse_args()

    out = train_and_benchmark(
        args.dataset,
        output_dir=args.out,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        run_cv=bool(args.cv),
        run_logo=bool(args.logo),
    )
    rep = out["report"]
    print()
    gpu_name = rep.get("cuda_device_name") or "N/A"
    print(f"Dispositivo PyTorch: {rep['device_used']} (CUDA: {rep['cuda_available']}, GPU: {gpu_name})")
    print(f"PyTorch: {rep['torch_version']} · Tiempo total: {rep.get('training_seconds', 0):.2f} s · VRAM pico: {rep.get('cuda_peak_memory_mb', 0):.1f} MB")
    print(f"Dataset test: {rep['dataset_summary']['n_test']} eventos · Geometrías: {rep.get('trained_geometries', [])}")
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

    per_g = rep.get("per_geometry_metrics", {})
    if per_g:
        print("\nDesglose por geometría (ROC-AUC / Rech@95%):")
        print(f"{'Geometría':<18} {'DNN AUC':>9} {'GBDT AUC':>9} {'Cls AUC':>9} {'DNN R@95':>10}")
        print("-" * 60)
        for gname, gm in per_g.items():
            d = gm.get("residual_dnn", {})
            g = gm.get("gbdt", {})
            c = gm.get("classical_cuts", {})
            print(
                f"{gname:<18} {d.get('roc_auc', 0):>9.4f} {g.get('roc_auc', 0):>9.4f} "
                f"{c.get('roc_auc', 0):>9.4f} {d.get('bkg_rej_at_95_eff', 0):>9.2%}"
            )

    cv = rep.get("cv_summary")
    if cv:
        print(f"\nValidación cruzada ({cv['n_folds']}-fold): AUC = {cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}, F1 = {cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}")

    logo = rep.get("logo_generalization", {})
    if logo:
        print("\nGeneralización Leave-One-Geometry-Out (forma nunca vista):")
        for gname, lm in logo.items():
            print(f"  {gname:<18} AUC={lm['roc_auc']:.4f}  F1={lm['f1']:.4f}  Rech@95%={lm['bkg_rej_at_95_eff']:.2%}")

    print(f"\nCheckpoint guardado en: {out['checkpoint_path']}")
    print(f"Reporte guardado en:    {out['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
