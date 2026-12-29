"""Módulo de Machine Learning / Deep Learning para supresión de fondo en muografía volcánica.

Inspirado en Galgóczi et al. (2024, ML: Science and Technology 5, 035032) y
Lundberg & Lee (2017, SHAP):
- Arquitectura principal: `MuonResidualDNN` en PyTorch (MLP residual + BatchNorm + SiLU),
  preparada para CUDA (`resolve_device("auto")`, `pin_memory`, `non_blocking`), con
  calibración por temperatura en el conjunto de validación.
- Benchmarks sobre el mismo split estratificado: `HistGradientBoostingClassifier` (GBDT)
  y cortes físicos clásicos (`chi2_3d`, capas activas, `ToF`, `kink_angle_deg`).
- Interpretabilidad: caída de ROC-AUC por permutación y gradientes integrados en PyTorch.
- Retrocompatibilidad: conserva `MuonDeepClassifier(input_dim=7)` y la ruta legada si no
  existe un checkpoint entrenado en disco.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .features import FEATURE_NAMES, SUBTYPE_NAMES, extract_event_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "muon_dnn_volcano.pt"


def resolve_device(device: str = "auto") -> torch.device:
    """Selecciona dispositivo PyTorch priorizando CUDA cuando esté disponible."""
    req = str(device or "auto").lower().strip()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        warnings.warn(
            "Se solicitó CUDA pero esta compilación de PyTorch no tiene soporte GPU activo; "
            "se usará CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")
    return torch.device("cpu")


class MuonDeepClassifier(nn.Module):
    """Red Neuronal Profunda legada (7 features) para compatibilidad hacia atrás."""

    def __init__(self, input_dim: int = 7):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResidualMLPBlock(nn.Module):
    """Bloque residual tabular: Layer -> BatchNorm -> SiLU -> Dropout -> Layer -> BatchNorm + Skip."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class MuonResidualDNN(nn.Module):
    """Red neuronal residual en PyTorch que devuelve logits para BCEWithLogitsLoss."""

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def calibrate_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Encuentra el escalar de temperatura `T > 0` que minimiza NLL en validación."""
    z = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)

    def nll(temp: float) -> float:
        p = np.clip(_sigmoid_np(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # Búsqueda robusta en escala logarítmica (sin inestabilidad numérica)
    grid_coarse = np.logspace(-1.0, 1.0, 81)
    best_t = float(grid_coarse[int(np.argmin([nll(t) for t in grid_coarse]))])
    grid_fine = np.linspace(max(best_t * 0.7, 0.05), min(best_t * 1.4, 20.0), 81)
    best_t = float(grid_fine[int(np.argmin([nll(t) for t in grid_fine]))])
    return best_t


def _find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        pred = (probs >= thr).astype(int)
        score = float(f1_score(y_true, pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def _tune_classical_cuts(
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> dict[str, float]:
    """Ajusta cortes físicos clásicos (`chi2_3d`, `n_fired_layers`, `tof_signed_ns`, `kink_angle_deg`)."""
    from sklearn.metrics import f1_score

    idx = {name: i for i, name in enumerate(feature_names)}
    chi2 = X_val[:, idx["chi2_3d"]]
    n_lay = X_val[:, idx["n_fired_layers"]]
    tof = X_val[:, idx["tof_signed_ns"]]
    kink = X_val[:, idx["kink_angle_deg"]]

    best_f1 = -1.0
    best_params = {"max_chi2": 8.0, "min_layers": 3.0, "min_tof_ns": 0.0, "max_kink_deg": 18.0}
    for max_chi2 in (4.0, 6.0, 10.0, 15.0):
        for min_layers in (3.0, 4.0):
            for min_tof in (-0.2, 0.0, 0.3):
                for max_kink in (10.0, 15.0, 22.0, 35.0):
                    pred = (
                        (chi2 <= max_chi2)
                        & (n_lay >= min_layers)
                        & (tof >= min_tof)
                        & (kink <= max_kink)
                    ).astype(int)
                    score = float(f1_score(y_val, pred, zero_division=0))
                    if score > best_f1:
                        best_f1 = score
                        best_params = {
                            "max_chi2": float(max_chi2),
                            "min_layers": float(min_layers),
                            "min_tof_ns": float(min_tof),
                            "max_kink_deg": float(max_kink),
                        }
    return best_params


def evaluate_classical_cuts(
    X: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
    params: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evalúa cortes clásicos y produce `(score_continuo, decision_binaria)`."""
    p = params or {"max_chi2": 8.0, "min_layers": 3.0, "min_tof_ns": 0.0, "max_kink_deg": 18.0}
    idx = {name: i for i, name in enumerate(feature_names)}
    chi2 = X[:, idx["chi2_3d"]]
    n_lay = X[:, idx["n_fired_layers"]]
    tof = X[:, idx["tof_signed_ns"]]
    kink = X[:, idx["kink_angle_deg"]]

    passed = (
        (chi2 <= p["max_chi2"])
        & (n_lay >= p["min_layers"])
        & (tof >= p["min_tof_ns"])
        & (kink <= p["max_kink_deg"])
    )
    # Puntuación física continua suave en [0, 1] para construir curva ROC comparable
    s_chi2 = _sigmoid_np((p["max_chi2"] - chi2) / 3.0)
    s_lay = _sigmoid_np((n_lay - (p["min_layers"] - 0.5)) * 2.5)
    s_tof = _sigmoid_np((tof - p["min_tof_ns"]) * 1.6)
    s_kink = _sigmoid_np((p["max_kink_deg"] - kink) / 5.0)
    score = np.clip(0.25 * s_chi2 + 0.25 * s_lay + 0.30 * s_tof + 0.20 * s_kink, 0.0, 1.0)
    return score.astype(np.float32), passed.astype(np.int64)


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 12) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (probs >= b0) & (probs < b1 if b1 < 1.0 else probs <= b1)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += abs(acc - conf) * (float(np.sum(mask)) / n)
    return float(ece)


def _bkg_rejection_at_sig_eff(y_true: np.ndarray, scores: np.ndarray, target_eff: float) -> float:
    sig_scores = scores[y_true == 1]
    bkg_scores = scores[y_true == 0]
    if len(sig_scores) == 0 or len(bkg_scores) == 0:
        return 0.0
    thr = float(np.quantile(sig_scores, max(1.0 - target_eff, 0.0)))
    return float(np.mean(bkg_scores < thr))


def _evaluate_predictions(
    y_test: np.ndarray,
    subtype_test: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        roc_auc_score,
        roc_curve,
    )

    roc_auc = float(roc_auc_score(y_test, scores))
    pr_auc = float(average_precision_score(y_test, scores))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    brier = float(brier_score_loss(y_test, np.clip(scores, 0.0, 1.0)))
    ece = _compute_ece(y_test, np.clip(scores, 0.0, 1.0))
    cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()

    fpr, tpr, _ = roc_curve(y_test, scores)
    if len(fpr) > 120:
        sel = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr_c = [float(fpr[i]) for i in sel]
        tpr_c = [float(tpr[i]) for i in sel]
    else:
        fpr_c = [float(v) for v in fpr]
        tpr_c = [float(v) for v in tpr]

    subtype_rejection: dict[str, float] = {}
    for sid, sname in SUBTYPE_NAMES.items():
        if sid == 0:
            continue
        mask = subtype_test == sid
        if np.any(mask):
            subtype_rejection[sname] = float(np.mean(preds[mask] == 0))

    sig_mask = y_test == 1
    sig_eff = float(np.mean(preds[sig_mask] == 1)) if np.any(sig_mask) else 0.0
    bkg_mask = y_test == 0
    bkg_rej = float(np.mean(preds[bkg_mask] == 0)) if np.any(bkg_mask) else 0.0

    # Histograma compacto de P(muon) para la UI
    hist_bins = np.linspace(0.0, 1.0, 26)
    h_sig, _ = np.histogram(scores[sig_mask], bins=hist_bins)
    h_bkg, _ = np.histogram(scores[bkg_mask], bins=hist_bins)

    return {
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "brier": brier,
        "ece": ece,
        "signal_efficiency": sig_eff,
        "background_rejection": bkg_rej,
        "bkg_rej_at_95_eff": _bkg_rejection_at_sig_eff(y_test, scores, 0.95),
        "bkg_rej_at_98_eff": _bkg_rejection_at_sig_eff(y_test, scores, 0.98),
        "confusion_matrix": cm,
        "subtype_rejection": subtype_rejection,
        "roc_curve": {"fpr": fpr_c, "tpr": tpr_c},
        "score_hist": {
            "bin_edges": [float(v) for v in hist_bins],
            "signal_counts": [int(v) for v in h_sig],
            "background_counts": [int(v) for v in h_bkg],
        },
    }


def compute_feature_importance(
    model: MuonResidualDNN,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
    device: torch.device,
    temperature: float = 1.0,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Calcula importancia por permutación (caída ROC-AUC) e Integrated Gradients."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    X_norm = ((X_test - scaler_mean) / (scaler_std + 1e-6)).astype(np.float32)

    model.eval()
    with torch.no_grad():
        base_logits = model(torch.from_numpy(X_norm).to(device)).cpu().numpy()
    base_probs = _sigmoid_np(base_logits / max(temperature, 1e-3))
    base_auc = float(roc_auc_score(y_test, base_probs))

    perm_drop: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        X_perm = X_norm.copy()
        rng.shuffle(X_perm[:, j])
        with torch.no_grad():
            p_logits = model(torch.from_numpy(X_perm).to(device)).cpu().numpy()
        p_probs = _sigmoid_np(p_logits / max(temperature, 1e-3))
        perm_drop[name] = float(max(base_auc - float(roc_auc_score(y_test, p_probs)), 0.0))

    # Integrated Gradients (submuestra hasta 1024 eventos, baseline cero = media de train)
    n_sub = min(len(X_norm), 1024)
    sub_idx = rng.choice(len(X_norm), size=n_sub, replace=False)
    x_sub = torch.from_numpy(X_norm[sub_idx]).to(device)
    baseline = torch.zeros_like(x_sub)
    n_steps = 24
    total_grads = torch.zeros_like(x_sub)

    for alpha in np.linspace(1.0 / n_steps, 1.0, n_steps):
        x_step = (baseline + float(alpha) * (x_sub - baseline)).detach().requires_grad_(True)
        out = model(x_step).sum()
        out.backward()
        if x_step.grad is not None:
            total_grads += x_step.grad.detach()

    avg_grads = total_grads / float(n_steps)
    ig_attr = ((x_sub - baseline) * avg_grads).abs().mean(dim=0).cpu().numpy()
    ig_sum = float(np.sum(ig_attr)) or 1.0
    ig_dict = {name: float(ig_attr[j] / ig_sum) for j, name in enumerate(feature_names)}

    return {
        "permutation_auc_drop": perm_drop,
        "integrated_gradients_norm": ig_dict,
    }


def _load_dataset_bundle(dataset_dir_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(dataset_dir_or_dict, dict):
        return dataset_dir_or_dict
    p = Path(dataset_dir_or_dict)
    npz_path = p / "dataset.npz" if p.is_dir() else p
    data = np.load(npz_path, allow_pickle=True)
    meta_path = (p / "metadata.json") if p.is_dir() else p.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {
        "X_train": data["X_train"].astype(np.float32),
        "y_train": data["y_train"].astype(np.int64),
        "subtype_train": data["subtype_train"].astype(np.int64),
        "X_val": data["X_val"].astype(np.float32),
        "y_val": data["y_val"].astype(np.int64),
        "subtype_val": data["subtype_val"].astype(np.int64),
        "X_test": data["X_test"].astype(np.float32),
        "y_test": data["y_test"].astype(np.int64),
        "subtype_test": data["subtype_test"].astype(np.int64),
        "feature_names": [str(x) for x in data["feature_names"].tolist()] if "feature_names" in data.files else list(FEATURE_NAMES),
        "metadata": meta,
    }


def train_and_benchmark(
    dataset_dir_or_dict: str | Path | dict[str, Any],
    output_dir: str | Path = "models",
    device: str = "auto",
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    hidden_dim: int = 64,
    n_blocks: int = 2,
    dropout: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Entrena `MuonResidualDNN`, `HistGradientBoostingClassifier` y cortes clásicos."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    bundle = _load_dataset_bundle(dataset_dir_or_dict)
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    subtype_test = bundle["subtype_test"]
    feature_names = list(bundle["feature_names"])

    # Escalador Z-score ajustado ÚNICAMENTE sobre train (sin fuga de datos)
    scaler_mean = np.mean(X_train, axis=0).astype(np.float32)
    scaler_std = np.std(X_train, axis=0).astype(np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)

    X_tr_n = ((X_train - scaler_mean) / scaler_std).astype(np.float32)
    X_va_n = ((X_val - scaler_mean) / scaler_std).astype(np.float32)
    X_te_n = ((X_test - scaler_mean) / scaler_std).astype(np.float32)

    # 1. PyTorch Residual DNN (CUDA-ready)
    pin = dev.type == "cuda"
    train_ds = TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_train.astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, max(len(train_ds), 1)), shuffle=True, pin_memory=pin, drop_last=(len(train_ds) > batch_size))

    val_x_t = torch.from_numpy(X_va_n).to(dev, non_blocking=pin)
    val_y_t = torch.from_numpy(y_val.astype(np.float32)).to(dev, non_blocking=pin)
    test_x_t = torch.from_numpy(X_te_n).to(dev, non_blocking=pin)

    model = MuonResidualDNN(
        input_dim=len(feature_names),
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
    ).to(dev)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 8
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _epoch in range(epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for bx, by in train_loader:
            bx = bx.to(dev, non_blocking=pin)
            by = by.to(dev, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running += float(loss.item()) * len(by)
            n_seen += len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits_t = model(val_x_t)
            val_loss = float(criterion(val_logits_t, val_y_t).item())

        history["train_loss"].append(running / max(n_seen, 1))
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    with torch.no_grad():
        val_logits = model(val_x_t).cpu().numpy()
        test_logits = model(test_x_t).cpu().numpy()

    temperature = calibrate_temperature(val_logits, y_val)
    val_probs = _sigmoid_np(val_logits / temperature)
    dnn_thr = _find_best_f1_threshold(y_val, val_probs)
    test_probs_dnn = _sigmoid_np(test_logits / temperature)
    test_preds_dnn = (test_probs_dnn >= dnn_thr).astype(np.int64)
    dnn_metrics = _evaluate_predictions(y_test, subtype_test, test_probs_dnn, test_preds_dnn, dnn_thr)
    dnn_metrics["temperature"] = float(temperature)
    dnn_metrics["best_val_loss"] = float(best_val_loss)
    dnn_metrics["epochs_trained"] = len(history["train_loss"])

    importances = compute_feature_importance(
        model, X_test, y_test, scaler_mean, scaler_std, feature_names, dev, temperature=temperature, seed=seed
    )

    # 2. GBDT (HistGradientBoostingClassifier)
    gbdt = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.07,
        max_depth=6,
        random_state=seed,
    )
    gbdt.fit(X_train, y_train)
    val_probs_gbdt = gbdt.predict_proba(X_val)[:, 1]
    gbdt_thr = _find_best_f1_threshold(y_val, val_probs_gbdt)
    test_probs_gbdt = gbdt.predict_proba(X_test)[:, 1]
    test_preds_gbdt = (test_probs_gbdt >= gbdt_thr).astype(np.int64)
    gbdt_metrics = _evaluate_predictions(y_test, subtype_test, test_probs_gbdt, test_preds_gbdt, gbdt_thr)

    # 3. Cortes clásicos (sintonizados en validación)
    cut_params = _tune_classical_cuts(X_val, y_val, feature_names)
    test_scores_cls, test_preds_cls = evaluate_classical_cuts(X_test, feature_names, params=cut_params)
    cls_metrics = _evaluate_predictions(y_test, subtype_test, test_scores_cls, test_preds_cls, 0.5)
    cls_metrics["cut_params"] = cut_params

    report: dict[str, Any] = {
        "device_used": str(dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "seed": int(seed),
        "feature_names": feature_names,
        "dataset_summary": {
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "signal_fraction_test": float(np.mean(y_test)),
            "metadata": bundle.get("metadata", {}),
        },
        "models": {
            "residual_dnn": dnn_metrics,
            "gbdt": gbdt_metrics,
            "classical_cuts": cls_metrics,
        },
        "feature_importance": importances,
        "training_history": history,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "muon_dnn_volcano.pt"
    report_path = out_path / "ml_evaluation_report.json"

    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "input_dim": len(feature_names),
            "hidden_dim": hidden_dim,
            "n_blocks": n_blocks,
            "dropout": dropout,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "temperature": float(temperature),
            "threshold": float(dnn_thr),
            "feature_names": feature_names,
            "device_trained": str(dev),
            "roc_auc_test": float(dnn_metrics["roc_auc"]),
        },
        ckpt_path,
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"report": report, "checkpoint_path": str(ckpt_path), "report_path": str(report_path)}


class MLMuonFilter:
    """Clasificador de inferencia para discriminación de eventos en simulación.

    Si existe `models/muon_dnn_volcano.pt` (o `config["model_path"]`), carga la red
    residual entrenada con 16 features y temperatura calibrada; en caso contrario,
    emplea el clasificador legado de 7 features para retrocompatibilidad.
    """

    def __init__(self, config: dict[str, Any]):
        self.enabled = bool(config.get("enabled", True))
        self.threshold = float(config.get("threshold", 0.50))
        self.model_type = str(config.get("model_type", "deep_learning")).lower()
        self.device = resolve_device(str(config.get("device", "auto")))
        self.loaded_model_kind = "legacy"
        self.residual_model: MuonResidualDNN | None = None
        self.scaler_mean: np.ndarray | None = None
        self.scaler_std: np.ndarray | None = None
        self.temperature: float = 1.0
        self.trained_feature_names: tuple[str, ...] = FEATURE_NAMES

        # Intentar cargar checkpoint entrenado de PyTorch
        raw_path = config.get("model_path")
        candidate = Path(raw_path) if raw_path else DEFAULT_MODEL_PATH
        if candidate.exists():
            try:
                ckpt = torch.load(candidate, map_location=self.device, weights_only=False)
                net = MuonResidualDNN(
                    input_dim=int(ckpt["input_dim"]),
                    hidden_dim=int(ckpt["hidden_dim"]),
                    n_blocks=int(ckpt["n_blocks"]),
                    dropout=float(ckpt["dropout"]),
                ).to(self.device)
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                self.residual_model = net
                self.scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
                self.scaler_std = np.asarray(ckpt["scaler_std"], dtype=np.float32)
                self.temperature = float(ckpt.get("temperature", 1.0))
                if raw_path is None and "threshold" not in config:
                    self.threshold = float(ckpt.get("threshold", self.threshold))
                self.trained_feature_names = tuple(str(x) for x in ckpt.get("feature_names", FEATURE_NAMES))
                self.loaded_model_kind = "residual_dnn"
            except Exception as exc:
                warnings.warn(f"No se pudo cargar checkpoint ML {candidate}: {exc}. Usando ruta legada.", RuntimeWarning)

        # Ruta legada (7 features) siempre disponible para retrocompatibilidad
        self.feature_means = np.array([2.5, 3.8, 8.0, 0.05, 1.8, 15.0, 1.5], dtype=np.float32)
        self.feature_stds = np.array([5.0, 0.6, 3.5, 0.40, 2.0, 15.0, 1.2], dtype=np.float32)
        self.model = MuonDeepClassifier(input_dim=7)
        self.model.eval()
        self._initialize_calibrated_weights()

    def _initialize_calibrated_weights(self) -> None:
        """Inicializa pesos deterministas para la red legada de 7 features."""
        gen = torch.Generator()
        gen.manual_seed(42)
        with torch.no_grad():
            for p in self.model.parameters():
                try:
                    nn.init.normal_(p, mean=0.0, std=0.2, generator=gen)
                except TypeError:
                    torch.manual_seed(42)
                    nn.init.normal_(p, mean=0.0, std=0.2)
            if hasattr(self.model.network[0], "weight"):
                self.model.network[0].weight[:, 0] -= 0.8
                self.model.network[0].weight[:, 1] += 0.9
                self.model.network[0].weight[:, 3] -= 0.6

    @staticmethod
    def extract_features(event: Any, hits: list[Any], track: Any | None) -> np.ndarray:
        """Extractor legado de 7 features (conservado para compatibilidad)."""
        chi2 = float(getattr(track, "chi2", 50.0)) if track is not None else 50.0
        if not np.isfinite(chi2) or chi2 < 0:
            chi2 = 50.0

        layer_edeps: dict[int, float] = {}
        layer_times: dict[int, list[float]] = {}
        layer_pes: dict[int, int] = {}

        for h in hits:
            idx = int(h.layer_index)
            layer_edeps[idx] = layer_edeps.get(idx, 0.0) + float(h.edep_mev)
            if h.n_fired > 0:
                layer_pes[idx] = max(layer_pes.get(idx, 0), int(h.n_fired))
                layer_times.setdefault(idx, []).append(float(h.time_ns))

        n_fired_layers = float(len(layer_pes))
        total_edep = float(getattr(event, "total_edep_mev", sum(layer_edeps.values())))

        e_up = layer_edeps.get(0, 0.0) + layer_edeps.get(1, 0.0)
        e_down = layer_edeps.get(2, 0.0) + layer_edeps.get(3, 0.0)
        asym = (e_up - e_down) / (e_up + e_down + 1e-6)

        all_times = [t for times in layer_times.values() for t in times if np.isfinite(t)]
        tof = float(max(all_times) - min(all_times)) if len(all_times) >= 2 else 0.0

        theta = float(getattr(event, "theta_reco_deg", 0.0))
        if not np.isfinite(theta):
            theta = float(getattr(event, "theta_deg", 0.0))

        pe_vals = list(layer_pes.values())
        pe_ratio = float(max(pe_vals) / (min(pe_vals) + 1e-3)) if pe_vals else 1.0

        return np.array([chi2, n_fired_layers, total_edep, asym, tof, theta, pe_ratio], dtype=np.float32)

    def predict_muon_probability(self, features: np.ndarray) -> float:
        """Devuelve la probabilidad calibrada P(muon) en [0, 1]."""
        if not self.enabled:
            return 1.0

        feat = np.asarray(features, dtype=np.float32)
        if self.residual_model is not None and self.scaler_mean is not None and self.scaler_std is not None and len(feat) == len(self.scaler_mean):
            norm = (feat - self.scaler_mean) / (self.scaler_std + 1e-6)
            x_t = torch.from_numpy(norm).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logit = float(self.residual_model(x_t).item())
            return float(np.clip(_sigmoid_np(np.array([logit / max(self.temperature, 1e-3)]))[0], 0.0, 1.0))

        # Ruta legada (7 features)
        norm_feat = (feat - self.feature_means) / (self.feature_stds + 1e-6)
        x_tensor = torch.from_numpy(norm_feat).unsqueeze(0)
        with torch.no_grad():
            prob = float(self.model(x_tensor).item())

        chi2 = feat[0]
        n_layers = feat[1]
        if n_layers >= 4 and chi2 < 2.0:
            prob = max(prob, 0.95)
        elif n_layers <= 2 and chi2 > 15.0:
            prob = min(prob, 0.15)
        return float(np.clip(prob, 0.0, 1.0))

    def evaluate_event(
        self,
        event: Any,
        hits: list[Any],
        track: Any | None,
        boxes_by_id: dict[int, Any] | None = None,
        expected_tof_ns: float = 1.5,
        sigma_tof_ns: float = 0.424,
        split_z_cm: float | None = None,
    ) -> tuple[bool, float]:
        """Clasifica el evento: devuelve `(pasa_filtro_ml, probabilidad_muon)`."""
        if not self.enabled:
            return True, 1.0

        if self.residual_model is not None:
            feat = extract_event_features(
                event,
                hits,
                track,
                boxes_by_id=boxes_by_id,
                expected_tof_ns=expected_tof_ns,
                sigma_tof_ns=sigma_tof_ns,
                split_z_cm=split_z_cm,
            )
        else:
            feat = self.extract_features(event, hits, track)

        prob = self.predict_muon_probability(feat)
        return bool(prob >= self.threshold), prob
