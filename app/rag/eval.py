# app/rag/eval.py
import json, pandas as pd, numpy as np
from pathlib import Path
from app.config import settings

def contains_all(pred: str, spec: str) -> bool:
    parts = [p.strip().lower() for p in str(spec).split("|") if p.strip()]
    pp = str(pred).lower()
    return bool(parts) and all(p in pp for p in parts)

def contains_any(pred: str, spec: str) -> bool:
    parts = [p.strip().lower() for p in str(spec).split("|") if p.strip()]
    pp = str(pred).lower()
    return bool(parts) and any(p in pp for p in parts)

def evaluate(test_csv: Path = settings.DATA_DIR / "faqs_test.csv",
             train_csv: Path = settings.DATA_DIR / "faqs_train.csv"):
    # Lazy import para no cargar modelos si no se evalúa
    from app.rag.infer import responder

    # --- Datos de test ---
    test = pd.read_csv(test_csv)
    preds, confs, modes = [], [], []
    for q in test["question"].astype(str):
        res = responder(q, tau=settings.TAU, k=5, debug=True)
        preds.append(res["answer"])
        confs.append(res["confidence"])
        modes.append(res["mode"])
    test["pred"] = preds
    test["pred_conf"] = confs
    test["pred_mode"] = modes

    # --- Métricas de exactitud ---
    all_ok = [contains_all(p, e) for p, e in zip(test["pred"], test["expected_contains"])]
    any_ok = [contains_any(p, e) for p, e in zip(test["pred"], test["expected_contains"])]

    acc_all = float(np.mean(all_ok)) if all_ok else 0.0
    acc_any = float(np.mean(any_ok)) if any_ok else 0.0

    # --- F1 score (usamos contains_all como ground truth) ---
    try:
        y_true = [1] * len(test)  # en este caso, esperamos que TODAS cumplan con expected
        y_pred = [1 if ok else 0 for ok in all_ok]
        f1 = f1_score(y_true, y_pred)
    except Exception:
        f1 = 0.0

    # --- Tamaño de datasets ---
    n_test = int(len(test))
    n_train = 0
    if train_csv.exists():
        train = pd.read_csv(train_csv)
        n_train = int(train.shape[0])

    metrics = {
        "accuracy_contains_all": acc_all,
        "accuracy_contains_any": acc_any,
        "f1": f1,
        "n_test": n_test,
        "n_train": n_train,
    }

    # --- Guardar artefactos ---
    (settings.ARTIFACTS_DIR / "rag_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    test.to_csv(settings.ARTIFACTS_DIR / "rag_predictions.csv", index=False)

    return metrics