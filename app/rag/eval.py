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

def evaluate(test_csv: Path = settings.DATA_DIR / "faqs_test.csv"):
    # Lazy import so artifacts are only required when we actually evaluate
    from app.rag.infer import responder

    test = pd.read_csv(test_csv)
    preds, confs, modes = [], [], []
    for q in test["question"].astype(str):
        res = responder(q, tau=settings.TAU, k=5, debug=True)
        preds.append(res["answer"]); confs.append(res["confidence"]); modes.append(res["mode"])
    test["pred"] = preds; test["pred_conf"] = confs; test["pred_mode"] = modes
    all_ok = [contains_all(p, e) for p, e in zip(test["pred"], test["expected_contains"])]
    any_ok = [contains_any(p, e) for p, e in zip(test["pred"], test["expected_contains"])]
    metrics = {"accuracy_contains_all": float(np.mean(all_ok)) if all_ok else 0.0,
               "accuracy_contains_any": float(np.mean(any_ok)) if any_ok else 0.0,
               "n_test": int(len(test))}
    (settings.ARTIFACTS_DIR / "rag_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test.to_csv(settings.ARTIFACTS_DIR / "rag_predictions.csv", index=False)
    return metrics
