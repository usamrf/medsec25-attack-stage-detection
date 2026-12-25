"""Run the experiments. Usage: python run_experiments.py MedSec-25.csv {main,ablation,temporal,repeats,importance} [results_dir]

main      five classifiers, stratified random split, SMOTE, 25 features
ablation  Random Forest and Decision Tree without SMOTE, with class weights, and without ports
temporal  Random Forest and Decision Tree trained on the earliest 80% of each stage
repeats   Random Forest and Decision Tree over five random splits, with and without SMOTE
importance  permutation importance of the 25 features for Random Forest without resampling, on both splits
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from common import PORTS, load, models, prepare, random_split, temporal_split

path, what = sys.argv[1], sys.argv[2]
out = Path(sys.argv[3] if len(sys.argv) > 3 else "results")
out.mkdir(exist_ok=True)
df, X, y = load(path)
results = []


def run(tag, X, train, test, names, smote=True, weighted=False):
    Xtr, ytr, Xte, yte, features = prepare(X, y, train, test, smote=smote)
    for name in names:
        model = models(weighted)[name]
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        t1 = time.perf_counter()
        pred = model.predict(Xte)
        t2 = time.perf_counter()
        cm = confusion_matrix(yte, pred, labels=range(5))
        results.append(dict(setting=tag, model=name, fit_s=t1 - t0, predict_s=t2 - t1, n_train=len(ytr),
                            iterations=int(np.max(model.n_iter_)) if getattr(model, "n_iter_", None) is not None else None,
                            features=features, confusion_matrix=cm.tolist()))
        print(tag, name, f"acc={np.trace(cm) / cm.sum():.4f} fit={t1 - t0:.1f}s", flush=True)
        (out / f"{what}.json").write_text(json.dumps(results, indent=1))


TREES = ["Random Forest", "Decision Tree"]
if what == "main":
    run("main", X, *random_split(y), ["Ridge Classifier", "Decision Tree", "Random Forest", "Logistic Regression", "MLP"])
elif what == "ablation":
    noports = X.drop(columns=PORTS)
    tr, te = random_split(y)
    run("no resampling", X, tr, te, TREES, smote=False)
    run("class weights", X, tr, te, TREES, smote=False, weighted=True)
    run("no ports", noports, tr, te, TREES)
elif what == "temporal":
    noports = X.drop(columns=PORTS)
    tr, te = temporal_split(df, y)
    run("SMOTE", X, tr, te, TREES)
    run("SMOTE, no ports", noports, tr, te, TREES)
    run("no resampling", X, tr, te, TREES, smote=False)
    run("no resampling, no ports", noports, tr, te, TREES, smote=False)
elif what == "repeats":
    for seed in range(5):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        run("no resampling", X, tr, te, TREES, smote=False)
        run("SMOTE", X, tr, te, TREES)
elif what == "importance":
    from sklearn.inspection import permutation_importance

    for tag, (tr, te) in {"random split": random_split(y), "temporal split": temporal_split(df, y)}.items():
        Xtr, ytr, Xte, yte, features = prepare(X, y, tr, te, smote=False)
        model = models()["Random Forest"].fit(Xtr, ytr)
        model.set_params(n_jobs=1)
        pi = permutation_importance(model, Xte, yte, scoring="f1_macro", n_repeats=5, random_state=42, n_jobs=-1)
        results.append(dict(setting=tag, features=features, mean=pi.importances_mean.tolist(), std=pi.importances_std.tolist()))
        (out / "importance.json").write_text(json.dumps(results, indent=1))
        print(tag, "done", flush=True)
