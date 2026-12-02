"""E5: interpretabilidad. Importancia por permutación en validación (20 % del desarrollo), curva de la métrica
según los k atributos más importantes, elección de k solo con validación y evaluación final única en prueba.
Incluye el diagnóstico de los atributos de tiempo de vida (sttl, dttl, ct_state_ttl)."""
import os, sys, time, json, pickle, functools, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, matthews_corrcoef, f1_score
from common import *
@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]
KS = [1, 2, 3, 5, 10, 15, 20]; TOL = 0.02; TTL = ["sttl", "dttl", "ct_state_ttl"]
os.makedirs(f"{RES}/e5", exist_ok=True)
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
F = feature_cols(dev)
fit, val = train_test_split(dev, test_size=0.20, stratify=dev.attack_cat, random_state=42)
def score(t, y, p): return matthews_corrcoef(y, p) if t == "bin" else f1_score(y, p, average="macro")
def run(m, t, cols, A, B):
    cats = [c for c in cols if c in CAT]; nums = [c for c in cols if c not in CAT]
    p = pipe(m, t, nums, 0, bp(f"{m}_{t}"), cat_cols=cats)
    if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
    Xa, ya = xy(A, t, cols); Xb, yb = xy(B, t, cols)
    t0 = time.time(); p.fit(Xa, ya); ft = time.time() - t0
    return p, score(t, yb, p.predict(Xb)), ft
order = sys.argv[1:] or [f"{m}_{t}" for t in ["bin", "multi"] for m in MODELS]
for key in order:
    m, t = key.split("_"); out = f"{RES}/e5/{key}.pkl"
    if os.path.exists(out): continue
    p, full, ft = run(m, t, F, fit, val)
    sc = make_scorer(matthews_corrcoef) if t == "bin" else "f1_macro"
    Xv, yv = xy(val, t)
    t0 = time.time()
    pi = permutation_importance(p, Xv, yv, scoring=sc, n_repeats=5, random_state=42, n_jobs=1)
    pit = time.time() - t0
    imp = pd.DataFrame({"attr": F, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean", ascending=False).reset_index(drop=True)
    curve = {}
    for k in KS:
        _, s, _ = run(m, t, list(imp.attr[:k]), fit, val); curve[k] = s
        print(key, "k", k, round(s, 4), flush=True)
    kstar = next((k for k in KS if curve[k] >= full - TOL), len(F))
    cols = list(imp.attr[:kstar]) if kstar != len(F) else F
    _, test_k, ft_k = run(m, t, cols, dev, te)
    _, val_nottl, _ = run(m, t, [c for c in F if c not in TTL], fit, val)
    _, test_nottl, _ = run(m, t, [c for c in F if c not in TTL], dev, te)
    res = {"full_val": full, "imp": imp, "curve": curve, "kstar": kstar, "cols": cols, "test_k": test_k, "fit_k": ft_k,
           "val_nottl": val_nottl, "test_nottl": test_nottl, "perm_time": pit, "n_fit": len(fit), "n_val": len(val)}
    pickle.dump(res, open(out, "wb"))
    print(key, "full", round(full, 4), "k*", kstar, "test_k", round(test_k, 4), "noTTL val", round(val_nottl, 4), "test", round(test_nottl, 4), "top", list(imp.attr[:5]), flush=True)
