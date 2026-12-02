"""E3: evaluación principal. Protocolo A: desarrollo completo -> prueba oficial (5 semillas).
Protocolo B: validación cruzada 5x2 sobre el subconjunto de estimación. Guarda predicciones y tiempos."""
import sys, os, time, pickle, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import *

proto = sys.argv[1]  # "test" o "cv"
tasks = ["bin", "multi"]
import functools
@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]

def fit_pred(m, t, Xtr, ytr, Xte, seed, Xextra=None):
    num = [c for c in Xtr.columns if c not in CAT]
    p = pipe(m, t, num, seed, bp(f"{m}_{t}"))
    if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
    t0 = time.time(); p.fit(Xtr, ytr); ft = time.time() - t0
    t0 = time.time(); pr = p.predict_proba(Xte); it = time.time() - t0
    extra = {}
    if Xextra is not None: extra["proba_raw"] = p.predict_proba(Xextra).astype(np.float32)
    if m == "MLP": extra["n_iter"] = int(p.named_steps["clf"].n_iter_)
    return pr, ft, it, extra

os.makedirs(f"{RES}/e3", exist_ok=True)
if proto == "test":
    dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
    raw = load_raw()[1]  # prueba oficial sin limpiar (82 332 flujos), para el análisis de sensibilidad (E9)
    for t in tasks:
        Xtr, ytr = xy(dev, t); Xte, yte = xy(te, t); Xraw, yraw = xy(raw, t)
        for m in MODELS:
            for s in range(5):
                out = f"{RES}/e3/test_{m}_{t}_{s}.pkl"
                if os.path.exists(out): continue
                pr, ft, it, ex = fit_pred(m, t, Xtr, ytr, Xte, s, Xraw)
                pickle.dump({"proba": pr.astype(np.float32), "y": yte, "fit": ft, "inf": it, "n": len(yte), **ex}, open(out, "wb"))
                print("test", m, t, s, round(ft, 1), round(it, 2), flush=True)
else:
    est = pd.read_pickle(f"{RES}/est.pkl")
    for t in tasks:
        X, y = xy(est, t)
        for r in range(5):
            skf = StratifiedKFold(2, shuffle=True, random_state=r)
            for k, (a, b) in enumerate(skf.split(X, est["attack_cat"])):
                for m in MODELS:
                    out = f"{RES}/e3/cv_{m}_{t}_{r}_{k}.pkl"
                    if os.path.exists(out): continue
                    pr, ft, it, ex = fit_pred(m, t, X.iloc[a], y[a], X.iloc[b], r)
                    pickle.dump({"pred": pr.argmax(1).astype(np.int8), "proba1": pr[:, 1].astype(np.float32) if t == "bin" else None,
                                 "y": y[b], "fit": ft, "inf": it, "n": len(b)}, open(out, "wb"))
                    print("cv", m, t, r, k, round(ft, 1), flush=True)
