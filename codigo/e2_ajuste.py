"""E2: búsqueda aleatoria de hiperparámetros (30 configuraciones, CV estratificada 3 pliegues) sobre el subconjunto de ajuste."""
import sys, json, time, os, pickle, numpy as np, pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, matthews_corrcoef
from common import *

tun = pd.read_pickle(f"{RES}/tun.pkl")
num = [c for c in feature_cols(tun) if c not in CAT]
order = sys.argv[1:] or [f"{m}_{t}" for m in ["LR", "MLP", "RF", "XGB"] for t in ["bin", "multi"]]
for key in order:
    m, t = key.split("_")
    out = f"{RES}/e2_{key}.pkl"
    if os.path.exists(out): continue
    X, y = xy(tun, t)
    scoring = make_scorer(matthews_corrcoef) if t == "bin" else "f1_macro"
    rs = RandomizedSearchCV(pipe(m, t, num), SPACES[m], n_iter=30, scoring=scoring,
                            cv=StratifiedKFold(3, shuffle=True, random_state=42),
                            random_state=42, n_jobs=2, refit=False, error_score="raise")
    t0 = time.time(); rs.fit(X, y); el = time.time() - t0
    res = {"best_params": rs.best_params_, "best_score": rs.best_score_,
           "best_std": float(rs.cv_results_["std_test_score"][rs.best_index_]),
           "cv_results": pd.DataFrame(rs.cv_results_), "elapsed": el}
    pickle.dump(res, open(out, "wb"))
    print(key, round(el, 1), rs.best_score_, rs.best_params_, flush=True)
