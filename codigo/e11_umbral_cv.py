"""E11 (revisión): protocolo B en el punto de operación de pocas falsas alarmas (tarea binaria).
En cada uno de los 10 pliegues de la validación cruzada 5x2 (mismas divisiones que E3-B), la mitad de entrenamiento
se divide 80/20 estratificada por familia (semilla = repetición); el modelo se entrena con el 80 %, el umbral que da
una tasa de falsos positivos del 1 % se fija en el 20 % y se aplica sin cambios a la otra mitad.
Junto con E6 (lado de la prueba) permite aplicar la regla de decisión completa a ese punto de operación."""
import os, time, pickle, functools, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from common import *

@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]

def thr_fpr(y, s, f):
    neg = np.sort(s[y == 0]); return float(neg[int(np.ceil((1 - f) * len(neg))) - 1])

os.makedirs(f"{RES}/e11", exist_ok=True)
est = pd.read_pickle(f"{RES}/est.pkl")
X, y = xy(est, "bin"); num = [c for c in X.columns if c not in CAT]
fam = est["attack_cat"].to_numpy()
for r in range(5):
    skf = StratifiedKFold(2, shuffle=True, random_state=r)
    for k, (a, b) in enumerate(skf.split(X, est["attack_cat"])):
        fa, va = train_test_split(a, test_size=0.20, stratify=fam[a], random_state=r)
        for m in MODELS:
            out = f"{RES}/e11/{m}_{r}_{k}.pkl"
            if os.path.exists(out): continue
            p = pipe(m, "bin", num, r, bp(f"{m}_bin"))
            if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
            t0 = time.time(); p.fit(X.iloc[fa], y[fa]); ft = time.time() - t0
            pv = p.predict_proba(X.iloc[va])[:, 1]; th = thr_fpr(y[va], pv, 0.01)
            pb = p.predict_proba(X.iloc[b])[:, 1]
            pickle.dump({"thr": th, "pred": (pb >= th).astype(np.int8), "y": y[b], "fit": ft}, open(out, "wb"))
            print("e11", m, r, k, round(ft, 1), flush=True)
