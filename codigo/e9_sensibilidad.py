"""E9: sensibilidad a la limpieza. Entrena cada modelo (semilla 0, configuraciones de E2/E2b) con la partición oficial
de entrenamiento SIN limpiar y lo evalúa en la partición oficial de prueba SIN limpiar: es el protocolo más habitual en
la literatura (p. ej., Kasongo y Sun, 2020) y permite situar las cifras propias respecto a ella. La evaluación de los
modelos de E3-A (entrenados con el desarrollo limpio) sobre la prueba oficial sin limpiar se calcula en analisis_v2.py
a partir de las probabilidades proba_raw registradas por e3_evaluacion.py."""
import os, time, pickle, functools, numpy as np, pandas as pd
from common import *
@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]
os.makedirs(f"{RES}/e9", exist_ok=True)
tr, te = load_raw(); F = feature_cols(tr); num = [c for c in F if c not in CAT]
for t in ["bin", "multi"]:
    Xa, ya = xy(tr, t); Xb, yb = xy(te, t)
    for m in MODELS:
        out = f"{RES}/e9/raw_{m}_{t}.pkl"
        if os.path.exists(out): continue
        p = pipe(m, t, num, 0, bp(f"{m}_{t}"))
        if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
        t0 = time.time(); p.fit(Xa, ya); ft = time.time() - t0
        pickle.dump({"proba": p.predict_proba(Xb).astype(np.float32), "y": yb, "fit": ft}, open(out, "wb"))
        print("e9", m, t, round(ft, 1), flush=True)
