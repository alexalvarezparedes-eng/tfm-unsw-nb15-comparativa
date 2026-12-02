"""E6: umbral de decisión fijado en validación (tarea binaria). Para cada modelo y semilla (0-4), la cadena se entrena
con el 80 % del desarrollo (misma división que E5), se fijan en el 20 % de validación tres umbrales —el que maximiza
el MCC y los que dan una tasa de falsos positivos del 5 % y del 1 %— y se aplican sin cambios a la partición de prueba.
Guarda las probabilidades de validación y prueba y los atributos sttl para el análisis de desplazamiento (E7)."""
import os, time, pickle, functools, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import *
@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]
os.makedirs(f"{RES}/e6", exist_ok=True)
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
fit, val = train_test_split(dev, test_size=0.20, stratify=dev.attack_cat, random_state=42)
F = feature_cols(dev); num = [c for c in F if c not in CAT]
Xa, ya = xy(fit, "bin"); Xv, yv = xy(val, "bin"); Xt, yt = xy(te, "bin")
for m in MODELS:
    for s in range(5):
        out = f"{RES}/e6/{m}_{s}.pkl"
        if os.path.exists(out): continue
        p = pipe(m, "bin", num, s, bp(f"{m}_bin"))
        if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
        t0 = time.time(); p.fit(Xa, ya); ft = time.time() - t0
        pickle.dump({"pv": p.predict_proba(Xv)[:, 1].astype(np.float32), "yv": yv, "pt": p.predict_proba(Xt)[:, 1].astype(np.float32),
                     "yt": yt, "fit": ft}, open(out, "wb"))
        print("e6", m, s, round(ft, 1), flush=True)
pickle.dump({"val_idx": val.index.to_numpy(), "val_fam": val.attack_cat.to_numpy(), "val_sttl": val.sttl.to_numpy(),
             "test_fam": te.attack_cat.to_numpy(), "test_sttl": te.sttl.to_numpy()}, open(f"{RES}/e6/meta.pkl", "wb"))
