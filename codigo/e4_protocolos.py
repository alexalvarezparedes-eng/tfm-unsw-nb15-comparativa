"""E4: diagnóstico del efecto del protocolo de partición. Partición aleatoria estratificada 70/30 de la unión
de las particiones oficiales, (a) sin limpieza y (b) tras la limpieza, con las configuraciones de E2 sin reajuste."""
import os, time, json, pickle, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import matthews_corrcoef, f1_score, confusion_matrix
from common import *
import functools
@functools.cache
def bp(k): return pickle.load(open(f"{RES}/e2_{k}.pkl", "rb"))["best_params"]
os.makedirs(f"{RES}/e4", exist_ok=True)
tr, te = load_raw(); F = feature_cols(tr); num = [c for c in F if c not in CAT]
U = pd.concat([tr, te], ignore_index=True)
def clean(df):
    fin = np.isfinite(df[num].to_numpy(dtype=float)).all(axis=1); df = df[fin]
    df = df[~df.duplicated(keep="first")]
    conf = df.groupby(F, dropna=False)["attack_cat"].transform("nunique") > 1
    return df[~conf].reset_index(drop=True)
def overlap(a, b):
    ka = set(map(tuple, a[F].astype(str).to_numpy()))
    return float(np.mean([tuple(r) in ka for r in b[F].astype(str).to_numpy()]))
info = {"official_raw_overlap": overlap(tr, te)}
variants = {"sin_limpieza": U, "con_limpieza": clean(U)}
for v, df in variants.items():
    a, b = train_test_split(df, test_size=0.30, stratify=df.attack_cat, random_state=42)
    info[v] = {"n": len(df), "n_train": len(a), "n_test": len(b), "overlap": overlap(a, b)}
    for t in ["bin", "multi"]:
        Xa, ya = xy(a, t); Xb, yb = xy(b, t)
        for m in MODELS:
            out = f"{RES}/e4/{v}_{m}_{t}.pkl"
            if os.path.exists(out): continue
            p = pipe(m, t, num, 0, bp(f"{m}_{t}"))
            if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
            t0 = time.time(); p.fit(Xa, ya); ft = time.time() - t0
            pr = p.predict(Xb)
            pickle.dump({"pred": pr.astype(np.int8), "y": yb, "fit": ft}, open(out, "wb"))
            print(v, m, t, round(ft, 1), flush=True)
json.dump(info, open(f"{RES}/e4_info.json", "w"), indent=1)
print(info)
