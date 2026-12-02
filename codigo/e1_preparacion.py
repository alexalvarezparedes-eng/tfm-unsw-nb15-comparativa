"""E1: calidad y limpieza de UNSW-NB15 (particiones oficiales)."""
import json, numpy as np, pandas as pd, hashlib
from sklearn.model_selection import train_test_split
from common import *

tr, te = load_raw()
F = feature_cols(tr)
num = [c for c in F if c not in CAT]
log = {}
def step(name, part, n): log.setdefault(part, []).append((name, int(n)))

def clean(df, part):
    step("Registros iniciales", part, len(df))
    fin = np.isfinite(df[num].to_numpy(dtype=float)).all(axis=1)
    step("Valores no finitos", part, (~fin).sum()); df = df[fin]
    d = df.duplicated(keep="first")
    step("Duplicados exactos", part, d.sum()); df = df[~d]
    nclass = df.groupby(F, dropna=False)["attack_cat"].transform("nunique")
    conf = nclass > 1
    step("Vectores con etiquetas contradictorias", part, conf.sum()); df = df[~conf]
    return df.reset_index(drop=True)

# class distribution before
dist = pd.DataFrame({"train_ini": tr.attack_cat.value_counts(), "test_ini": te.attack_cat.value_counts()})
# Additional diagnostics: duplicated feature vectors irrespective of label
trc = clean(tr, "train"); tec = clean(te, "test")
keys_tr = set(map(tuple, trc[F].astype(str).to_numpy()))
ov = np.array([tuple(r) in keys_tr for r in tec[F].astype(str).to_numpy()])
step("Vectores presentes en desarrollo", "test", ov.sum())
tec = tec[~ov].reset_index(drop=True)
step("Registros finales", "train", len(trc)); step("Registros finales", "test", len(tec))
dist["train_fin"] = trc.attack_cat.value_counts(); dist["test_fin"] = tec.attack_cat.value_counts()
dist = dist.reindex(FAMILIES).fillna(0).astype(int)
# capture-scenario attributes: sttl / dttl vs label
ttl = trc.groupby("sttl")["label"].agg(["count","mean"]).sort_values("count", ascending=False).head(8)
# split dev -> tuning 25 / estimation 75
tun, est = train_test_split(trc, test_size=0.75, stratify=trc.attack_cat, random_state=42)
trc.to_pickle(f"{RES}/dev.pkl"); tec.to_pickle(f"{RES}/test.pkl")
tun.to_pickle(f"{RES}/tun.pkl"); est.to_pickle(f"{RES}/est.pkl")
out = {"log": log, "dist": dist.reset_index().rename(columns={"index":"fam"}).to_dict("records"),
       "n_tun": len(tun), "n_est": len(est), "n_features": len(F),
       "ttl": ttl.reset_index().to_dict("records"),
       "cat_levels": {c: int(trc[c].nunique()) for c in CAT},
       "attack_rate_dev": float(trc.label.mean()), "attack_rate_test": float(tec.label.mean())}
json.dump(out, open(f"{RES}/e1.json","w"), indent=1, default=int)
print(json.dumps(out, indent=1, default=int))
