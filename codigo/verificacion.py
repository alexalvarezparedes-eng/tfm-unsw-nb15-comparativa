"""Comprobaciones de funcionamiento: probabilidades que suman uno y recuentos de flujos por ejecución frente a E1."""
import glob, json, pickle, numpy as np, pandas as pd
from common import *
e1 = json.load(open(f"{RES}/e1.json")); L = {k: dict(v) for k, v in e1["log"].items()}
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
assert len(dev) == L["train"]["Registros finales"] and len(te) == L["test"]["Registros finales"]
dev_max = 0.0
for f in sorted(glob.glob(f"{RES}/e3/test_*.pkl")):
    d = pickle.load(open(f, "rb"))
    assert d["n"] == len(te) == len(d["y"]), f
    dev_max = max(dev_max, float(np.abs(d["proba"].sum(1) - 1).max()))
est = pd.read_pickle(f"{RES}/est.pkl")
for t in ["bin", "multi"]:
    for m in MODELS:
        tot = sum(pickle.load(open(f"{RES}/e3/cv_{m}_{t}_{r}_{k}.pkl", "rb"))["n"] for r in range(5) for k in range(2))
        assert tot == 5 * len(est), (m, t, tot)
print(f"OK: recuentos coherentes con E1; desviación máxima de la suma de probabilidades = {dev_max:.1e}")
