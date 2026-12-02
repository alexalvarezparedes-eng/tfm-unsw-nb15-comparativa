import json, pickle, numpy as np, pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import matthews_corrcoef, f1_score, confusion_matrix
from common import *
A = pickle.load(open(f"{RES}/analisis.pkl", "rb"))
info = json.load(open(f"{RES}/e4_info.json"))
MAIN = {"bin": "MCC", "multi": "F1 macro"}
e4 = {}
for t in ["bin", "multi"]:
    off = {m: A[t]["summary"].loc[m, (MAIN[t], "mean")] for m in MODELS}
    cv = {m: A[t]["cvsum"][m]["media"] for m in MODELS}
    rows = {"Oficial (E3-A)": off, "VC 5×2 (E3-B)": cv}
    tfp = {}
    for v in ["sin_limpieza", "con_limpieza"]:
        r = {}
        for m in MODELS:
            d = pickle.load(open(f"{RES}/e4/{v}_{m}_{t}.pkl", "rb"))
            r[m] = matthews_corrcoef(d["y"], d["pred"]) if t == "bin" else f1_score(d["y"], d["pred"], average="macro")
            if t == "bin":
                tn, fp, fn, tp = confusion_matrix(d["y"], d["pred"]).ravel(); tfp[(v, m)] = fp / (fp + tn)
        rows[v] = r
    tau = {k: kendalltau([off[m] for m in MODELS], [rows[k][m] for m in MODELS])[0] for k in rows}
    e4[t] = {"rows": rows, "tau": tau, "tfp": tfp}
e5 = {f"{m}_{t}": pickle.load(open(f"{RES}/e5/{m}_{t}.pkl", "rb")) for m in MODELS for t in ["bin", "multi"]}
# coherencia: jaccard top-10 entre modelos
jac = {}
for t in ["bin", "multi"]:
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            sa, sb = set(e5[f"{a}_{t}"]["imp"].attr[:10]), set(e5[f"{b}_{t}"]["imp"].attr[:10])
            jac[(t, a, b)] = len(sa & sb) / len(sa | sb)
# test seed-0 full features (E3) for comparison
full_test = {}
for t in ["bin", "multi"]:
    df = A[t]["test_df"]
    for m in MODELS: full_test[(m, t)] = float(df[(df.modelo == m) & (df.semilla == 0)][MAIN[t]].iloc[0])
pickle.dump({"e4": e4, "info": info, "e5": e5, "jac": jac, "full_test": full_test}, open(f"{RES}/analisis_e45.pkl", "wb"))
if __name__ == "__main__":
    print(json.dumps(info, indent=1))
    for t in e4:
        print(t, pd.DataFrame(e4[t]["rows"]).round(4).T, e4[t]["tau"], e4[t]["tfp"])
    for k, r in e5.items():
        print(k, "val", round(r["full_val"], 4), "curve", {a: round(b, 4) for a, b in r["curve"].items()}, "k*", r["kstar"], "test_k", round(r["test_k"], 4), "full_test", round(full_test[tuple(k.split('_'))], 4), "noTTL", round(r["val_nottl"], 4), round(r["test_nottl"], 4))
        print("   ", [(a, round(b, 4)) for a, b in zip(r["imp"].attr[:8], r["imp"]["mean"][:8])])
    print({k: round(v, 2) for k, v in jac.items()})
