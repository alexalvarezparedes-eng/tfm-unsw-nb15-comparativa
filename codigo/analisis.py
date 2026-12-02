"""Cálculo de métricas, contrastes (McNemar, t 5x2cv, Holm) e IC bootstrap a partir de los registros de E3."""
import json, pickle, itertools, glob, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef,
                             average_precision_score, roc_auc_score, balanced_accuracy_score, confusion_matrix)
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from common import *

def mbin(y, p, s=None):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    r = {"Exactitud": accuracy_score(y, p), "Precisión": precision_score(y, p), "Exhaustividad": recall_score(y, p),
         "TFP": fp / (fp + tn), "F1": f1_score(y, p), "MCC": matthews_corrcoef(y, p)}
    if s is not None: r["AP"] = average_precision_score(y, s); r["AUC-ROC"] = roc_auc_score(y, s)
    return r
def mmul(y, p):
    rec = recall_score(y, p, labels=range(10), average=None, zero_division=0)
    r = {"Exactitud equilibrada": balanced_accuracy_score(y, p), "F1 macro": f1_score(y, p, average="macro"),
         "F1 ponderado": f1_score(y, p, average="weighted"), "MCC": matthews_corrcoef(y, p)}
    r.update({f"rec_{FAMILIES[i]}": rec[i] for i in range(10)})
    return r
MAIN = {"bin": "MCC", "multi": "F1 macro"}
def main_metric(t, y, p):
    return matthews_corrcoef(y, p) if t == "bin" else f1_score(y, p, average="macro")

out = {}
pairs = list(itertools.combinations(MODELS, 2))
rng = np.random.default_rng(2026)
for t in ["bin", "multi"]:
    rows, preds = [], {}
    for m in MODELS:
        for s in range(5):
            d = pickle.load(open(f"{RES}/e3/test_{m}_{t}_{s}.pkl", "rb"))
            p = d["proba"].argmax(1); y = d["y"]
            r = mbin(y, p, d["proba"][:, 1]) if t == "bin" else mmul(y, p)
            r.update({"modelo": m, "semilla": s, "fit_s": d["fit"], "inf_ms_1000": 1000 * d["inf"] / d["n"] * 1000})
            if "n_iter" in d: r["n_iter"] = d["n_iter"]
            rows.append(r)
            if s == 0: preds[m] = p; ytest = y
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/e3_test_{t}.csv", index=False)
    summ = df.drop(columns="semilla").groupby("modelo").agg(["mean", "std"]).reindex(MODELS)
    # confusion matrices (seed 0)
    cms = {m: confusion_matrix(ytest, preds[m], labels=range(2 if t == "bin" else 10)).tolist() for m in MODELS}
    # McNemar + bootstrap on seed-0 predictions
    n = len(ytest); B = 1000; idx = rng.integers(0, n, size=(B, n))
    mc, boot = [], []
    for a, b in pairs:
        ca, cb = preds[a] == ytest, preds[b] == ytest
        tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
        res = mcnemar(tab, exact=False, correction=True)
        mc.append({"par": f"{a}-{b}", "n01": tab[0][1], "n10": tab[1][0], "chi2": res.statistic, "p": res.pvalue})
        diffs = np.array([main_metric(t, ytest[i], preds[a][i]) - main_metric(t, ytest[i], preds[b][i]) for i in idx])
        boot.append({"par": f"{a}-{b}", "dif": main_metric(t, ytest, preds[a]) - main_metric(t, ytest, preds[b]),
                     "ic_inf": np.percentile(diffs, 2.5), "ic_sup": np.percentile(diffs, 97.5)})
    mc = pd.DataFrame(mc); mc["p_holm"] = multipletests(mc.p, method="holm")[1]
    # 5x2cv
    cvm = {}
    for m in MODELS:
        cvm[m] = np.zeros((5, 2)); 
        for r in range(5):
            for k in range(2):
                d = pickle.load(open(f"{RES}/e3/cv_{m}_{t}_{r}_{k}.pkl", "rb"))
                cvm[m][r, k] = main_metric(t, d["y"], d["pred"])
    cvrows = []
    for a, b in pairs:
        pdiff = cvm[a] - cvm[b]; pbar = pdiff.mean(1, keepdims=True)
        s2 = ((pdiff - pbar) ** 2).sum(1)
        tstat = pdiff[0, 0] / np.sqrt(s2.mean()); pv = 2 * stats.t.sf(abs(tstat), 5)
        cvrows.append({"par": f"{a}-{b}", "dif_media": pdiff.mean(), "t": tstat, "p": pv})
    cvdf = pd.DataFrame(cvrows); cvdf["p_holm"] = multipletests(cvdf.p, method="holm")[1]
    cvsum = {m: {"media": cvm[m].mean(), "std": cvm[m].std(ddof=1), "min": cvm[m].min(), "max": cvm[m].max()} for m in MODELS}
    out[t] = {"summary": summ, "mcnemar": mc, "boot": pd.DataFrame(boot), "cv5x2": cvdf, "cvsum": cvsum, "cvm": cvm,
              "cms": cms, "test_df": df}
pickle.dump(out, open(f"{RES}/analisis.pkl", "wb"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for t in out:
    print("=====", t); print(out[t]["summary"].T.round(4)); print(out[t]["mcnemar"].round(5)); print(out[t]["boot"].round(4)); print(out[t]["cv5x2"].round(5)); print(pd.DataFrame(out[t]["cvsum"]).round(4))
