"""Análisis de los experimentos de la revisión final (E10 y E11) y comprobaciones estadísticas adicionales.
E10: regla de decisión sobre la prueba oficial sin el solape con el desarrollo (sin usar etiquetas).
E11: regla de decisión completa en el punto de operación de TFP 1 % (lado de prueba: E6; lado 5x2: E11).
Además: equivalencia RF-XGB (intervalo al 90 %),
intervalos de Wilson de la exhaustividad de las familias minoritarias y corrección de Holm global.
Escribe analisis_revision.json."""
import os, json, pickle, itertools, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import matthews_corrcoef, f1_score, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from common import *

R = os.environ.get("UNSW_RES", "/home/claude/res")
REF = json.load(open(os.environ.get("UNSW_REFJSON", "../registros/analisis_v2.json")))
PAIRS = list(itertools.combinations(MODELS, 2)); MDI = 0.02
def load(p): return pickle.load(open(p, "rb"))
def mm(t, y, p): return matthews_corrcoef(y, p) if t == "bin" else f1_score(y, p, average="macro")
def fm(t, y, p):
    k = 2 if t == "bin" else 10
    cm = np.bincount(y.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).reshape(k, k).astype(float)
    if t == "bin":
        tn, fp, fn, tp = cm.ravel(); den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return 0.0 if den == 0 else (tp * tn - fp * fn) / den
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean()
def mcn(y, pa, pb):
    ca, cb = pa == y, pb == y
    return mcnemar([[0, int((ca & ~cb).sum())], [int((~ca & cb).sum()), 0]], exact=False, correction=True).pvalue
def t52(da):  # da: array 5x2 de diferencias
    pbar = da.mean(1, keepdims=True); s2 = ((da - pbar) ** 2).sum(1)
    p_t = 2 * stats.t.sf(abs(da[0, 0] / np.sqrt(s2.mean())), 5)
    p_f = stats.f.sf((da ** 2).sum() / (2 * s2.sum()), 10, 5)
    return p_t, p_f
def regla(dt, dc, s1, s2, ci):
    if abs(dt) < MDI or abs(dc) < MDI: return "No alcanza la DMI"
    if s1 and s2 and (ci[0] > 0 or ci[1] < 0): return "Relevante"
    if s1 or s2: return "No concluyente"
    return "No se demostró diferencia"
def fav(v, a, b, d): return f"Relevante: {a if d > 0 else b}" if v == "Relevante" else v
OUT = {}

def pairwise(t, y, P, dcv, p_t_raw, p_f_raw, rng_seed=2026):
    """P: dict modelo -> lista de 5 vectores de predicción sobre los mismos flujos y."""
    rng = np.random.default_rng(rng_seed); n = len(y); idx = rng.integers(0, n, size=(1000, n))
    test = {m: [fm(t, y, p) for p in P[m]] for m in MODELS}
    rows = []
    for a, b in PAIRS:
        d0 = test[a][0] - test[b][0]
        bd0 = np.array([fm(t, y[i], P[a][0][i]) - fm(t, y[i], P[b][0][i]) for i in idx])
        dmean = np.mean(test[a]) - np.mean(test[b])
        bdm = np.array([np.mean([fm(t, y[i], P[a][s][i]) for s in range(5)]) - np.mean([fm(t, y[i], P[b][s][i]) for s in range(5)]) for i in idx])
        rows.append(dict(par=f"{a}-{b}", d0=d0, ci0=[np.percentile(bd0, 2.5), np.percentile(bd0, 97.5)],
                         ci0_90=[np.percentile(bd0, 5), np.percentile(bd0, 95)], p_mc=mcn(y, P[a][0], P[b][0]),
                         dmean=dmean, cim=[np.percentile(bdm, 2.5), np.percentile(bdm, 97.5)],
                         cim_90=[np.percentile(bdm, 5), np.percentile(bdm, 95)],
                         dcv=dcv[f"{a}-{b}"], p_t=p_t_raw[f"{a}-{b}"], p_f=p_f_raw[f"{a}-{b}"]))
    df = pd.DataFrame(rows)
    df["p_mc_h"] = multipletests(df.p_mc, method="holm")[1]
    df["p_t_h"] = multipletests(df.p_t, method="holm")[1]
    df["p_f_h"] = multipletests(df.p_f, method="holm")[1]
    df["val_prefijada"] = [fav(regla(r.d0, r.dcv, r.p_mc_h < .05, r.p_t_h < .05, r.ci0), *r.par.split("-"), r.d0) for r in df.itertuples()]
    df["val_sens"] = [fav(regla(r.dmean, r.dcv, (r.cim[0] > 0 or r.cim[1] < 0), r.p_f_h < .05, r.cim), *r.par.split("-"), r.dmean) for r in df.itertuples()]
    return {"test_mean": {m: float(np.mean(test[m])) for m in MODELS}, "test_s0": {m: float(test[m][0]) for m in MODELS},
            "pairs": json.loads(df.to_json(orient="records"))}

# ---------------------------------------------------------------- reproducción de E3-A
rep = []
for t in ["bin", "multi"]:
    ref = pd.read_csv(os.path.join(os.environ.get("UNSW_REF", "../registros"), f"e3_test_{t}.csv"))
    for m in MODELS:
        for s in range(5):
            d = load(f"{R}/e3/test_{m}_{t}_{s}.pkl"); v = mm(t, d["y"], d["proba"].argmax(1))
            rep.append(abs(v - float(ref[(ref.modelo == m) & (ref.semilla == s)]["MCC" if t == "bin" else "F1 macro"].iloc[0])))
OUT["reproduccion_E3A_max_abs_dif"] = float(max(rep))

# ---------------------------------------------------------------- E10: prueba sin el solape, sin etiquetas
raw_tr, raw_te = load_raw(); F = feature_cols(raw_te)
dev = pd.read_pickle(f"{R}/dev.pkl")
kdev = set(map(tuple, dev[F].astype(str).to_numpy()))
keep = ~np.array([tuple(r) in kdev for r in raw_te[F].astype(str).to_numpy()])
OUT["E10_n"] = int(keep.sum())
OUT["E10"] = {}
for t in ["bin", "multi"]:
    y = xy(raw_te, t)[1][keep]
    P = {m: [load(f"{R}/e3/test_{m}_{t}_{s}.pkl")["proba_raw"].argmax(1)[keep] for s in range(5)] for m in MODELS}
    pr = {p["par"]: p for p in REF["principal"][t]["pairs"]}
    OUT["E10"][t] = pairwise(t, y, P, {k: v["dcv"] for k, v in pr.items()}, {k: v["p_t"] for k, v in pr.items()}, {k: v["p_f"] for k, v in pr.items()})
    if t == "bin":
        tfp = {}
        for m in MODELS:
            v = []
            for p in P[m]:
                tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); v.append(fp / (fp + tn))
            tfp[m] = float(np.mean(v))
        OUT["E10"][t]["TFP"] = tfp
        OUT["E10"]["prop_ataques"] = float(y.mean())

# ---------------------------------------------------------------- equivalencia RF-XGB en la prueba depurada (principal)
OUT["equiv_principal"] = {}
te = pd.read_pickle(f"{R}/test.pkl")
for t in ["bin", "multi"]:
    y = xy(te, t)[1]
    P = {m: [load(f"{R}/e3/test_{m}_{t}_{s}.pkl")["proba"].argmax(1) for s in range(5)] for m in MODELS}
    pr = {p["par"]: p for p in REF["principal"][t]["pairs"]}
    res = pairwise(t, y, P, {k: v["dcv"] for k, v in pr.items()}, {k: v["p_t"] for k, v in pr.items()}, {k: v["p_f"] for k, v in pr.items()})
    OUT["equiv_principal"][t] = [p for p in res["pairs"] if p["par"] == "RF-XGB"][0]
    if t == "multi":
        rf = {}
        for m in MODELS:
            p0 = P[m][0]; rf[m] = {}
            for fi, fam in enumerate(FAMILIES):
                msk = y == fi; k = int((p0[msk] == fi).sum()); n = int(msk.sum())
                lo, hi = proportion_confint(k, n, method="wilson")
                rf[m][fam] = [k, n, float(lo), float(hi)]
        OUT["recall_wilson_s0"] = rf

# ---------------------------------------------------------------- E11 + E6: regla completa con umbral de TFP 1 %
def thr_fpr(y, s, f):
    neg = np.sort(s[y == 0]); return float(neg[int(np.ceil((1 - f) * len(neg))) - 1])
P6 = {}; y6 = None
for m in MODELS:
    for s in range(5):
        d = load(f"{R}/e6/{m}_{s}.pkl"); th = thr_fpr(d["yv"], d["pv"], 0.01)
        P6.setdefault(m, []).append((d["pt"] >= th).astype(np.int8)); y6 = d["yt"]
cv11 = {m: np.array([[matthews_corrcoef(d["y"], d["pred"]) for d in (load(f"{R}/e11/{m}_{r}_{k}.pkl") for k in range(2))] for r in range(5)]) for m in MODELS}
tfp11 = {}
for m in MODELS:
    v = []
    for r in range(5):
        for k in range(2):
            d = load(f"{R}/e11/{m}_{r}_{k}.pkl"); tn, fp, fn, tp = confusion_matrix(d["y"], d["pred"], labels=[0, 1]).ravel(); v.append(fp / (fp + tn))
    tfp11[m] = float(np.mean(v))
dcv, pt, pf = {}, {}, {}
for a, b in PAIRS:
    da = cv11[a] - cv11[b]; dcv[f"{a}-{b}"] = float(da.mean()); pt[f"{a}-{b}"], pf[f"{a}-{b}"] = t52(da)
OUT["E11"] = pairwise("bin", y6, P6, dcv, pt, pf)
OUT["E11"]["cv_mean"] = {m: float(cv11[m].mean()) for m in MODELS}
OUT["E11"]["cv_sd"] = {m: float(cv11[m].std(ddof=1)) for m in MODELS}
OUT["E11"]["cv_tfp"] = tfp11


# ---------------------------------------------------------------- Holm global sobre todos los contrastes por pares
allp = []
for lab in ["principal", "sin_ttl"]:
    for t in ["bin", "multi"]:
        for p in REF[lab][t]["pairs"]:
            allp += [(lab, t, p["par"], "mc", p["p_mc"]), (lab, t, p["par"], "t", p["p_t"])]
for t in ["bin", "multi"]:
    for p in OUT["E10"][t]["pairs"]: allp.append(("E10", t, p["par"], "mc", p["p_mc"]))
for p in OUT["E11"]["pairs"]: allp += [("E11", "bin", p["par"], "mc", p["p_mc"]), ("E11", "bin", p["par"], "t", p["p_t"])]
adj = multipletests([x[4] for x in allp], method="holm")[1]
OUT["holm_global"] = {"n": len(allp), "rows": [list(x[:4]) + [float(x[4]), float(a)] for x, a in zip(allp, adj)]}
gl = {(x[0], x[1], x[2], x[3]): a for x, a in zip(allp, adj)}
cambios = []
for t in ["bin", "multi"]:
    for p in REF["principal"][t]["pairs"]:
        v = regla(p["d0"], p["dcv"], gl[("principal", t, p["par"], "mc")] < .05, gl[("principal", t, p["par"], "t")] < .05, p["ci0"])
        cambios.append([t, p["par"], p["val_prefijada"], fav(v, *p["par"].split("-"), p["d0"])])
OUT["principal_holm_global"] = cambios

json.dump(OUT, open(os.environ.get("OUTJSON", "analisis_revision.json"), "w"), indent=1, default=float)
print("ok")
