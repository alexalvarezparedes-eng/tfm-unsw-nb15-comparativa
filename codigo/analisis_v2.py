"""Análisis de los experimentos añadidos en la revisión (E2b, E6-E9) y análisis de sensibilidad estadístico.
Lee los registros de UNSW_RES (escenario principal), UNSW_RES_SINTTL (E8) y UNSW_RES_V2 (E2b) y escribe
analisis_v2.json con todas las cifras citadas en los apartados 5.3 y 5.4."""
import os, json, pickle, itertools, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import matthews_corrcoef, f1_score, confusion_matrix, roc_curve, accuracy_score, recall_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from common import *

R1 = os.environ.get("UNSW_RES", "/home/claude/res")
R8 = os.environ.get("UNSW_RES_SINTTL", "/home/claude/res_sinttl")
R2 = os.environ.get("UNSW_RES_V2", "/home/claude/res_v2")
PAIRS = list(itertools.combinations(MODELS, 2)); MDI = 0.02
def mm(t, y, p): return matthews_corrcoef(y, p) if t == "bin" else f1_score(y, p, average="macro")
def fm(t, y, p):
    """Versión rápida (matriz de confusión con bincount) para el bootstrap; coincide con mm."""
    k = 2 if t == "bin" else 10
    cm = np.bincount(y.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).reshape(k, k).astype(float)
    if t == "bin":
        tn, fp, fn, tp = cm.ravel(); den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return 0.0 if den == 0 else (tp * tn - fp * fn) / den
    tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f1.mean()
def load(path): return pickle.load(open(path, "rb"))
OUT = {}

# ---------------------------------------------------------------- comparativa completa (regla prefijada + sensibilidad)
def comparativa(R, label):
    res = {}
    rng = np.random.default_rng(2026)
    for t in ["bin", "multi"]:
        preds = {m: [load(f"{R}/e3/test_{m}_{t}_{s}.pkl") for s in range(5)] for m in MODELS}
        y = preds["LR"][0]["y"]; n = len(y)
        P = {m: [d["proba"].argmax(1) for d in preds[m]] for m in MODELS}
        test = {m: [mm(t, y, p) for p in P[m]] for m in MODELS}
        extra = {}
        if t == "bin":
            te_ = pd.read_pickle(f"{R}/test.pkl"); n254 = ((te_.attack_cat == "Normal") & (te_.sttl == 254)).to_numpy()
            for m in MODELS:
                tfp = []
                for p in P[m]:
                    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel(); tfp.append(fp / (fp + tn))
                extra[m] = {"TFP": float(np.mean(tfp)), "TFP_sd": float(np.std(tfp, ddof=1)),
                            "FA_normal254": float(np.mean([p[n254].mean() for p in P[m]]))}
        # 5x2cv
        cvm = {m: np.array([[mm(t, d["y"], d["pred"]) for d in (load(f"{R}/e3/cv_{m}_{t}_{r}_{k}.pkl") for k in range(2))] for r in range(5)]) for m in MODELS}
        idx = rng.integers(0, n, size=(1000, n))
        rows = []
        for a, b in PAIRS:
            # (i) regla prefijada: semilla 0
            ca, cb = P[a][0] == y, P[b][0] == y
            tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
            p_mc = mcnemar(tab, exact=False, correction=True).pvalue
            d0 = test[a][0] - test[b][0]
            bd0 = np.array([fm(t, y[i], P[a][0][i]) - fm(t, y[i], P[b][0][i]) for i in idx])
            # (ii) sensibilidad: media de 5 semillas, McNemar por semilla
            dmean = np.mean(test[a]) - np.mean(test[b])
            bdm = np.array([np.mean([fm(t, y[i], P[a][s][i]) for s in range(5)]) - np.mean([fm(t, y[i], P[b][s][i]) for s in range(5)]) for i in idx])
            p_mc_s = []
            for s in range(5):
                ca, cb = P[a][s] == y, P[b][s] == y
                tab = [[0, int((ca & ~cb).sum())], [int((~ca & cb).sum()), 0]]
                p_mc_s.append(mcnemar(tab, exact=False, correction=True).pvalue)
            pdiff = cvm[a] - cvm[b]; pbar = pdiff.mean(1, keepdims=True); s2 = ((pdiff - pbar) ** 2).sum(1)
            tstat = pdiff[0, 0] / np.sqrt(s2.mean()); p_t = 2 * stats.t.sf(abs(tstat), 5)
            fstat = (pdiff ** 2).sum() / (2 * s2.sum()); p_f = stats.f.sf(fstat, 10, 5)
            rows.append(dict(par=f"{a}-{b}", d0=d0, ci0=[np.percentile(bd0, 2.5), np.percentile(bd0, 97.5)], p_mc=p_mc,
                             dcv=float(pdiff.mean()), p_t=p_t, dmean=dmean, cim=[np.percentile(bdm, 2.5), np.percentile(bdm, 97.5)],
                             p_mc_s=p_mc_s, p_f=p_f))
        df = pd.DataFrame(rows)
        df["p_mc_h"] = multipletests(df.p_mc, method="holm")[1]
        df["p_t_h"] = multipletests(df.p_t, method="holm")[1]
        df["p_f_h"] = multipletests(df.p_f, method="holm")[1]
        ps = np.array(df.p_mc_s.tolist()); df["p_mc_s_h_max"] = np.max([multipletests(ps[:, s], method="holm")[1] for s in range(5)], axis=0)
        def regla(dt, dc, s1, s2, ci):
            if abs(dt) < MDI or abs(dc) < MDI: return "Empate"
            if s1 and s2 and (ci[0] > 0 or ci[1] < 0): return "Relevante"
            if s1 or s2: return "No concluyente"
            return "Empate"
        df["val_prefijada"] = [regla(r.d0, r.dcv, r.p_mc_h < .05, r.p_t_h < .05, r.ci0) for r in df.itertuples()]
        df["val_sens"] = [regla(r.dmean, r.dcv, (r.cim[0] > 0 or r.cim[1] < 0), r.p_f_h < .05, r.cim) for r in df.itertuples()]
        def fav(r, col):
            v = getattr(r, col)
            if v != "Relevante": return v
            a, b = r.par.split("-"); return f"Relevante a favor de {a if (r.d0 if col == 'val_prefijada' else r.dmean) > 0 else b}"
        df["val_prefijada"] = [fav(r, "val_prefijada") for r in df.itertuples()]
        df["val_sens"] = [fav(r, "val_sens") for r in df.itertuples()]
        res[t] = {"test_mean": {m: float(np.mean(test[m])) for m in MODELS}, "test_sd": {m: float(np.std(test[m], ddof=1)) for m in MODELS},
                  "test_s0": {m: float(test[m][0]) for m in MODELS}, "cv_mean": {m: float(cvm[m].mean()) for m in MODELS},
                  "cv_sd": {m: float(cvm[m].std(ddof=1)) for m in MODELS}, "extra": extra,
                  "pairs": json.loads(df.to_json(orient="records"))}
        if t == "multi":
            rec = {m: np.mean([recall_score(y, p, labels=range(10), average=None, zero_division=0) for p in P[m]], axis=0).tolist() for m in MODELS}
            res[t]["recall_fam"] = rec
    OUT[label] = res

comparativa(R1, "principal")
if os.path.exists(f"{R8}/e3/cv_MLP_multi_4_1.pkl"): comparativa(R8, "sin_ttl")

# ---------------------------------------------------------------- reproducción de E3-A frente a los registros entregados
rep = {}
for t in ["bin", "multi"]:
    ref = pd.read_csv(os.path.join(os.environ.get("UNSW_REF", "../registros"), f"e3_test_{t}.csv"))  # ejecución original
    for m in MODELS:
        for s in range(5):
            d = load(f"{R1}/e3/test_{m}_{t}_{s}.pkl"); v = mm(t, d["y"], d["proba"].argmax(1))
            r = float(ref[(ref.modelo == m) & (ref.semilla == s)]["MCC" if t == "bin" else "F1 macro"].iloc[0])
            rep[f"{m}_{t}_{s}"] = abs(v - r)
OUT["reproduccion_max_abs_dif"] = max(rep.values())

# ---------------------------------------------------------------- E6: umbral fijado en validación + oráculo + corrección de priores
def thr_fpr(y, s, f):
    neg = np.sort(s[y == 0]); return float(neg[int(np.ceil((1 - f) * len(neg))) - 1])
def thr_mcc(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    v = [matthews_corrcoef(y, s >= q) for q in qs]; return float(qs[int(np.argmax(v))])
def rates(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"MCC": matthews_corrcoef(y, pred), "TFP": fp / (fp + tn), "TD": tp / (tp + fn)}
e6 = {}
meta = load(f"{R1}/e6/meta.pkl")
pred1 = {}  # predicciones en prueba con el umbral de TFP 1 % fijado en validación, por modelo y semilla
for m in MODELS:
    agg = {}
    for s in range(5):
        d = load(f"{R1}/e6/{m}_{s}.pkl")
        for name, th in [("0,5", 0.5), ("MCC val", thr_mcc(d["yv"], d["pv"])), ("TFP 5 % val", thr_fpr(d["yv"], d["pv"], 0.05)), ("TFP 1 % val", thr_fpr(d["yv"], d["pv"], 0.01))]:
            rv = rates(d["yv"], d["pv"] >= th); rt = rates(d["yt"], d["pt"] >= th)
            for k, v in rv.items(): agg.setdefault((name, "val", k), []).append(v)
            for k, v in rt.items(): agg.setdefault((name, "test", k), []).append(v)
            agg.setdefault((name, "thr", "u"), []).append(th)
            if name == "TFP 1 % val": pred1.setdefault(m, []).append((d["pt"] >= th).astype(np.int8)); ytest6 = d["yt"]
        # TFP sobre flujos normales por valor de sttl (umbral 0,5), validación y prueba
        for part, yy, ss, st, fam in [("val", d["yv"], d["pv"], meta["val_sttl"], meta["val_fam"]), ("test", d["yt"], d["pt"], meta["test_sttl"], meta["test_fam"])]:
            for g in [31, 62, 254]:
                msk = (fam == "Normal") & (st == g)
                agg.setdefault(("sttl", part, str(g)), []).append(float((ss[msk] >= 0.5).mean()) if msk.sum() else np.nan)
                agg.setdefault(("sttl_n", part, str(g)), []).append(int(msk.sum()))
            fp = (yy == 0) & (ss >= 0.5)
            agg.setdefault(("fp254", part, "share"), []).append(float((st[fp] == 254).mean()))
    e6[m] = {"|".join(k): [float(np.nanmean(v)), float(np.nanstd(v, ddof=1))] for k, v in agg.items()}
OUT["e6"] = e6
# bootstrap pareado de la diferencia de MCC (media de 5 semillas) entre pares con el umbral de TFP 1 %
rng6 = np.random.default_rng(2026); n6 = len(ytest6); idx6 = rng6.integers(0, n6, size=(1000, n6))
e6p = {}
for a, b in PAIRS:
    bd = np.array([np.mean([fm("bin", ytest6[i], pred1[a][s][i]) for s in range(5)]) - np.mean([fm("bin", ytest6[i], pred1[b][s][i]) for s in range(5)]) for i in idx6])
    dd = np.mean([fm("bin", ytest6, p) for p in pred1[a]]) - np.mean([fm("bin", ytest6, p) for p in pred1[b]])
    e6p[f"{a}-{b}"] = [float(dd), float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
OUT["e6_pares_tfp1"] = e6p
# oráculo en prueba (no desplegable) y corrección de priores (Saerens et al., 2002) sobre E3-A
orc = {}
prior_tr = json.load(open(f"{R1}/e1.json"))["attack_rate_dev"]
for m in MODELS:
    o = {}
    for s in range(5):
        d = load(f"{R1}/e3/test_{m}_bin_{s}.pkl"); y = d["y"]; sc = d["proba"][:, 1].astype(float)
        fpr, tpr, th = roc_curve(y, sc)
        for f in (0.01, 0.05): o.setdefault(f"TD@TFP{int(f*100)}", []).append(float(np.interp(f, fpr, tpr)))
        o.setdefault("MCC_oraculo", []).append(max(matthews_corrcoef(y, sc >= q) for q in np.quantile(sc, np.linspace(0.02, 0.98, 97))))
        # EM de Saerens: estima la proporción de ataques en prueba sin usar etiquetas
        pi = prior_tr
        for _ in range(200):
            w1 = pi / prior_tr; w0 = (1 - pi) / (1 - prior_tr)
            post = w1 * sc / (w1 * sc + w0 * (1 - sc)); new = post.mean()
            if abs(new - pi) < 1e-7: break
            pi = new
        o.setdefault("prior_estimado", []).append(float(pi))
        o.setdefault("MCC_corr_prior", []).append(matthews_corrcoef(y, post >= 0.5))
        tn, fp, fn, tp = confusion_matrix(y, post >= 0.5).ravel(); o.setdefault("TFP_corr_prior", []).append(fp / (fp + tn))
    orc[m] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in o.items()}
OUT["oraculo"] = orc
OUT["prior_test_real"] = json.load(open(f"{R1}/e1.json"))["attack_rate_test"]

# ---------------------------------------------------------------- E7
if os.path.exists(f"{R1}/e7.json"): OUT["e7"] = json.load(open(f"{R1}/e7.json"))

# ---------------------------------------------------------------- E9: sensibilidad a la limpieza y protocolo de la literatura
raw_tr, raw_te = load_raw(); F = feature_cols(raw_te)
dev = pd.read_pickle(f"{R1}/dev.pkl")
kdev = set(map(tuple, dev[F].astype(str).to_numpy()))
in_dev = np.array([tuple(r) in kdev for r in raw_te[F].astype(str).to_numpy()])
e9 = {"n_raw": int(len(raw_te)), "n_raw_sin_solape": int((~in_dev).sum())}
for t in ["bin", "multi"]:
    for m in MODELS:
        v_raw, v_ns, acc = [], [], []
        for s in range(5):
            d = load(f"{R1}/e3/test_{m}_{t}_{s}.pkl"); y = xy(raw_te, t)[1]; p = d["proba_raw"].argmax(1)
            v_raw.append(mm(t, y, p)); v_ns.append(mm(t, y[~in_dev], p[~in_dev])); acc.append(accuracy_score(y, p))
        e9[f"devlimpio_{m}_{t}"] = {"raw": float(np.mean(v_raw)), "sin_solape": float(np.mean(v_ns)), "acc_raw": float(np.mean(acc))}
        f = f"{R1}/e9/raw_{m}_{t}.pkl"
        if os.path.exists(f):
            d = load(f); p = d["proba"].argmax(1)
            e9[f"literatura_{m}_{t}"] = {"metric": float(mm(t, d["y"], p)), "acc": float(accuracy_score(d["y"], p)), "fit": d["fit"]}
OUT["e9"] = e9

# ---------------------------------------------------------------- E2b
if os.path.exists(f"{R2}/e3/test_MLP_multi_4.pkl"):
    e2b = {}
    for t in ["bin", "multi"]:
        for m in MODELS:
            r1 = load(f"{R1}/e2_{m}_{t}.pkl"); r2 = load(f"{R2}/e2_{m}_{t}.pkl")
            tv = [mm(t, (d := load(f"{R2}/e3/test_{m}_{t}_{s}.pkl"))["y"], d["proba"].argmax(1)) for s in range(5)]
            e2b[f"{m}_{t}"] = {"params": {k.replace("clf__", ""): (v if not isinstance(v, (np.floating, float)) else float(v)) for k, v in r2["best_params"].items()},
                              "val_v1": r1["best_score"], "val_v2": r2["best_score"], "elapsed": r2.get("elapsed"),
                              "test_v2": float(np.mean(tv)), "test_v2_sd": float(np.std(tv, ddof=1)),
                              "test_v1": OUT["principal"][t]["test_mean"][m]}
    OUT["e2b"] = e2b

json.dump(OUT, open(f"{R1}/analisis_v2.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(json.dumps({k: (v if k in ("reproduccion_max_abs_dif", "prior_test_real") else "...") for k, v in OUT.items()}, indent=1))
