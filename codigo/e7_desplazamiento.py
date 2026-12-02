"""E7: diagnóstico del desplazamiento entre la partición de desarrollo y la de prueba (validación adversarial).
Un clasificador XGBoost de configuración fija aprende a distinguir flujos de desarrollo (0) y de prueba (1);
un AUC próximo a 0,5 indica distribuciones indistinguibles. Se evalúa con validación cruzada estratificada de
5 pliegues sobre todos los flujos y solo sobre los normales, con todos los atributos y sin los de tiempo de vida,
y se registra la importancia por ganancia de los atributos."""
import json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from common import *
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
U = pd.concat([dev.assign(_p=0), te.assign(_p=1)], ignore_index=True)
F = [c for c in U.columns if c not in ("attack_cat", "label", "_p")]
out = {}
for subset in ["todos", "normal"]:
    D = U if subset == "todos" else U[U.attack_cat == "Normal"]
    for cols_name, cols in [("todos", F), ("sin_ttl", [c for c in F if c not in TTL])]:
        X = D[cols].copy()
        for c in CAT: X[c] = X[c].astype("category")
        clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=2,
                            enable_categorical=True, random_state=0, eval_metric="logloss")
        cvp = cross_val_predict(clf, X, D._p, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
        auc = roc_auc_score(D._p, cvp)
        clf.fit(X, D._p)
        g = pd.Series(clf.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
        g = (g / g.sum()).round(4)
        out[f"{subset}|{cols_name}"] = {"n": int(len(D)), "auc": float(auc), "top_gain": g.head(8).to_dict()}
        print(subset, cols_name, len(D), round(auc, 4), g.head(5).to_dict(), flush=True)
# distribución de sttl por partición y familia
def dist(d):
    v = d.sttl.where(d.sttl.isin([31, 62, 254]), -1).map({31: "31", 62: "62", 254: "254", -1: "otros"})
    return pd.crosstab(d.attack_cat, v, normalize="index").reindex(FAMILIES).round(4)
out["sttl_dev"] = dist(dev).to_dict(); out["sttl_test"] = dist(te).to_dict()
json.dump(out, open(f"{RES}/e7.json", "w"), indent=1, ensure_ascii=False)
