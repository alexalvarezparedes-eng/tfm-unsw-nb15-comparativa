"""Referencia de la clase mayoritaria (apartado 5.3.6): clasificador que asigna a todo flujo la clase más
frecuente de la partición de desarrollo (Normal). Se añadió después de observar los resultados de E3 y no
interviene en ninguna selección. Sus métricas dependen solo de los recuentos de E1."""
import json, numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, matthews_corrcoef, f1_score, recall_score,
                             balanced_accuracy_score, average_precision_score, roc_auc_score)
from common import *
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
Z0, Z1 = np.zeros((len(dev), 1)), np.zeros((len(te), 1))
out = {}
# Tarea binaria
yd, yt = dev["label"].to_numpy(), te["label"].to_numpy()
cb = DummyClassifier(strategy="most_frequent").fit(Z0, yd)
p = cb.predict(Z1); s = cb.predict_proba(Z1)[:, list(cb.classes_).index(1)]
out["binaria"] = {"clase_predicha": int(cb.classes_[np.argmax(cb.class_prior_)]),
                  "exactitud": float(accuracy_score(yt, p)), "mcc": float(matthews_corrcoef(yt, p)),
                  "f1": float(f1_score(yt, p, zero_division=0)), "td": float(recall_score(yt, p, zero_division=0)),
                  "tfp": float(((p == 1) & (yt == 0)).sum() / (yt == 0).sum()),
                  "ap": float(average_precision_score(yt, s)), "auc_roc": float(roc_auc_score(yt, s))}
# Tarea multiclase
md, mt = dev["attack_cat"].to_numpy(), te["attack_cat"].to_numpy()
cm = DummyClassifier(strategy="most_frequent").fit(Z0, md); q = cm.predict(Z1)
out["multiclase"] = {"clase_predicha": str(q[0]), "exactitud": float(accuracy_score(mt, q)),
                     "exactitud_equilibrada": float(balanced_accuracy_score(mt, q)),
                     "f1_macro": float(f1_score(mt, q, average="macro", zero_division=0)),
                     "f1_ponderado": float(f1_score(mt, q, average="weighted", zero_division=0)),
                     "mcc": float(matthews_corrcoef(mt, q))}
json.dump(out, open(f"{RES}/referencia_mayoritaria.json", "w"), indent=1)
print(json.dumps(out, indent=1))
# Valores esperados en la prueba: binaria 0,644 / MCC 0 / AP 0,356 / AUC 0,5; multiclase F1 macro 0,078 / exact. equil. 0,100
