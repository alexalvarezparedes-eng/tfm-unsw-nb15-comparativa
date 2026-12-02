"""Protocolo A de E3 para un solo modelo, tarea y semilla (ejemplo representativo, Figura 4).
Uso: python e3_un_modelo.py XGB bin 0"""
import sys, time, pickle, numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, f1_score, confusion_matrix, average_precision_score
from common import *

m, t, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
bp = pickle.load(open(f"{RES}/e2_{m}_{t}.pkl", "rb"))["best_params"]
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
Xtr, ytr = xy(dev, t); Xte, yte = xy(te, t)
num = [c for c in Xtr.columns if c not in CAT]
p = pipe(m, t, num, s, bp)
if m in ("RF", "XGB"): p.set_params(clf__n_jobs=2)
print(f"Escenario: protocolo A | modelo={NAMES[m]} | tarea={t} | semilla={s}")
print(f"Entrenamiento: {len(ytr):,} flujos (desarrollo) | Prueba: {len(yte):,} flujos".replace(",", " "))
print("Configuración (E2):", {k.replace('clf__', ''): (round(float(v), 4) if isinstance(v, float) else v) for k, v in bp.items()})
t0 = time.time(); p.fit(Xtr, ytr); ft = time.time() - t0
t0 = time.time(); pr = p.predict_proba(Xte); it = time.time() - t0
pred = pr.argmax(1)
tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
print(f"Tiempo de entrenamiento: {ft:.1f} s | inferencia: {1000 * it / len(yte) * 1000:.1f} ms / 1 000 flujos")
print(f"Matriz de confusión: VP={tp} FN={fn} FP={fp} VN={tn}")
print(f"MCC={matthews_corrcoef(yte, pred):.4f}  F1={f1_score(yte, pred):.4f}  "
      f"TFP={fp / (fp + tn):.4f}  AP={average_precision_score(yte, pr[:, 1]):.4f}")
