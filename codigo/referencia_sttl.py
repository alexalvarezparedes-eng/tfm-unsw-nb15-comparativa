"""Referencia de un solo atributo (apartado 5.3.6): clasifica como ataque los flujos cuyo valor de sttl tiene una
proporción de ataques superior al 50 % en la partición de desarrollo, y evalúa la regla en el desarrollo y en la prueba.
Se calculó después de observar los resultados de E5 y no interviene en ninguna selección."""
import json, pandas as pd
from sklearn.metrics import matthews_corrcoef, recall_score
from common import *
dev = pd.read_pickle(f"{RES}/dev.pkl"); te = pd.read_pickle(f"{RES}/test.pkl")
tasa = dev.groupby("sttl")["label"].mean()
valores = sorted(int(v) for v in tasa[tasa > 0.5].index)
out = {"valores_sttl": valores}
for nombre, df in (("desarrollo", dev), ("prueba", te)):
    y = df["label"].to_numpy(); p = df["sttl"].isin(valores).astype(int).to_numpy()
    out[nombre] = {"mcc": float(matthews_corrcoef(y, p)), "td": float(recall_score(y, p)),
                   "tfp": float(((p == 1) & (y == 0)).sum() / (y == 0).sum())}
json.dump(out, open(f"{RES}/referencia_sttl.json", "w"), indent=1)
print(json.dumps(out, indent=1))
