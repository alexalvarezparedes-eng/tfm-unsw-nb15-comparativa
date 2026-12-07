"""Recuento de duplicados exactos según su definición (apartado 6.2).

E1 (e1_preparacion.py) considera duplicado un registro idéntico a otro en los 42 atributos de entrada,
la familia de ataque (attack_cat) y la etiqueta binaria (label), sin el campo id. Morshed (2026) no tiene
en cuenta la familia de ataque. Este módulo cuenta los duplicados de las particiones oficiales sin limpiar
con tres definiciones, para mostrar que la diferencia entre ambas cifras procede solo de la definición:

  - e1:              atributos + attack_cat + label (definición de E1)
  - sin_attack_cat:  atributos + label (definición de Morshed, 2026)
  - solo_atributos:  atributos (vectores repetidos con independencia de la etiqueta)

Se añadió en la revisión final de la memoria y no interviene en ningún experimento ni en ninguna selección.
Escribe registros/duplicados.json en la carpeta indicada por UNSW_RES."""
import json
from common import *

tr, te = load_raw()
F = feature_cols(tr)
defs = {"e1": F + ["attack_cat", "label"],
        "sin_attack_cat": F + ["label"],
        "solo_atributos": F}
out = {}
for part, df in (("entrenamiento", tr), ("prueba", te)):
    n = len(df)
    out[part] = {"registros": n}
    for name, cols in defs.items():
        d = int(df.duplicated(subset=cols, keep="first").sum())
        out[part][name] = {"duplicados": d, "porcentaje": round(100 * d / n, 2)}
# Registros que comparten atributos y etiqueta binaria pero no familia: los que separan ambas definiciones.
out["diferencia_entrenamiento"] = out["entrenamiento"]["sin_attack_cat"]["duplicados"] - out["entrenamiento"]["e1"]["duplicados"]
out["diferencia_prueba"] = out["prueba"]["sin_attack_cat"]["duplicados"] - out["prueba"]["e1"]["duplicados"]
json.dump(out, open(f"{RES}/duplicados.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
