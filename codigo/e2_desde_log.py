"""Reconstruye los ficheros e2_<modelo>_<tarea>.pkl a partir de e2.log (configuración seleccionada y puntuación),
para reproducir E3-E5 sin repetir la búsqueda. La búsqueda completa se repite con e2_ajuste.py."""
import sys, re, pickle, numpy as np
from common import *
src = sys.argv[1] if len(sys.argv) > 1 else "../registros/e2.log"
for line in open(src):
    key, el, score, params = line.split(" ", 3)
    bp = eval(params, {"np": np})
    pickle.dump({"best_params": bp, "best_score": float(score), "elapsed": float(el), "from_log": True}, open(f"{RES}/e2_{key}.pkl", "wb"))
    print(key, bp)
