"""Muestra de forma legible los recuentos registrados por e1_preparacion.py en e1.json (Figura 3)."""
import json
from common import RES
d = json.load(open(f"{RES}/e1.json"))
tr, te = dict(d["log"]["train"]), dict(d["log"]["test"])
print(f"{'Paso':42s}{'Entrenamiento':>15s}{'Prueba':>10s}")
for k in ["Registros iniciales", "Valores no finitos", "Duplicados exactos",
          "Vectores con etiquetas contradictorias", "Vectores presentes en desarrollo", "Registros finales"]:
    a = tr.get(k, "—"); b = te.get(k, "—")
    f = lambda v: f"{v:,}".replace(",", " ") if isinstance(v, int) else v
    print(f"{k:42s}{f(a):>15s}{f(b):>10s}")
print(f"Ajuste: {d['n_tun']} flujos | Estimación: {d['n_est']} flujos")
print(f"Proporción de ataques: desarrollo {d['attack_rate_dev']:.1%} | prueba {d['attack_rate_test']:.1%}")
