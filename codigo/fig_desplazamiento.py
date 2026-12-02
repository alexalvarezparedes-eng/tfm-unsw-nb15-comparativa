"""Figura del diagnóstico de desplazamiento: composición de los flujos normales según sttl en desarrollo y prueba (E7)
y tasa de falsos positivos de cada grupo en validación y prueba con umbral 0,5 (E6, media de 5 semillas)."""
import os, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
FIG = os.environ.get("UNSW_FIG", "/home/claude/fig")
plt.rcParams["font.family"] = "DejaVu Sans"
A = json.load(open(f"{RES}/analisis_v2.json"))
BLUE, ORANGE, GREY = "#2A7BD6", "#E07B39", "#9A9A9A"
G = ["31", "62", "254"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=200, gridspec_kw={"width_ratios": [1, 1.6]})
ax = axs[0]
dv = [A["e7"]["sttl_dev"][g]["Normal"] for g in G]; tv = [A["e7"]["sttl_test"][g]["Normal"] for g in G]
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w/2, dv, w, color=BLUE, label="Desarrollo"); b2 = ax.bar(x + w/2, tv, w, color=ORANGE, label="Prueba")
for b, v in list(zip(b1, dv)) + list(zip(b2, tv)):
    ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v*100:.1f} %".replace(".", ","), ha="center", fontsize=9.5)
ax.set_xticks(x); ax.set_xticklabels([f"sttl = {g}" for g in G], fontsize=11)
ax.set_ylabel("Proporción de los flujos normales", fontsize=11); ax.set_ylim(0, 0.85)
ax.set_title("Flujos normales según sttl", fontsize=12.5); ax.legend(frameon=False, fontsize=10)
ax = axs[1]
lab = ["Regresión\nlogística", "Random\nForest", "XGBoost", "Perceptrón\nmulticapa"]
xx = np.arange(4); w = 0.2
for k, (g, col) in enumerate([("62", GREY), ("254", BLUE)]):
    v = [A["e6"][m][f"sttl|val|{g}"][0] for m in MODELS]; t = [A["e6"][m][f"sttl|test|{g}"][0] for m in MODELS]
    off = (k - 0.5) * 2 * w
    ax.bar(xx + off - w/2, v, w, color=col, alpha=0.45, label=f"sttl = {g}, validación")
    ax.bar(xx + off + w/2, t, w, color=col, label=f"sttl = {g}, prueba")
ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=10.5)
ax.set_ylabel("Tasa de falsos positivos (umbral 0,5)", fontsize=11); ax.set_ylim(0, 0.85)
ax.set_title("Falsas alarmas sobre flujos normales", fontsize=12.5); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
for a in axs:
    a.grid(axis="y", color="#DDDDDD", lw=0.7); a.set_axisbelow(True)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG + "/fig6_desplazamiento.png", facecolor="white")
