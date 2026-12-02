import pickle, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
FIG = os.environ.get("UNSW_FIG", "/home/claude/fig")
plt.rcParams["font.family"] = "DejaVu Sans"
R = pickle.load(open(f"{RES}/analisis_e45.pkl", "rb"))["e5"]
KS = [1, 2, 3, 5, 10, 15, 20]; X = list(range(len(KS))) + [len(KS)]
COL = {"LR": "#7F7F7F", "RF": "#2A7BD6", "XGB": "#E07B39", "MLP": "#3A9E5C"}
MK = {"LR": "s", "RF": "o", "XGB": "D", "MLP": "^"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.9), dpi=200)
for ax, t, met in zip(axs, ["bin", "multi"], ["MCC", "F1 macro"]):
    for m in MODELS:
        r = R[f"{m}_{t}"]; y = [r["curve"][k] for k in KS] + [r["full_val"]]
        ax.plot(X, y, color=COL[m], marker=MK[m], ms=6, lw=1.4, label=NAMES[m])
        ks = r["kstar"]; xi = KS.index(ks) if ks in KS else len(KS); yi = y[xi]
        ax.scatter([xi], [yi], s=110, facecolors="none", edgecolors=COL[m], linewidths=1.6, zorder=4)
    ax.set_xticks(X); ax.set_xticklabels([str(k) for k in KS] + ["42\n(todos)"], fontsize=11)
    ax.set_xlabel("Número de atributos más importantes (k)", fontsize=11.5); ax.set_ylabel(f"{met} en validación", fontsize=11.5)
    ax.set_title(f"Tarea {'binaria' if t == 'bin' else 'multiclase'}", fontsize=13)
    ax.grid(axis="y", color="#DDDDDD", lw=0.7); ax.set_axisbelow(True); ax.tick_params(axis="y", labelsize=11)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(FIG + "/fig5_k_atributos.png", facecolor="white")
