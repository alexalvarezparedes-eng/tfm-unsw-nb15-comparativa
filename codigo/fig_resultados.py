import pickle, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
FIG = os.environ.get("UNSW_FIG", "/home/claude/fig")
plt.rcParams["font.family"] = "DejaVu Sans"
A = pickle.load(open(f"{RES}/analisis.pkl", "rb"))
BLUE, ORANGE = "#2A7BD6", "#E07B39"
lab = ["Regresión\nlogística", "Random\nForest", "XGBoost", "Perceptrón\nmulticapa"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), dpi=200)
for ax, t, met in zip(axs, ["bin", "multi"], ["MCC", "F1 macro"]):
    df = A[t]["test_df"]
    for i, m in enumerate(MODELS):
        cv = A[t]["cvm"][m].ravel(); te = df[df.modelo == m][met].to_numpy()
        ax.scatter(np.full(10, i - 0.14) + np.linspace(-0.05, 0.05, 10), cv, s=24, color=BLUE, alpha=0.8, label="Validación cruzada 5×2 (10 evaluaciones)" if i == 0 else None, zorder=3)
        ax.scatter(np.full(5, i + 0.14) + np.linspace(-0.04, 0.04, 5), te, s=24, color=ORANGE, marker="D", alpha=0.85, label="Partición de prueba (5 semillas)" if i == 0 else None, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=11)
    ax.set_title(f"Tarea {'binaria' if t == 'bin' else 'multiclase'}: {met}", fontsize=13)
    ax.set_ylabel(met, fontsize=12); ax.grid(axis="y", color="#DDDDDD", lw=0.7); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=11)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(FIG + "/fig3_cv_prueba.png", facecolor="white")

fig, axs = plt.subplots(1, 2, figsize=(10, 5.3), dpi=200)
short = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Recon.", "Shellcode", "Worms"]
for ax, m in zip(axs, ["RF", "XGB"]):
    cm = np.array(A["multi"]["cms"][m], dtype=float); cmn = cm / cm.sum(1, keepdims=True) * 100
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            v = cmn[i, j]
            if v >= 0.5: ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color="white" if v > 55 else "#222222")
    ax.set_xticks(range(10)); ax.set_xticklabels(short, rotation=60, ha="right", fontsize=10.5)
    ax.set_yticks(range(10)); ax.set_yticklabels(short, fontsize=10.5)
    ax.set_xlabel("Clase predicha", fontsize=11); ax.set_ylabel("Clase real", fontsize=11)
    ax.set_title(NAMES[m], fontsize=13)
plt.tight_layout()
plt.savefig(FIG + "/fig4_confusion.png", facecolor="white")
