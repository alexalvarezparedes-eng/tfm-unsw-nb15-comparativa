import os, matplotlib; matplotlib.use("Agg")
FIG = os.environ.get("UNSW_FIG", "/home/claude/fig")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
BLUE, LIGHT, GREY, DARK = "#2A7BD6", "#E8EEF9", "#F1F1F1", "#222222"
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200); ax.set_xlim(0, 100); ax.set_ylim(-1, 59); ax.axis("off")
def box(x, y, w, h, title, sub, dark=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=BLUE if dark else LIGHT, ec="none"))
    c = "white" if dark else DARK
    ax.text(x + w/2, y + h*(0.62 if "\n" in title else 0.66), title, ha="center", va="center", color=c, fontsize=11, weight="bold")
    ax.text(x + w/2, y + h*(0.22 if "\n" in title else 0.30), sub, ha="center", va="center", color=c, fontsize=9.5, linespacing=1.3)
def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color="#444444", lw=1.4))
    if label: ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, ha="center", va="center", fontsize=8.5, color="#333333", style="italic", linespacing=1.2)
# fila superior: entrenamiento
box(1, 40, 20, 12, "Entrenamiento\noficial", "175 341 flujos\n(E9: sin limpiar)")
box(31, 40, 20, 12, "Desarrollo", "99 268 flujos\n(limpio)")
arrow(21, 46, 31, 46, "E1:\nlimpieza", ly=3.2)
box(62, 46, 36, 9, "Ajuste (25 %)", "24 817 · E2 y E2b: 30 config. × VC 3", dark=False)
box(62, 34.5, 36, 9, "Estimación (75 %)", "74 451 · E3-B y E8: VC 5×2", dark=False)
arrow(51, 47, 62, 50.5); arrow(51, 45, 62, 39)
ax.text(56.5, 56.5, "estratificada\npor familia", fontsize=8.5, ha="center", va="center", style="italic", color="#333333")
# entrenamiento final
box(30, 20, 22, 11, "Entrenamiento final", "desarrollo completo\n5 semillas (E3-A, E8)", dark=False)
arrow(41, 40, 41, 31)
ax.text(43, 35.5, "configuración\ncerrada en E2", fontsize=8.5, ha="left", va="center", style="italic", color="#333333")
# validación interna (E5, E6)
box(1, 20, 22, 11, "Validación interna", "desarrollo 80/20\nE5 y E6", dark=False)
arrow(33, 40, 16, 31)
# prueba
box(1, 3, 20, 12, "Prueba\noficial", "82 332 flujos\n(E9: sin limpiar)")
box(62, 3, 36, 12, "Prueba (limpia)", "52 418 flujos · evaluación principal\nE3-A y E5; diagnósticos E2b, E6, E8 y E9")
arrow(21, 9, 62, 9, "E1: limpieza y retirada de\n953 vectores presentes en desarrollo", ly=-3.6)
arrow(51, 25.5, 80, 15, "modelos entrenados", lx=7, ly=2.5)
ax.add_patch(FancyArrowPatch((80, 34.5), (80, 15.2), arrowstyle="-", color="#BBBBBB", lw=1.0, linestyle=(0, (3, 3))))
ax.text(81.5, 25, "sin contacto con\najuste ni estimación", fontsize=8.5, color="#666666", style="italic", va="center")
plt.savefig(FIG + "/fig2_protocolo.png", bbox_inches="tight", pad_inches=0.15, facecolor="white")
