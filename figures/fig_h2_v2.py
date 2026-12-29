"""Figure 3 draft (H2): Euploea reversal (recomputed) + backgrounds needed (Q11 S1/10.4) + exact optima (Q12 sec.14)."""
"""Euploea reversal example (Q11 section 9), recomputed from data: for each design and background,
the winning genus of observers 413.75 and 424.00 nm with all genera vs with Euploea removed."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from clean_lib import KM
gn = np.array(sorted(KM.guniq)); TH = KM.THETAS
a, c = int(np.argmin(np.abs(TH - 413.75))), int(np.argmin(np.abs(TH - 424.00)))
designs = {"Redundancy": ["RedSoil", "Quartzite", "BlueDalmatianJasper"], "Deletion-aware": ["BlueDalmatianJasper", "Siltstone", "EucalyptusDryBark"]}
def bidx(nm): return [i for i, n in enumerate(KM.names) if n.split(":")[1] == nm][0]
eu = KM.guniq["Euploea"]; rows = []
for dname, bl in designs.items():
    for nm in bl:
        bi = bidx(nm)
        for cond, alive in (("all genera", np.ones(len(KM.GID), bool)), ("Euploea lost", KM.GID != eu)):
            wa = int(np.where(alive, KM.utils_for(bi, a), -np.inf).argmax()); wc = int(np.where(alive, KM.utils_for(bi, c), -np.inf).argmax())
            rows.append((dname, nm, cond, gn[KM.GID[wa]], gn[KM.GID[wc]], wa != wc))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "pdf.fonttype": 42, "font.size": 8, "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, RED = "#0F4D92", "#D4685F"
fig = plt.figure(figsize=(7.0, 2.35)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.7)
for k, (dname, bl) in enumerate(designs.items()):
    ax = fig.add_subplot(gs[0, k]); sub = [r for r in rows if r[0] == dname]
    for j, cond in enumerate(("all genera", "Euploea lost")):
        for i, nm in enumerate(bl):
            r = [x for x in sub if x[1] == nm and x[2] == cond][0]
            ax.add_patch(plt.Rectangle((j, -i), 1, 1, color=NAVY if r[5] else "#F1C7C3", ec="white", lw=1.5))
            txt = f"{r[3]} /\n{r[4]}" if r[5] else f"both:\n{r[3]}"
            ax.text(j + 0.5, -i + 0.5, txt, ha="center", va="center", fontsize=6.2, style="italic", color="white" if r[5] else "black")
    ax.set_xlim(0, 2); ax.set_ylim(-len(bl) + 1, 1); ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["All genera", r"$\it{Euploea}$ lost"], fontsize=7)
    ax.set_yticks([-i + 0.5 for i in range(len(bl))]); import re; ax.set_yticklabels([" ".join(re.findall("[A-Z][a-z]*", n)).replace(" ", "\n", 1) if len(re.findall("[A-Z][a-z]*", n)) > 2 else " ".join(re.findall("[A-Z][a-z]*", n)) for n in bl], fontsize=6.5); ax.tick_params(length=0)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    ax.set_title(f"({'ab'[k]}) {dname} design", fontsize=8.5, loc="left")
ax = fig.add_subplot(gs[0, 2])
labels = [r"$\varepsilon$=1" + "\n" + r"$L\geq2$", r"$\varepsilon$=3" + "\n" + r"$L\geq2$", r"$\varepsilon$=5" + "\n" + r"$L\geq2$", r"$\varepsilon$=3" + "\n" + r"$L\geq3$", r"$\varepsilon$=5" + "\n" + r"$L\geq3$"]
sat = np.array([26, 6, 4, 8, 5]); red = np.array([33, 9, 5, 12, 7]); x = np.arange(5); w = 0.38
ax.bar(x - w/2, sat, w, color=NAVY, label="Deletion-aware"); ax.bar(x + w/2, red, w, color=RED, label="Redundancy")
for i in range(5): ax.text(x[i] - w/2, sat[i] + 0.6, str(sat[i]), ha="center", fontsize=6.5); ax.text(x[i] + w/2, red[i] + 0.6, str(red[i]), ha="center", fontsize=6.5)
opt = {1: 6, 2: 3}
for i, v in opt.items(): ax.plot([x[i] - w, x[i]], [v, v], color="black", lw=1.0)
ax.plot([], [], color="black", lw=1.0, label="Exact optimum")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.8); ax.set_ylabel("Backgrounds needed"); ax.set_ylim(0, 37)
ax.legend(frameon=False, fontsize=6.5, loc="upper right"); ax.set_title("(c) Backgrounds needed", fontsize=8.5, loc="left")
OUT = "output/"
fig.savefig(OUT + "fig_h2.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig_h2.png", dpi=300, bbox_inches="tight")
