"""Result figures for the draft v2 (figures4papers style, Times New Roman). Every number is parsed from logged outputs
copied into this folder: a_decomp.out, a_refspecies.out, s1_media.out, a_discrim.out, s4b_counts_eps3.out, s5e_counts_eps3.out."""
import re, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__))); OUT = "../"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7})
NAVY, RED, GREY, GOLD = "#0F4D92", "#D4685F", "#9AA5B1", "#E3A857"

# ---------- Figure: H1 (absolute separation rates by condition; 18 species) ----------
dec = open("a_decomp.out").read()
P = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"^(\w+)\s*: P\(sep\) UVS ([\d.]+) VS ([\d.]+)", dec, re.M)}
CI = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"log R (\w+):.*ratio CI ([\d.]+)-([\d.]+)", dec)}
ref = open("a_refspecies.out").read()
m = re.search(r"fixed443\.7 : UVS ([\d.]+) VS ([\d.]+) ratio ([\d.]+) \(CI ([\d.]+)-([\d.]+)\)", ref)
P["A2"] = (float(m.group(1)), float(m.group(2))); CI["A2"] = (float(m.group(4)), float(m.group(5)))
keys = ["A_fixed", "A2", "B_midpoint", "C_coupled", "D_droplet"]
labs = ["A\nfixed 413", "A$'$\nfixed 443.7", "B\nplaced", "C\ncoupled", "D\ndroplet only"]
sp = open("s1_media.out").read()
rows = re.findall(r"^(.+?)\s+(UVS|VS)\s+SWS1 \d+ (fixed|coupled)\s*: P\(sep\) ([\d.]+)", sp, re.M)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.75), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axs[0]; x = np.arange(len(keys)); w = 0.36
u = [P[k][0] for k in keys]; v = [P[k][1] for k in keys]
ax.bar(x - w/2, u, w, color=NAVY, label="UVS band"); ax.bar(x + w/2, v, w, color=RED, label="VS band")
for i, k in enumerate(keys):
    ax.text(x[i] - w/2, u[i] + 0.004, f"{u[i]:.3f}", ha="center", fontsize=5.8); ax.text(x[i] + w/2, v[i] + 0.004, f"{v[i]:.3f}", ha="center", fontsize=5.8)
    ax.text(x[i], 0.262, f"{u[i]/v[i]:.2f}" + r"$\times$" + f" [{CI[k][0]:.2f}, {CI[k][1]:.2f}]", ha="center", fontsize=6.0, color="#555555")
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel(r"$P_{\mathrm{sep}}$ (5 nm pairs)")
ax.set_ylim(0, 0.29); ax.set_xlim(-0.6, len(keys) - 0.4)
ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.93)); ax.set_title("(a) Separation rate by SWS2 condition", loc="left", fontsize=8.5)
ax = axs[1]
for grp, col, mk, dx in (("UVS", NAVY, "o", -0.07), ("VS", RED, "s", 0.07)):
    fx = {r[0]: float(r[3]) for r in rows if r[1] == grp and r[2] == "fixed"}; cp = {r[0]: float(r[3]) for r in rows if r[1] == grp and r[2] == "coupled"}
    for nm in fx: ax.plot([dx, 1 + dx], [fx[nm], cp[nm]], color=col, lw=0.5, alpha=0.45)
    ax.scatter([dx] * len(fx), list(fx.values()), s=9, color=col, marker=mk, zorder=3, label=f"{grp} species ({len(fx)})")
    ax.scatter([1 + dx] * len(cp), list(cp.values()), s=9, color=col, marker=mk, zorder=3)
ax.text(0, 0.252, "1.17" + r"$\times$" + ", $p$ = 0.001", ha="center", fontsize=6.3); ax.text(1, 0.252, "1.01" + r"$\times$" + ", $p$ = 0.55", ha="center", fontsize=6.3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Fixed", "Coupled"], fontsize=7); ax.set_ylim(0.10, 0.265); ax.set_xlim(-0.45, 1.45)
ax.set_ylabel(r"$P_{\mathrm{sep}}$"); ax.legend(frameon=False, fontsize=6.3, loc="lower center", ncol=2, columnspacing=0.8, handletextpad=0.2)
ax.set_title("(b) 18 species, own parameters", loc="left", fontsize=8.5)
fig.tight_layout(w_pad=1.5); fig.savefig(OUT + "fig_h1.pdf"); fig.savefig(OUT + "fig_h1.png", dpi=300); plt.close(fig)

# ---------- Figure: perceptual distance vs identifiability (single column) ----------
dis = open("a_discrim.out").read().split("coupled:")
def th(block): return np.array([[float(a), float(b), float(c)] for a, b, c in re.findall(r"theta (\d+): discrim ([\d.]+) P\(sep\) ([\d.]+)", block)])
DF, DC = th(dis[0]), th(dis[1])
fig, axs = plt.subplots(1, 2, figsize=(3.35, 1.6), sharey=True)
for ax, D, title in ((axs[0], DF, r"(a) Fixed SWS2, $\rho$ = 0.83"), (axs[1], DC, r"(b) Coupled SWS2, $\rho$ = 0.08")):
    uv = D[:, 0] < 390
    ax.scatter(D[uv, 1], D[uv, 2], s=11, color=NAVY, marker="o", label="UVS", lw=0)
    ax.scatter(D[~uv, 1], D[~uv, 2], s=11, color=RED, marker="s", label="VS", lw=0)
    ax.set_title(title, fontsize=7.5, loc="left"); ax.set_xlabel("Median RNL distance\namong patches", fontsize=7)
    ax.tick_params(labelsize=6.5)
axs[0].set_ylabel(r"$P_{\mathrm{sep}}$", fontsize=7.5); axs[0].set_ylim(0.05, 0.27)
axs[0].legend(frameon=False, fontsize=6.5, loc="upper left", handletextpad=0.1, borderaxespad=0.2)
fig.tight_layout(w_pad=0.6); fig.savefig(OUT + "fig_discrim.pdf"); fig.savefig(OUT + "fig_discrim.png", dpi=300); plt.close(fig)

# ---------- Figure: H3 violation counts (replaces Table 1) ----------
def cnt(txt, name, field):
    line = [l for l in txt.splitlines() if l.startswith(name)][0]
    return int(re.search(field + r" (\d+)/", line).group(1))
s4 = open("s4b_counts_eps3.out").read(); s5 = open("s5e_counts_eps3.out").read()
inc = [("Fixed-model\ndeletion-aware (6)", cnt(s4, "fixed SATURATE (6)", "all"), RED),
       ("+ redundancy\nfill (10)", cnt(s4, "fixed SATURATE + redundancy fill 10", "all"), RED),
       ("Redundancy\n(10)", cnt(s4, "fixed redundancy first 10", "all"), GREY),
       ("Redundancy\n(15)", cnt(s4, "fixed redundancy first 15", "all"), GREY),
       ("Uncertainty-\naware (10)", cnt(s4, "uncertainty-aware (10)", "all"), NAVY)]
def tot(name): return cnt(s5, name, "same-phi") + cnt(s5, name, "cross")
held = [("Fixed-model\ndeletion-aware (6)", tot("fixed SATURATE (6)"), RED),
        ("Redundancy\n(10)", tot("fixed redundancy first 10"), GREY),
        ("Uncertainty-\naware (10)", tot("uncertainty-aware (4 settings)"), NAVY),
        ("Redundancy\n(13)", tot("fixed redundancy first 13"), GREY),
        ("Uncertainty-\naware (13)", tot("uncertainty-aware dense (6 settings)"), NAVY)]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.6), gridspec_kw={"width_ratios": [1, 1]})
for ax, data, title in ((axs[0], inc, "(a) Settings used in the design (223,920 far pairs)"),
                        (axs[1], held, "(b) Five settings not used in any design (349,875 far pairs)")):
    x = np.arange(len(data)); vals = [d[1] for d in data]
    ax.bar(x, [max(v, 0.8) if v > 0 else 0 for v in vals], 0.6, color=[d[2] for d in data])
    ax.set_yscale("log"); ax.set_ylim(0.8, 3e4)
    for i, v in enumerate(vals):
        ax.text(x[i], (v if v > 0 else 0.8) * 1.25, f"{v:,}", ha="center", fontsize=6.8, color=NAVY if v <= 2 else "#222222", weight="bold" if v <= 2 else "normal")
    ax.set_xticks(x); ax.set_xticklabels([d[0] for d in data], fontsize=6.3); ax.set_ylabel("Far pairs that lose\nthe guarantee", fontsize=7)
    ax.set_title(title, loc="left", fontsize=8)
fig.tight_layout(w_pad=1.2); fig.savefig(OUT + "fig_h3.pdf"); fig.savefig(OUT + "fig_h3.png", dpi=300); plt.close(fig)
print("inc", [(d[0].replace(chr(10), ' '), d[1]) for d in inc]); print("held", [(d[0].replace(chr(10), ' '), d[1]) for d in held])
