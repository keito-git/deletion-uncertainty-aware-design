"""Figure 1 (method overview), drawn with matplotlib. Layout follows the 'framework/pipeline' pattern of the
topconf-paper-figure-gallery (left-to-right modules, light fills with dark headers, numbered stages).
The bottom strip shows the worked example of one VS observer pair (413.5 / 423.5 nm, eps = 3 nm); the cell
pattern (which backgrounds separate the pair) is copied from fig1_example.py output, not invented."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
C = {"in": ("#EEF2F7", "#5B6B82"), "model": ("#E8F1FB", "#0F4D92"), "s1": ("#FDF1E6", "#C2671B"),
     "s2": ("#EAF5EC", "#2E7D4F"), "s3": ("#F1ECF8", "#6A4C9C")}
fig = plt.figure(figsize=(7.0, 2.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

def module(x, y, w, h, key, title, lines, num=None):
    fc, ec = C[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
    ax.add_patch(FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle="round,pad=0,rounding_size=1.2", fc=ec, ec=ec, lw=1.0))
    ax.add_patch(Rectangle((x, y + h - 4.2), w, 1.6, fc=ec, ec=ec, lw=0))
    t = (f"({num}) " if num else "") + title
    ax.text(x + w / 2, y + h - 2.1, t, ha="center", va="center", color="white", fontsize=7.4, weight="bold")
    for i, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 7.0 - i * 3.3, s, ha="center", va="center", fontsize=6.6, color="#222222")

def arrow(x0, y0, x1, y1, col="#555555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=col))

Y, H, W = 21.5, 20.5, 17.0
xs = [1.0, 21.3, 41.6, 61.9, 82.2]
module(xs[0], Y, W, H, "in", "Measured spectra", ["wing patches $X$", "grouped by genus $G$", "natural backgrounds", "candidate pool $X\\setminus D$"])
module(xs[1], Y, W, H, "model", "Observer model", ["target $\\theta$ (SWS1 peak)", "coupled $\\phi=f(\\theta)$", "RNL contrast $\\Delta S$", "top choice $c_{\\theta}(b;X)$"])
module(xs[2], Y, W, H, "s1", "Identifiability", ["$P_{\\mathrm{sep}}$ of nearby pairs", "placement vs extra cue", "fixed vs coupled $\\phi$", "UVS / VS ratio"], 1)
module(xs[3], Y, W, H, "s2", "Deletion-aware", ["cover (pair, $D$) elements", "$|D|\\leq d$ genera lost", "greedy + lazy constraints", "guarantee level $L(B)$"], 2)
module(xs[4], Y, W, H, "s3", "Uncertainty-aware", ["observers $(\\theta,\\phi)$", "$\\phi\\in\\Phi$ unknown", "pairs across $\\phi$", "exact over $\\Phi$"], 3)
for i in range(4):
    arrow(xs[i] + W + 0.2, Y + H / 2, xs[i + 1] - 0.2, Y + H / 2)

# bottom strip: worked example
ax.add_patch(FancyBboxPatch((1.0, 1.0), 97.4, 17.5, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#9AA5B1", lw=0.8, ls=(0, (3, 2))))
ax.text(2.2, 16.6, "Example: two VS observers (SWS1 at 413.5 and 423.5 nm); one cell per selected background", fontsize=6.8, color="#333333", va="center", style="italic")
SEP, SAME = "#0F4D92", "#D9D9D9"
import json, os
PAT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_pattern.json")))
panels = [("fixed $\\phi$, fixed-model design", PAT[0], "4/6 separated", 4.0, SEP),
          ("coupled $\\phi$, same design", PAT[1], "0/6: not identifiable", 36.0, "#C0392B"),
          ("coupled $\\phi$, uncertainty-aware design", PAT[2], "6/10 separated", 66.0, SEP)]
for title, cells, verdict, x0, vc in panels:
    ax.text(x0, 13.2, title, fontsize=6.5, va="center", color="#222222")
    for j, s in enumerate(cells):
        ax.add_patch(Rectangle((x0 + j * 2.9, 6.6), 2.6, 4.6, fc=SEP if s else SAME, ec="white", lw=0.6))
    ax.text(x0, 3.8, verdict, fontsize=6.6, va="center", color=vc, weight="bold")
ax.add_patch(Rectangle((66.0, 15.6), 2.0, 2.0, fc=SEP, ec="none")); ax.text(68.6, 16.6, "different top patches", fontsize=6.2, va="center")
ax.add_patch(Rectangle((84.0, 15.6), 2.0, 2.0, fc=SAME, ec="none")); ax.text(86.6, 16.6, "same top patch", fontsize=6.2, va="center")
for x_from, x_to in ((xs[2] + W / 2, 14.0), (xs[3] + W / 2, 45.0), (xs[4] + W / 2, 78.0)):
    pass
OUT = "output/"
fig.savefig(OUT + "fig_overview.pdf"); fig.savefig(OUT + "fig_overview.png", dpi=300)
