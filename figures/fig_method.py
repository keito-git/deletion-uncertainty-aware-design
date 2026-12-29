"""Figure 2 (method detail): (a) toy example of shared-candidate dependence (schematic, not data);
(b) deletion-aware cover with lazy constraint generation. Gallery 'framework' pattern; Times New Roman."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
NAVY, PINK, GREEN, ORANGE = "#0F4D92", "#F1C7C3", "#2E7D4F", "#C2671B"
fig = plt.figure(figsize=(7.0, 1.62)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 28); ax.axis("off")
# (a) toy grid
ax.text(1, 26.3, "(a) Two backgrounds depend on the same genus", fontsize=8, va="center", weight="bold")
cols = ["all genera", "genus $g$ lost"]
cells = {("$b_1$", 0): ("$x_g$ / $y$", 1), ("$b_1$", 1): ("both: $y$", 0), ("$b_2$", 0): ("$x_g$ / $z$", 1), ("$b_2$", 1): ("both: $z$", 0),
         ("$b_3$", 0): ("$u$ / $v$", 1), ("$b_3$", 1): ("$u$ / $v$", 1)}
x0, y0, cw, ch = 6.5, 4.0, 11.5, 5.2
for j, c in enumerate(cols): ax.text(x0 + j * cw + cw / 2, y0 + 3 * ch + 1.2, c, ha="center", fontsize=7)
for i, b in enumerate(["$b_1$", "$b_2$", "$b_3$"]):
    ax.text(x0 - 1.2, y0 + (2 - i) * ch + ch / 2, b, ha="right", va="center", fontsize=7.5)
    for j in range(2):
        t, s = cells[(b, j)]
        ax.add_patch(Rectangle((x0 + j * cw, y0 + (2 - i) * ch), cw - 0.5, ch - 0.5, fc=NAVY if s else PINK, ec="white"))
        ax.text(x0 + j * cw + cw / 2 - 0.25, y0 + (2 - i) * ch + ch / 2 - 0.25, t, ha="center", va="center", fontsize=6.8, color="white" if s else "black")
ax.text(x0 + cw, 1.6, "Cells: top choices of $\\theta$ / $\\theta'$; blue = separated", ha="center", fontsize=6.3, color="#444444")
ax.text(33.5, 16.5, "$\\{b_1,b_2\\}$ fails\nwhen $g$ is lost", fontsize=6.8, va="center", ha="left", color="#C0392B")
ax.text(33.5, 7.8, "$\\{b_1,b_3\\}$ survives:\n$b_3$ uses other genera", fontsize=6.8, va="center", ha="left", color=NAVY)
ax.plot([47.0, 47.0], [1.5, 26.5], color="#BBBBBB", lw=0.6)
# (b) loop
ax.text(48.5, 26.3, "(b) Deletion-aware cover with lazy constraints", fontsize=8, va="center", weight="bold")
def box(x, y, w, h, txt, ec, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.7, linespacing=1.15)
def arr(p, q, txt=None, off=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#555555"))
    if txt: ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, fontsize=6.2, ha="center", va="center", color="#444444")
box(49.0, 12.0, 14.0, 8.0, "Elements\n$u=(\\theta,\\theta',D)$\nfar pair, $|D|\\leq d$", "#5B6B82", "#EEF2F7")
box(67.0, 12.0, 14.0, 8.0, "Greedy cover of\nactive elements\n(add best $b$)", ORANGE, "#FDF1E6")
box(85.0, 12.0, 14.0, 8.0, "Oracle: scan all\n$(\\theta,\\theta',D)$ for\nuncovered ones", GREEN, "#EAF5EC")
box(67.0, 2.2, 32.0, 7.3, "No uncovered element: every far pair is separated\nunder every $|D|\\leq d$, so $L(B)\\geq d$ holds exactly", NAVY, "#E8F1FB")
arr((63.2, 16.0), (66.8, 16.0)); arr((81.2, 16.0), (84.8, 16.0))
ax.add_patch(FancyArrowPatch((92.0, 20.2), (74.0, 20.2), connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#555555"))
ax.text(83.0, 24.6, "add violated elements", fontsize=6.2, ha="center", color="#444444")
arr((92.0, 11.8), (92.0, 9.7), None)
ax.text(94.5, 10.7, "none", fontsize=6.2, color="#444444", va="center")
box(49.0, 2.2, 14.0, 7.3, "$S_b$: elements that\nbackground $b$ covers", "#5B6B82", "#FFFFFF")
arr((63.2, 7.5), (69.5, 11.8))
fig.savefig("../fig_method.pdf"); fig.savefig("../fig_method.png", dpi=300)
