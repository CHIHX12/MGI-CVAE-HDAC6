"""Fig. 1, redrawn: three stages, short labels, right-angled connectors only, no overlapping elements.
Detail belongs in the caption, not in the boxes.  Output: response/Fig1_workflow.{png,pdf} at 1200 dpi."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{P}/response"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.bbox": "tight"})
C = {"data": ("#dceaf7", "#2f6db5"), "model": ("#dff0e2", "#3d8b40"),
     "phys": ("#fdeacf", "#d9822b"), "filt": ("#ededed", "#707070")}
W, H = 13.4, 7.4
fig, ax = plt.subplots(figsize=(7.09, 7.09 * H / W))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
GREY = "#3d3d3d"

def fit(t, w, h, fs):
    """shrink the label until it fits inside the box with a margin; never let text cross the border"""
    r = fig.canvas.get_renderer()
    for _ in range(24):
        bb = t.get_window_extent(renderer=r).transformed(ax.transData.inverted())
        if bb.width <= w * 0.93 and bb.height <= h * 0.86: return
        fs -= 0.2; t.set_fontsize(fs)

def box(x, y, w, h, text, kind, fs=6.8, bold=False, dashed=False):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.10", fc=fc, ec=ec,
                                lw=1.0, ls=(0, (4, 2)) if dashed else "solid", zorder=2))
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=3, linespacing=1.5)
    fit(t, w, h, fs)

def arr(x1, y1, x2, y2, c=GREY):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=4,
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c, shrinkA=0, shrinkB=0, mutation_scale=9))

# ---------------------------------------------------------------- geometry
C1X, C1W = 0.15, 3.30
C2X, C2W = 4.55, 3.45
C3X, C3W = 9.55, 3.75
rows = [5.45, 4.30, 3.15, 2.00]; BH = 0.88

for cx, cw, t, col in ((C1X, C1W, "1  Data and features", "#2f6db5"),
                       (C2X, C2W, "2  MGI-CVAE (interaction-aware)", "#3d8b40"),
                       (C3X, C3W, "3  Post-generation, physics-guided", "#d9822b")):
    th = ax.text(cx + cw / 2, 6.95, t, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)
    fit(th, cw, 0.5, 8.0)

# ---------------------------------------------------------------- stage 1
box(C1X, rows[0], C1W, BH, "HDAC6 inhibitors\n5,810 curated compounds", "data")
box(C1X, rows[1], C1W, BH, "100,000 COCONUT\nnatural products (pseudo-labelled)", "data")
box(C1X, rows[2], C1W, BH, "2D molecular graph $G$\natom features + adjacency", "data")
box(C1X, rows[3], C1W, BH, "Interaction fingerprint $I$\n$E_\\mathrm{HB}$, $E_\\mathrm{vdW}$ (PDB 5EDU)", "data")
RAIL = C1X + C1W + 0.45
for y in rows:
    ax.plot([C1X + C1W, RAIL], [y + BH / 2, y + BH / 2], c=GREY, lw=1.0, zorder=1)
ax.plot([RAIL, RAIL], [rows[3] + BH / 2, rows[0] + BH / 2], c=GREY, lw=1.0, zorder=1)
arr(RAIL, rows[0] + BH / 2, C2X, rows[0] + BH / 2)

# ---------------------------------------------------------------- stage 2
box(C2X, rows[0], C2W, BH, "Encoder\n$q_\\phi(z \\mid G, I, C)$", "model")
box(C2X + 0.85, rows[1] + 0.15, C2W - 1.70, BH - 0.30, "latent  $z$  (512-d)", "model", bold=True)
box(C2X, rows[2], C2W, BH, "Decoder\n$p_\\theta(G \\mid z, C)$", "model")
box(C2X, rows[3], C2W, BH, "Generated scaffolds", "model")
arr(C2X + C2W / 2, rows[0], C2X + C2W / 2, rows[1] + BH - 0.30 + 0.15)
arr(C2X + C2W / 2, rows[1] + 0.15, C2X + C2W / 2, rows[2] + BH)
arr(C2X + C2W / 2, rows[2], C2X + C2W / 2, rows[3] + BH)
box(C2X - 0.15, 0.62, C2W + 0.30, 0.82,
    "Training objective, Eq. (3)\nreconstruction + KL + critic $D_\\psi$ + diversity term",
    "model", fs=6.3, dashed=True)
ax.plot([C2X + C2W / 2, C2X + C2W / 2], [1.44, rows[3]], c="#3d8b40", lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.text(C2X + C2W / 2, 0.42, "activity enters as a condition, not as a loss term; no physics term in the loss",
        ha="center", va="center", fontsize=6.0, style="italic", color="#555")

# ---------------------------------------------------------------- stage 3
box(C3X, rows[0], C3W, BH, "ZBG substitution to N / O / S\n(HSAB-guided)", "phys")
box(C3X, rows[1], C3W, BH, "Filters: p$IC_{50}$, LogBB,\nsynthetic accessibility, CNS criteria", "filt")
box(C3X, rows[2], C3W, BH, "Re-scoring with the validated\nconsensus predictor", "filt")
box(C3X, rows[3], C3W, BH, "Redocking:\ngeometric plausibility only", "phys")
for a, b in zip(rows[:-1], rows[1:]):
    arr(C3X + C3W / 2, a, C3X + C3W / 2, b + BH)
box(C3X + 0.30, 0.62, C3W - 0.60, 0.82, "Candidate hypotheses\n(not experimentally validated)", "phys", bold=True)
arr(C3X + C3W / 2, rows[3], C3X + C3W / 2, 1.44)
# scaffolds -> stage 3, right-angled, through empty space between the columns
MID = C2X + C2W + 0.45
ax.plot([C2X + C2W, MID], [rows[3] + BH / 2, rows[3] + BH / 2], c=GREY, lw=1.0, zorder=1)
ax.plot([MID, MID], [rows[3] + BH / 2, rows[0] + BH / 2], c=GREY, lw=1.0, zorder=1)
arr(MID, rows[0] + BH / 2, C3X, rows[0] + BH / 2)

# ---------------------------------------------------------------- legend
leg = [("input data / features", "data"), ("model component", "model"),
       ("physics-guided step", "phys"), ("filter / analysis", "filt")]
hs = [Line2D([], [], marker="s", ls="", mfc=C[k][0], mec=C[k][1], mew=1.0, ms=7.5, label=t) for t, k in leg]
ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=4, frameon=False,
          fontsize=6.8, handletextpad=0.4, columnspacing=1.8)
for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})):
    fig.savefig(f"{OUT}/Fig1_workflow{ext}", **kw)
print("wrote Fig1_workflow")
