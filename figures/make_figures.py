"""Every data figure and diagram of the talk (slides/PHR_Rotation_Exit_Talk.pdf): one PNG per slide figure.

Every plotted number is read from a result table of this repository (results/tables/) or from the PHR repository's
table; nothing is typed in. The diagrams (chromosome ends, how a PHR is called, the probe, the swap, ...) are drawn
here too. Each function names the slide it belongs to and the table it reads.

Run: conda run -n hw_core python figures/make_figures.py        (needs every result table; see README.md)
Out: results/figures/*.png (drawn at 100 px per inch of the slide box, saved at 2x)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as P                                     # noqa: E402

OUT = P.FIG
OUT.mkdir(parents=True, exist_ok=True)
T_PHR, T_FIRST, T_BENCH, T_WHY = P.RES / "phr", P.RES / "first_test", P.RES / "benchmark", P.RES / "why"
T_M6, T_M4 = P.RES / "models" / "iter6_v6_lcl", P.RES / "models" / "iter4_v6_lcl"
FINAL = "ag-glm-nb"                                   # the depth-aware readout ("the benchmark's readout")

# ---- look: white slides (Arial-like type, black titles, grey text); one hue per kind of DNA
INK, INK2, GRID, SURF = "#1b1b1b", "#595959", "#e4e2dc", "#ffffff"
UNIQ, DUP, PHR, SUBT, REP = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a", "#b3b1aa"
COPYA, COPYB = "#1b1b1b", "#eb6834"
ARM_P, ARM_Q = PHR, DUP        # p arm / q arm on the per-arm figure
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Arial", "DejaVu Sans"], "font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20,
    "xtick.labelsize": 19, "ytick.labelsize": 19, "legend.fontsize": 19, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor=SURF, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    from PIL import Image, ImageChops                 # trim blank margins left by invisible drawing axes
    im = Image.open(OUT / f"{name}.png").convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, SURF)).getbbox()
    if box:
        pad = 30
        im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.size[0]), min(box[3] + pad, im.size[1]))).save(OUT / f"{name}.png")
    print("wrote", OUT / f"{name}.png")


def bars(ax, labels, values, colors, fmt="{:.2f}", xlim=None, ref=None):
    """Horizontal bars, first label on top, value printed at the end of each bar."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.62, zorder=3)
    for yi, v in zip(y, values):
        ax.text(v + (xlim[1] if xlim else max(values)) * 0.015, yi, fmt.format(v), va="center", fontsize=20, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    if xlim:
        ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False)


def box(ax, x, y, w, h, fc, ec=None, lw=0, r=0.02, alpha=1, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw, alpha=alpha, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=2.5, style="-|>", ms=22, z=4, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z, linestyle=ls))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def chrom(ax, x, y, w, h, label, blocks, label_left=True):
    """A chromosome arm drawn as a rounded bar ending in a telomere cap at its right end; blocks = [(start, width, colour)]."""
    box(ax, x, y, w, h, "#ecebe6", r=h / 2)
    for s, bw, c in blocks:
        ax.add_patch(Rectangle((x + s, y), bw, h, fc=c, ec="none", zorder=3))
    ax.add_patch(Rectangle((x + w - 0.16, y), 0.16, h, fc="#7a7974", ec="none", zorder=4))
    ax.text(x - 0.15 if label_left else x + w + 0.15, y + h / 2, label, ha="right" if label_left else "left", va="center", fontsize=21)


def fig_ends():
    fig, ax = canvas(8.6, 6.8)
    rows = [("chr A", [(4.3, 0.9, PHR), (5.4, 0.6, DUP)]),
            ("chr B", [(4.5, 0.7, PHR), (5.3, 0.7, SUBT)]),
            ("chr C", [(4.9, 0.6, DUP), (5.6, 0.4, SUBT)]),
            ("chr D", [(4.2, 0.6, SUBT), (5.0, 1.0, PHR)])]
    for i, (lab, bl) in enumerate(rows):
        chrom(ax, 1.6, 5.3 - i * 1.05, 6.3, 0.55, lab, bl)
    ax.annotate("", xy=(7.9, 1.45), xytext=(5.7, 1.45), arrowprops=dict(arrowstyle="<->", color=INK2, lw=2))
    ax.text(7.9, 1.2, "subtelomere (last few hundred kb)", ha="right", va="top", fontsize=18, color=INK2)
    ax.text(7.95, 6.35, "telomere", ha="right", fontsize=19, color=INK2)
    save(fig, "ends_share")


def fig_phr_calling():
    """How a PHR is called: 5 kb windows from the telomere inwards; shared windows; stop after 4 unshared in a row."""
    fig, ax = canvas(8.6, 6.4)
    shared = [1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    n = len(shared)
    x0, w = 0.3, 0.55
    for i, s in enumerate(shared[::-1]):            # telomere on the right
        ax.add_patch(Rectangle((x0 + i * w, 4.2), w - 0.06, 1.0, fc=PHR if s else "#dddcd6", ec="none"))
    ax.add_patch(Rectangle((x0 + n * w, 4.2), 0.25, 1.0, fc="#7a7974", ec="none"))
    ax.text(x0 + n * w + 0.25, 5.35, "telomere", ha="right", fontsize=18, color=INK2)
    # bracket for the PHR: from the telomere to the last shared window before the 4-window gap
    end_idx = 8                                      # windows 0..7 from the telomere are in the PHR
    xs = x0 + (n - end_idx) * w
    ax.annotate("", xy=(xs, 3.85), xytext=(x0 + n * w, 3.85), arrowprops=dict(arrowstyle="<->", color=PHR, lw=2.5))
    ax.text((xs + x0 + n * w) / 2, 3.35, "PHR", ha="center", fontsize=22, color=PHR, weight="bold")
    gx0 = x0 + (n - 12) * w
    ax.annotate("", xy=(gx0, 3.85), xytext=(xs - 0.03, 3.85), arrowprops=dict(arrowstyle="<->", color=INK2, lw=2))
    ax.text((gx0 + xs) / 2, 3.35, "4 unshared\nin a row: stop", ha="center", va="top", fontsize=18, color=INK2)
    save(fig, "phr_calling")


def phr_table():
    T = pd.read_csv(P.PHR_TABLE, sep="\t", dtype=str)
    T["chrom"] = T.seq.str.extract(r"_(chr[0-9XYM]+)_[pq]arm$")[0]
    T["armname"] = T.chrom.str.replace("chr", "") + T.arm.str[0]
    T["has"] = T.region_start != "."
    T["len_kb"] = np.where(T.has, (pd.to_numeric(T.region_end, errors="coerce") - pd.to_numeric(T.region_start, errors="coerce")) / 1000, np.nan)
    return T


def fig_phr_arms(T):
    """PHR length on each arm across the 465 assemblies: one dot per assembly that has a PHR on the arm (jittered),
    p arms in one colour and q arms in another, the two arms of a chromosome side by side with a gap before the
    next chromosome; black line = median of the arm; x = arm with no PHR in any assembly.
    Drawn for a 1040 x 620 px box (the wider left panel of the slide)."""
    from matplotlib.lines import Line2D
    chroms = list(map(str, range(1, 23))) + ["X", "Y"]
    step, half, jit = 2.5, 0.6, 0.3          # chromosome pitch, p/q offset from the chromosome centre, dot jitter
    fig, ax = plt.subplots(figsize=(10.4, 6.75))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.17)
    rng = np.random.default_rng(0)
    for c, ch in enumerate(chroms):
        if c % 2 == 0:                          # faint band behind every other chromosome, to keep its two arms together
            ax.axvspan(c * step - step / 2, c * step + step / 2, color="#f4f3ef", lw=0, zorder=0)
        for arm, off, col in (("p", -half, ARM_P), ("q", half, ARM_Q)):
            x0 = c * step + off
            v = T.loc[(T.armname == ch + arm) & T.has, "len_kb"].to_numpy(float)
            if not len(v):
                ax.scatter([x0], [12], marker="x", s=55, color=INK2, lw=2.2, zorder=4)
                continue
            ax.scatter(x0 + rng.uniform(-jit, jit, len(v)), v + rng.uniform(-3, 3, len(v)), s=8, color=col, alpha=0.5, lw=0, zorder=2)
            md = np.median(v)
            ax.plot([x0 - 0.46, x0 + 0.46], [md, md], color=INK, lw=2.2, solid_capstyle="butt", zorder=5)   # wider than the dots, thin enough to leave their colour showing
    ax.set_xticks(np.arange(len(chroms)) * step)
    ax.set_xticklabels(chroms, fontsize=17)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_xlim(-step / 2, (len(chroms) - 1) * step + step / 2)
    ax.set_ylim(0, 520)
    ax.set_ylabel("PHR length, kb")
    ax.set_xlabel("chromosome")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=1)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], marker="o", ls="", ms=11, color=ARM_P, label="p arm (left)"),
               Line2D([], [], marker="o", ls="", ms=11, color=ARM_Q, label="q arm (right)"),
               Line2D([], [], color=INK, lw=2.2, label="median"),
               Line2D([], [], marker="x", ls="", ms=10, mew=2.2, color=INK2, label="no PHR")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4, frameon=False, fontsize=19,
              handletextpad=0.4, columnspacing=1.6, handlelength=1.3, borderaxespad=0.2)
    save(fig, "phr_arms")


def fig_phr_lengths(T):
    """All PHR lengths. Drawn for a 640 x 620 px box (the narrower right panel beside the per-arm figure)."""
    L = T.len_kb.dropna()
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.93, bottom=0.22)
    ax.hist(L, bins=np.arange(0, 505, 10), color=PHR, edgecolor=SURF, linewidth=1, zorder=3)
    ax.axvline(L.median(), color=INK, lw=2, ls=(0, (4, 3)))
    ax.text(L.median() + 10, ax.get_ylim()[1] * 0.92, f"median {L.median():.0f} kb", fontsize=20)
    ax.text(L.mean() + 10, ax.get_ylim()[1] * 0.765, f"mean {L.mean():.0f} kb", fontsize=20, color=INK2)
    ax.set_xlabel("PHR length, kb\n(searched up to 500 kb)")
    ax.set_ylabel("chromosome ends")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "phr_lengths")


def dna(ax, x, y, w, h=0.42, c="#c9c7c0", z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="none", zorder=z))
    for k in np.arange(x + 0.12, x + w, 0.24):
        ax.plot([k, k], [y + 0.06, y + h - 0.06], color="white", lw=1.5, zorder=z + 1)


def track(ax, x, y, w, h, seed, color, label):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 120)
    sig = sum(a * np.exp(-((t - m) / s) ** 2) for a, m, s in zip(rng.uniform(0.3, 1, 4), rng.uniform(0.05, 0.95, 4), rng.uniform(0.01, 0.04, 4)))
    sig = sig / sig.max()
    ax.fill_between(x + w * t, y, y + h * sig, color=color, lw=0, zorder=3)
    ax.plot([x, x + w], [y, y], color=INK2, lw=1)
    ax.text(x - 0.1, y + h * 0.3, label, ha="right", va="center", fontsize=17, color=INK2)


def fig_models():
    fig, ax = canvas(8.6, 6.8)
    ax.text(0.3, 6.35, "DNA sequence only (200 kb to 1 Mb)", fontsize=20, color=INK2)
    dna(ax, 0.3, 5.6, 8.0)
    arrow(ax, 4.3, 5.45, 4.3, 4.75)
    box(ax, 2.3, 3.85, 4.0, 0.85, "#eef3fb", ec=UNIQ, lw=2)
    ax.text(4.3, 4.27, "Enformer / Borzoi / AlphaGenome", ha="center", va="center", fontsize=19)
    arrow(ax, 4.3, 3.8, 4.3, 3.1)
    for i, (lab, c) in enumerate([("accessibility", UNIQ), ("expression", DUP), ("TF binding", SUBT), ("histone marks", PHR)]):
        track(ax, 2.9, 2.35 - i * 0.68, 5.4, 0.55, i + 3, c, lab)
    save(fig, "models")


def fig_read_placement():
    """Share of reads that carry no base telling two copies apart, if differing bases fall at random:
    identity ** read length. A plain calculation, not data."""
    ident = np.linspace(0.95, 1.0, 501)
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.15)
    for L, col, lab, xy in ((150, DUP, "short read (150 bp)", (95.9, 42)), (15000, UNIQ, "Fiber-seq fiber (15 kb)", (96.0, 7))):
        ax.plot(ident * 100, 100 * ident ** L, color=col, lw=3.5, zorder=3)
        ax.text(*xy, lab, fontsize=19, color=col, weight="bold")
    for x in (99.0, 99.5, 99.9):
        y = 100 * (x / 100) ** 150
        ax.plot([x], [y], "o", ms=10, color=DUP, mec="white", mew=2, zorder=4)
        ax.text(x - 0.12, y + 4, f"{y:.0f}%", ha="right", fontsize=18, color=INK)
    ax.set_xlim(95, 100)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("identity of the two copies (%)")
    ax.set_ylabel("reads that fit both copies equally (%)")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "read_placement")


def fig_probe():
    fig, ax = canvas(8.6, 6.4)
    dna(ax, 0.4, 5.3, 2.6)
    ax.text(1.7, 5.95, "one region's sequence", ha="center", fontsize=18, color=INK2)
    arrow(ax, 3.15, 5.5, 3.8, 5.5)
    box(ax, 3.9, 5.05, 2.0, 0.9, "#eef3fb", ec=UNIQ, lw=2)
    ax.text(4.9, 5.5, "model\n(unchanged)", ha="center", va="center", fontsize=18)
    arrow(ax, 4.9, 4.95, 4.9, 4.25)
    for j in range(10):
        ax.add_patch(Rectangle((3.65 + j * 0.25, 3.6), 0.21, 0.55, fc=plt.cm.Blues(0.25 + 0.07 * ((j * 7) % 10)), ec="none"))
    ax.text(6.3, 3.88, "embedding per\n128 bp bin", va="center", fontsize=18, color=INK2)
    arrow(ax, 4.9, 3.5, 4.9, 2.8)
    box(ax, 3.6, 1.95, 2.6, 0.8, "#fdf0ea", ec=DUP, lw=2)
    ax.text(4.9, 2.35, "ridge regression", ha="center", va="center", fontsize=19)
    arrow(ax, 4.9, 1.9, 4.9, 1.25)
    ax.text(4.9, 0.85, "predicted Fiber-seq / long-read RNA", ha="center", fontsize=19)
    save(fig, "probe")


def fig_unit():
    fig, ax = canvas(8.6, 6.8)
    for y, lab, c in [(5.4, "copy A", COPYA), (4.3, "copy B", COPYB)]:
        for i in range(12):
            ax.add_patch(Rectangle((1.6 + i * 0.5, y), 0.44, 0.55, fc="#ecebe6", ec="none"))
        ax.text(1.45, y + 0.27, lab, ha="right", va="center", fontsize=19, color=c)
    ax.add_patch(Rectangle((1.6 + 6 * 0.5, 5.4), 0.44, 0.55, fc=COPYA, ec="none"))
    ax.add_patch(Rectangle((1.6 + 6 * 0.5, 4.3), 0.44, 0.55, fc=COPYB, ec="none"))
    ax.plot([1.6 + 6 * 0.5 + 0.22] * 2, [4.85, 5.4], color=INK2, lw=2, ls=":")
    ax.text(4.82, 6.25, "one unit", ha="center", fontsize=18, color=INK2)
    # measured vs predicted
    save(fig, "unit")


def fig_matching():
    """Slide "matched normal pairs as a control": results/tables/benchmark/normal_match_balance.tsv (3_benchmark/b_subset/06)."""
    B = pd.read_csv(T_BENCH / "normal_match_balance.tsv", sep="\t")
    names = {"dist": "distance between the two", "fire": "accessibility (pair mean)", "depth": "fiber depth", "gc_hi": "GC content",
             "tel_lo": "distance to chromosome end", "rna": "expression (pair mean)"}
    B = B[B.covariate.isin(names)].set_index("covariate").loc[list(names)]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    fig.subplots_adjust(left=0.45, right=0.96, top=0.88, bottom=0.2)
    y = np.arange(len(B))[::-1]
    for yi, a, b in zip(y, B.smd_random.abs(), B.smd_matched.abs()):
        ax.plot([a, b], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(B.smd_random.abs(), y, s=180, color="#b3b1aa", zorder=3, label="random normal pairs")
    ax.scatter(B.smd_matched.abs(), y, s=180, color=UNIQ, zorder=4, label="matched normal pairs")
    ax.set_yticks(y)
    ax.set_yticklabels(list(names.values()), fontsize=18)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0.1, color=INK2, lw=1, ls=":")
    ax.set_xlabel("difference from the copy pairs\n(standardized; 0 = identical)")
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=17)
    save(fig, "matching")


def fig_folds():
    fig, ax = canvas(8.6, 6.6)
    rng = np.random.default_rng(4)
    fold_cols = ["#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a", "#eda100"]
    for f in range(5):
        for j in range(5):
            x, y = 0.5 + f * 1.62 + (j % 2) * 0.6 + rng.uniform(-0.05, 0.05), 5.3 - j * 0.42
            ax.add_patch(plt.Circle((x + 0.3, y), 0.15 + 0.07 * rng.random(), color=fold_cols[f], zorder=3))
        ax.text(0.5 + f * 1.62 + 0.6, 3.05, f"fold {f + 1}", ha="center", fontsize=18)
    roles = ["train", "train", "train", "tune", "test"]
    for r in range(5):
        y = 2.25 - r * 0.42
        for f in range(5):
            role = roles[(f - r) % 5]
            c = {"train": "#ecebe6", "tune": "#c9c7c0", "test": INK}[role]
            ax.add_patch(Rectangle((0.5 + f * 1.62, y), 1.5, 0.34, fc=c, ec="none"))
            ax.text(0.5 + f * 1.62 + 0.75, y + 0.17, role, ha="center", va="center", fontsize=15, color="white" if role == "test" else INK)
    ax.text(0.3, 2.75, "five rounds:", fontsize=17, color=INK2)
    save(fig, "folds")


def fig_fibres():
    fig, ax = canvas(8.6, 6.4)
    for i in range(16):
        y = 5.3 - (i % 8) * 0.38
        x0 = 0.5 if i < 8 else 4.5
        op = i in (2, 11)
        ax.plot([x0, x0 + 3.5], [y, y], color="#c9c7c0", lw=6, solid_capstyle="round")
        if op:
            ax.plot([x0 + 1.5, x0 + 2.1], [y, y], color=UNIQ, lw=8, solid_capstyle="butt")
    save(fig, "fibres")


def fig_pooling():
    fig, ax = canvas(8.6, 6.6)
    for p in range(6):
        y = 5.4 - p * 0.6
        ax.text(1.05, y + 0.12, f"person {p + 1}", ha="right", va="center", fontsize=16, color=INK2)
        ax.add_patch(Rectangle((1.2, y), 2.1, 0.28, fc=COPYA, ec="none"))
        ax.add_patch(Rectangle((3.5, y), 2.2, 0.28, fc=COPYB, ec="none"))
        ax.text(5.85, y + 0.12, "16 fibers", va="center", fontsize=15, color=INK2)
    ax.text(2.2, 5.85, "copy A", ha="center", fontsize=17)
    ax.text(4.6, 5.85, "copy B", ha="center", fontsize=17, color=COPYB)
    ax.text(3.4, 1.65, "...", ha="center", fontsize=24, color=INK2)
    arrow(ax, 7.3, 4.6, 7.3, 2.0)
    ax.text(7.5, 3.3, "add\nup", fontsize=18, color=INK2, va="center")
    box(ax, 1.1, 0.3, 6.9, 0.9, "#eef3fb", ec=UNIQ, lw=2)
    ax.text(4.55, 0.75, "pooled: about 320 fibers per copy", ha="center", va="center", fontsize=18)
    save(fig, "pooling")


def fig_swap():
    fig, ax = canvas(8.6, 6.8)
    rows = [("A at home", COPYA, "#ecebe6", "natural"), ("B at home", COPYB, "#d9d2ec", "natural"),
            ("A's copy in B's surroundings", COPYA, "#d9d2ec", "swap"), ("B's copy in A's surroundings", COPYB, "#ecebe6", "swap")]
    for i, (lab, cc, sc, kind) in enumerate(rows):
        y = 5.6 - i * 1.25 - (0.35 if i >= 2 else 0)
        ax.add_patch(Rectangle((0.4, y), 7.8, 0.45, fc=sc, ec="none"))
        ax.add_patch(Rectangle((3.4, y), 1.8, 0.45, fc=cc, ec="none"))
        ax.text(0.4, y + 0.6, lab, fontsize=18, color=INK)
    save(fig, "swap")


def fig_ww_design():
    """Cartoon of one 2 kb block's four embeddings (not a projection): what and where at right angles, corners meet."""
    fig, ax = canvas(8.6, 6.0)
    A, B, C, D = (1.6, 4.4), (6.6, 4.4), (1.6, 1.6), (6.6, 1.6)
    arrow(ax, A[0] + 0.25, A[1], B[0] - 0.25, B[1], color=DUP, lw=4, ms=26)
    arrow(ax, C[0] + 0.25, C[1], D[0] - 0.25, D[1], color=DUP, lw=4, ms=26)
    arrow(ax, A[0], A[1] - 0.25, C[0], C[1] + 0.3, color=UNIQ, lw=4, ms=26)
    arrow(ax, B[0], B[1] - 0.25, D[0], D[1] + 0.3, color=UNIQ, lw=4, ms=26)
    for (x, y), filled in [(A, True), (B, True), (C, False), (D, False)]:
        ax.add_patch(plt.Circle((x, y), 0.17, fc=INK if filled else SURF, ec=INK, lw=3, zorder=5))
    ax.text(A[0], A[1] + 0.45, "copy A at place A", ha="center", fontsize=19)
    ax.text(B[0], B[1] + 0.45, "copy A pasted at B", ha="center", fontsize=19)
    ax.text(C[0], C[1] - 0.7, "copy B pasted at A", ha="center", fontsize=19)
    ax.text(D[0], D[1] - 0.7, "copy B at place B", ha="center", fontsize=19)
    ax.text(4.1, 4.62, "where", ha="center", fontsize=22, weight="bold", color=DUP)
    ax.text(1.35, 3.0, "what", ha="right", va="center", fontsize=22, weight="bold", color=UNIQ)
    save(fig, "ww_design")


def fig_ww_split():
    """Slide "latent space swap analysis": results/tables/why/transplant_split.tsv (5_why/33)."""
    sp = pd.read_csv(T_WHY / "transplant_split.tsv", sep="\t").set_index("group")
    rows = [("SD", "SD copies"), ("PHR-PHR", "PHR copies,\ntwo ends"), ("unrelated", "unrelated\nregions")]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    fig.subplots_adjust(left=0.24, right=0.86, top=0.85, bottom=0.2)
    y = np.arange(3)[::-1]
    for yi, (g, lab) in zip(y, rows):
        r = sp.loc[g]
        tot = r.S2 + r.C2 + r.I2
        w = [100 * r.S2 / tot, 100 * r.C2 / tot, 100 * r.I2 / tot]
        left = 0
        for v, c in zip(w, [UNIQ, DUP, INK]):
            ax.barh(yi, v, left=left, color=c, height=0.62, edgecolor=SURF, linewidth=2)
            if v > 9:
                ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=20, weight="bold")
            elif c == UNIQ:
                ax.text(left + v + 1, yi + 0.42, f"{v:.0f}%", ha="left", va="center", color=INK, fontsize=19)
            left += v
        ax.text(103, yi, f"{w[2]:.1f}%", va="center", fontsize=19)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("share of the difference between the two copies")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=UNIQ, label="what"), Patch(color=DUP, label="where"), Patch(color=INK, label="left over")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    save(fig, "ww_split")


def fig_steer_design():
    """Cartoon (not data): duplicated and unique bins as two clouds; one vector moves duplicated bins onto unique ones."""
    from matplotlib.patches import Ellipse
    fig, ax = canvas(8.6, 5.6)
    rng = np.random.default_rng(7)
    for (cx, cy), col in (((2.4, 2.0), DUP), ((6.0, 3.6), UNIQ)):
        ax.add_patch(Ellipse((cx, cy), 3.0, 1.7, angle=20, fc=col, alpha=0.12, ec="none"))
        p = rng.multivariate_normal([cx, cy], [[0.35, 0.12], [0.12, 0.16]], 60)
        ax.scatter(p[:, 0], p[:, 1], s=26, color=col, alpha=0.8, lw=0, zorder=3)
    arrow(ax, 2.6, 2.15, 5.75, 3.45, color=INK, lw=4, ms=30)
    ax.text(4.0, 3.25, "one vector", ha="center", fontsize=21, weight="bold", rotation=22)
    ax.text(2.4, 0.75, "duplicated DNA", ha="center", fontsize=20, color=DUP)
    ax.text(6.0, 4.85, "unique DNA", ha="center", fontsize=20, color=UNIQ)
    save(fig, "steer_design")


def fig_context_length():
    """r of predicted vs measured copy difference by input length: results/tables/why/context_scores.tsv (5_why/24), the benchmark's
    readout, pairs that were not picked for a large 1 Mb prediction; duplicated copies = SD and PHR pairs together."""
    S = pd.read_csv(T_WHY / "context_scores.tsv", sep="\t")
    S = S[S["mode"].isin(["short", "full"])]
    lens = [16_384, 131_072, 524_288, 1_048_576]

    def line(readout, group, loci_set):
        q = S[(S.readout == readout) & (S.group == group) & (S.loci_set == loci_set)].set_index("length_bp").loc[lens]
        return q.r.to_numpy()
    dup = "paralog (SD + PHR)"
    up, down = (0, 14), (0, -27)
    series = [("unrelated regions,\naccessibility", line("fire", "normal", "all loci"), UNIQ, 1.0, [up] * 4, 0.0),
              ("duplicated copies,\nexpression", line("rna", dup, "not selected on the prediction"), DUP, 0.45, [down, up, up, up], 0.035),
              ("duplicated copies,\naccessibility", line("fire", dup, "not selected on the prediction"), DUP, 1.0, [up, down, down, down], -0.035)]
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.9, bottom=0.17)
    x = np.arange(4)
    for lab, v, col, al, offs, dy in series:
        ax.plot(x, v, color=col, alpha=al, lw=4, marker="o", ms=13, zorder=3, solid_capstyle="round")
        for xi, vi, off in zip(x, v, offs):
            ax.annotate(f"{vi:.2f}", (xi, vi), xytext=off, textcoords="offset points", ha="center", fontsize=18, color=INK)
        ax.text(3.28, v[-1] + dy, lab, ha="left", va="center", fontsize=18, color=col, alpha=max(al, 0.8), linespacing=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(["16 kb", "131 kb", "524 kb", "1 Mb"])
    ax.set_xlim(-0.3, 4.75)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("DNA sequence given to the model", x=0.36)
    ax.set_ylabel("r, predicted vs measured\ncopy difference")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "context_length")


def fig_identity_scaling():
    """How the measured copy difference and the prediction accuracy of the depth-aware AlphaGenome readout scale
    with identity: results/tables/why/identity_scaling.tsv (5_why/07). Selection-free person-split labels; real difference =
    sqrt(cov of two independent groups' differences); r = Pearson r of the predicted with the measured difference
    (two thirds of the people). Error bars: 95% family intervals."""
    S = pd.read_csv(T_WHY / "identity_scaling.tsv", sep="\t")
    S = S[S.identity != "all"]
    labs = ["< 95", "95-96", "96-97", "97-98", "98-98.5", "98.5-99", "99-99.25", "99.25-99.5", "99.5-99.75", "\u2265 99.75"]
    fig, axs = plt.subplots(1, 4, figsize=(17.2, 6.6), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.25, 1, 1.25]))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.84, bottom=0.14, wspace=0.12)
    y = np.arange(len(labs))
    for j, (assay, ttl, unit) in enumerate((("fire", "Accessibility", "% of fibres"), ("rna", "Expression", "reads per million"))):
        q = S[S.assay == assay]
        a, b = axs[2 * j], axs[2 * j + 1]
        a.barh(y, q.real_sd, color=INK2, height=0.62, zorder=3)
        a.errorbar(q.real_sd, y, xerr=[q.real_sd - q.real_sd_lo, q.real_sd_hi - q.real_sd], fmt="none", ecolor=INK, lw=1.4, zorder=4)
        a.set_xlim(0, 0.6)
        a.set_xticks([0, 0.2, 0.4, 0.6])
        a.set_xlabel(f"real difference\n(log scale, {unit})", fontsize=16)
        a.set_title(ttl, loc="left", fontsize=21, color=INK, pad=12)
        r, lo, hi = q["ag-glm-nb|r"].to_numpy(), q["ag-glm-nb|r_lo"].to_numpy(), q["ag-glm-nb|r_hi"].to_numpy()
        b.barh(y, r, color=DUP, height=0.62, zorder=3)
        b.errorbar(r, y, xerr=[r - lo, hi - r], fmt="none", ecolor=INK2, lw=1.4, zorder=4)
        for yi, ri, hii in zip(y, r, hi):
            b.text(hii + 0.02, yi, f"{ri:.2f}", va="center", fontsize=14, color=INK)
        b.axvline(0, color=INK2, lw=1)
        b.set_xlim(-0.15, 1.15)
        b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        b.set_xlabel("r, predicted vs measured\ncopy difference", fontsize=16)
        for ax in (a, b):
            ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=15)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labs, fontsize=15)
    axs[0].invert_yaxis()
    axs[0].set_ylabel("identity of the two copies\naround the bin, %", fontsize=17)
    save(fig, "identity_scaling")


def fig_phr_controls():
    """Slide "PHRs are predicted like other duplications": median per-region r of predicted vs measured CHM13
    Fiber-seq, Enformer (solid) and Borzoi (pale): results/tables/first_test/class_summary.tsv (2_first_test)."""
    S = pd.read_csv(T_FIRST / "class_summary.tsv", sep="\t").set_index(["model", "class"])["median"]
    cls = ["ordinary", "subtelomere", "segdup", "PH"]
    lab = ["ordinary DNA", "other\nsubtelomeric DNA", "segmental\nduplications", "PHRs"]
    enf, bor = [S["enformer", c] for c in cls], [S["borzoi", c] for c in cls]
    col = [UNIQ, SUBT, DUP, PHR]
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.2)
    x = np.arange(4)
    ax.bar(x - 0.2, enf, width=0.36, color=col, zorder=3)
    ax.bar(x + 0.2, bor, width=0.36, color=col, alpha=0.55, zorder=3)
    for xi, a, b in zip(x, enf, bor):
        ax.text(xi - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=17)
        ax.text(xi + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=17)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("median r per region\n(predicted vs measured Fiber-seq)")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "phr_controls")


def fig_pair_places():
    """Slide "the dataset": where the two copies of a pair lie, per pooled pair of copies:
    results/tables/why/pair_kinds.tsv (5_why/06)."""
    K = pd.read_csv(T_WHY / "pair_kinds.tsv", sep="\t")
    from matplotlib.patches import Patch
    places = [("same chromosome, < 1 Mb apart", "same chromosome,\n< 1 Mb apart", 1.0), ("same chromosome, >= 1 Mb apart", "same chromosome,\n≥ 1 Mb apart", 0.55),
              ("different chromosomes", "different\nchromosomes", 0.22)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.86, bottom=0.36)
    for yi, (g, col) in zip((1, 0), (("SD", DUP), ("PHR", PHR))):
        left = 0
        for m, _, al in places:
            v = K[(K.group == g) & (K.measure == f"pairs of copies: {m}")].value.iloc[0] * 100
            ax.barh(yi, v, left=left, color=col, alpha=al, height=0.6, edgecolor=SURF, lw=2, zorder=3)
            if v >= 8:
                ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=17, color=SURF if al > 0.9 else INK)
            left += v
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["segmental\nduplications", "PHR pairs"], fontsize=18)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of pairs of copies")
    ax.spines["left"].set_visible(False)
    ax.set_title("Where the two copies lie", loc="left", fontsize=20, color=INK, pad=14)
    ax.legend(handles=[Patch(color=INK2, alpha=al, label=lab) for _, lab, al in places], loc="upper center",
              bbox_to_anchor=(0.45, -0.32), ncol=3, frameon=False, fontsize=16)
    save(fig, "pair_places")


def replicate_r():
    """Replicate r of the copy difference per set: results/tables/benchmark/replicate_r.tsv (3_benchmark/c_pooled/05)."""
    return pd.read_csv(T_BENCH / "replicate_r.tsv", sep="\t").set_index("set").replicate_r


def fig_rep_single():
    """Slide "pseudo-replicate test": one person's fibres (reads) split in two halves."""
    R = replicate_r()
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    fig.subplots_adjust(left=0.38, right=0.93, top=0.84, bottom=0.2)
    bars(ax, ["duplicated copies,\naccessibility", "matched normal pairs,\naccessibility", "duplicated copies,\nexpression"],
         [R["FIRE single"], R["normal pairs single"], R["RNA all (hybrid)"]], [DUP, UNIQ, DUP], xlim=(0, 1.05))
    ax.patches[2].set_alpha(0.55)
    ax.set_xlabel("replicate r")
    save(fig, "rep_single")


def fig_rep_pooled():
    """Slide "pooled labels make the difference measurable": one person against the label pooled over people
    (bins open in at least one copy)."""
    R = replicate_r()
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    fig.subplots_adjust(left=0.16, right=0.96, top=0.84, bottom=0.2)
    x = np.arange(2)
    v = [R["FIRE single"], R["FIRE pooled, active"]]
    ax.bar(x, v, color=[REP, DUP], width=0.55, zorder=3)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=22)
    ax.set_xticks(x)
    ax.set_xticklabels(["one person\n(~16 fibers)", "pooled over people\n(~320 fibers)"])
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("replicate r")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "rep_pooled")


def fig_model_kinds(assay="fire"):
    """Slides "copies are predicted far worse than matched normal pairs" (accessibility) and "expression is similar":
    test r by kind of pair, held-out families: results/tables/models/iter6_v6_lcl/scores_test.tsv (4_models/c_readouts).
    Accessibility: pooled labels, bins open in a copy (categories normal_pairs_pooled_active, paralog_pooled_active,
    SD_pooled_active, paralog_PHR_pooled_active). Expression: every bin (normal_pairs, paralog, SD, paralog_PHR)."""
    S = pd.read_csv(T_M6 / "scores_test.tsv", sep="\t")
    runs = ["enformer-probe", "enformer-lora-probe", "ag-probe"]
    labs = ["Enformer", "Enformer\n+ LoRA", "AlphaGenome"]
    sfx = "_pooled_active" if assay == "fire" else ""
    cats = [(f"normal_pairs{sfx}", UNIQ, "matched normal pairs"), (f"paralog{sfx}", REP, "all duplicated"),
            (f"SD{sfx}", DUP, "segmental duplications"), (f"paralog_PHR{sfx}", PHR, "PHR pairs")]
    get = lambda r, c: S[(S.run == r) & (S.split == "test") & (S.assay == assay) & (S.category == c)].iloc[0]  # noqa: E731
    fig, ax = plt.subplots(figsize=(7.0, 6.8))
    fig.subplots_adjust(left=0.18, right=0.99, top=0.8, bottom=0.17)
    x = np.arange(len(runs))
    wd = 0.2
    for k, (cat, col, lab) in enumerate(cats):
        off = (k - 1.5) * wd
        v = [get(r, cat) for r in runs]
        ax.bar(x + off, [z.r for z in v], width=wd * 0.9, color=col, zorder=3, label=lab)
        ax.errorbar(x + off, [z.r for z in v], yerr=[[z.r - z.r_lo for z in v], [z.r_hi - z.r for z in v]], fmt="none", ecolor=INK2, lw=1.4, zorder=4)
        for xi, z in zip(x, v):
            ax.text(xi + off, z.r_hi + 0.02, f"{z.r:.2f}", ha="center", fontsize=14, rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=17)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("r, predicted vs measured\ncopy difference")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=16)
    save(fig, "model_kinds" if assay == "fire" else "model_kinds_rna")


def fig_more_finetune():
    """Slide "more modeling did not close the gap", top panel: frozen against LoRA fine-tuned. Enformer: test folds
    pooled (scores_test.tsv). AlphaGenome: fold 0, nested validation (scores_val_f0.tsv; run ft-xfit against the frozen
    depth-aware readout). Main categories: accessibility pooled active, expression all paralog bins."""
    T = pd.read_csv(T_M6 / "scores_test.tsv", sep="\t")
    V = pd.read_csv(T_M6 / "scores_val_f0.tsv", sep="\t")
    cats = [("fire", "paralog_pooled_active"), ("rna", "paralog")]
    one = lambda S, run, a, c: float(S[(S.run == run) & (S.assay == a) & (S.category == c)].r.iloc[0])  # noqa: E731
    enf = [[one(T, r, a, c) for a, c in cats] for r in ("enformer-probe", "enformer-lora-probe")]
    agf = [[one(V, r, a, c) for a, c in cats] for r in (FINAL, "ft-xfit")]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 6.2), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.12, wspace=0.12)
    x = np.arange(2)
    for ax, vals, title in zip(axs, (enf, agf), ("Enformer\ntest, all folds", "AlphaGenome\nvalidation, one fold")):
        for off, v, c, lab in [(-0.19, vals[0], REP, "frozen"), (0.19, vals[1], DUP, "fine-tuned (LoRA)")]:
            ax.bar(x + off, v, width=0.36, color=c, zorder=3, label=lab)
            for xi, z in zip(x, v):
                ax.text(xi + off, z + 0.015, f"{z:.2f}", ha="center", fontsize=17)
        ax.set_xticks(x)
        ax.set_xticklabels(["accessibility", "expression"], fontsize=18)
        ax.set_title(title, fontsize=19, pad=10)
        ax.set_ylim(0, 1.0)
        ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("r, predicted vs measured\ncopy difference")
    axs[0].legend(loc="lower left", bbox_to_anchor=(-0.05, 1.2), ncol=2, frameon=False, fontsize=18)
    save(fig, "more_finetune")


def fig_more_loss():
    """Slide "more modeling did not close the gap", bottom panel: what the Enformer readout is trained on (one-person
    labels, test folds pooled, all paralog bins): results/tables/models/iter4_v6_lcl/loss_variants_scores.tsv
    (4_models/e_loss_variants)."""
    S = pd.read_csv(T_M4 / "loss_variants_scores.tsv", sep="\t")
    S = S[S["cat"] == "paralog"].set_index(["model", "target"]).r
    rows = [("Each copy's level", "each copy's level"), ("Level + difference term", "level + difference term"),
            ("Difference only", "difference only"), ("Input: difference of\nthe two embeddings", "input: difference of the two embeddings")]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 5.6), sharey=True)
    fig.subplots_adjust(left=0.4, right=0.97, top=0.88, bottom=0.17, wspace=0.18)
    cols = [REP, REP, DUP, DUP]
    for ax, t, title in zip(axs, ("fire", "rna"), ("accessibility", "expression")):
        bars(ax, [r[0] for r in rows], [S[r[1], t] for r in rows], cols, xlim=(0, 0.56))
        ax.set_title(title, fontsize=19, pad=10)
        ax.set_xticks([0, 0.2, 0.4])
    for t in axs[1].get_yticklabels():
        t.set_visible(False)
    fig.text(0.685, 0.03, "r, predicted vs measured copy difference", ha="center", fontsize=19)
    save(fig, "more_loss")


def fig_direction():
    """Slide "right direction": share of real differences whose more active copy the depth-aware readout picks:
    results/tables/why/model_differential.tsv (5_why/05), peaks that differ in accessibility and gene pairs that
    differ in expression."""
    M = pd.read_csv(T_WHY / "model_differential.tsv", sep="\t")
    M = M[M.run == FINAL]
    pk = M[(M.level == "DA peaks") & (M.group == "all")].iloc[0]
    gp = M[(M.level == "gene pairs") & (M.group == "differentially expressed gene pairs")].iloc[0]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    fig.subplots_adjust(left=0.42, right=0.93, top=0.86, bottom=0.18)
    bars(ax, [f"{int(pk.n_called)} peaks that differ\n(accessibility)", f"{int(gp.n_called)} gene pairs that differ\n(expression)"],
         [100 * pk.sign_acc, 100 * gp.sign_acc], [DUP, DUP], fmt="{:.0f}%", xlim=(0, 110))
    ax.axvline(50, color=INK2, lw=1.5, ls=":")
    ax.text(50, 1.55, "coin flip", ha="center", fontsize=17, color=INK2)
    ax.set_xlabel("picks the right copy as higher, %")
    save(fig, "direction")


def fig_swap_share():
    """Slide "for copies, much of the prediction comes from outside the copy": share of the predicted difference that
    moves with the copy's own sequence, accessibility (solid) and expression (pale):
    results/tables/why/swap_summary.tsv (5_why/22). Unrelated regions: the +-256-bin block; copies: the whole shared stretch."""
    S = pd.read_csv(T_WHY / "swap_summary.tsv", sep="\t")

    def share(readout, cls):
        blk = "m256" if cls == "normal" else "full"
        return 100 * S[(S.readout == readout) & (S.cls == cls) & (S.block == blk) & (S.stratum == "all")].iloc[0].share_seq
    cls = ["normal", "SD", "PHR"]
    labs = ["unrelated\nregions", "segmental\nduplications", "PHR\ncopies"]
    col = [UNIQ, DUP, PHR]
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.84, bottom=0.18)
    x = np.arange(len(cls))
    fv = [share("fire", c) for c in cls]
    rv = [share("rna", c) for c in cls]
    ax.bar(x - 0.2, fv, width=0.36, color=col, zorder=3)
    ax.bar(x + 0.2, rv, width=0.36, color=col, alpha=0.45, zorder=3)
    for xi, a, b in zip(x, fv, rv):
        ax.text(xi - 0.2, a + 1.5, f"{a:.0f}", ha="center", fontsize=17)
        ax.text(xi + 0.2, b + 1.5, f"{b:.0f}", ha="center", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=17)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of the predicted difference\nthat moves with the copy")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "swap_share")


def fig_steer_ratio():
    """Slide "one direction carries the blind spot": AlphaGenome's own DNase / ATAC signal in duplicated DNA relative to
    equally open unique DNA, unedited, steered and with a random vector: results/tables/why/steer_scores.tsv (5_why/41)."""
    R = pd.read_csv(T_WHY / "steer_scores.tsv", sep="\t")
    R = R[R.score.str.startswith("ratio")]
    items = [("DNase-seq", "SD", "DNase\nSD"), ("DNase-seq", "PHR", "DNase\nPHR"), ("ATAC-seq", "SD", "ATAC\nSD"), ("ATAC-seq", "PHR", "ATAC\nPHR")]
    eds = [("none", "#c9c7c0", "unedited"), ("steer duplicated to unique", INK, "steered"), ("steer by a random vector (control)", "#8fb3e3", "random vector")]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.85, bottom=0.17)
    x = np.arange(len(items))
    for i, (e, col, lab) in enumerate(eds):
        v, lo, hi = [], [], []
        for h, g, _ in items:
            r = R[(R.edit == e) & (R["head"] == h) & (R.group == g)].iloc[0]
            v.append(r.value), lo.append(r.lo), hi.append(r.hi)
        off = (i - 1) * 0.27
        ax.bar(x + off, v, width=0.25, color=col, zorder=3, label=lab)
        ax.errorbar(x + off, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt="none", ecolor=INK2, lw=1.3, zorder=4)
        if e != "steer by a random vector (control)":
            for xi, vi, h_ in zip(x, v, hi):
                ax.text(xi + off, h_ + 0.03, f"{vi:.2f}", ha="center", fontsize=15)
    ax.axhline(1, color=UNIQ, lw=2, ls=(0, (4, 3)))
    ax.text(3.45, 1.03, "= unique DNA", ha="right", fontsize=16, color=UNIQ)
    ax.set_xticks(x)
    ax.set_xticklabels([i[2] for i in items])
    ax.set_ylim(0, 1.45)
    ax.set_ylabel("predicted signal, relative to\nequally open unique DNA")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=16)
    save(fig, "steer_ratio")


def fig_steer_readout():
    """Slide "the long-read regression model already ignores the blind spot": validation r of the depth-aware readout
    (accessibility) as fitted and with the steering vector added to both copies: results/tables/why/steer_readout.tsv
    (5_why/42), mean of the five folds."""
    R = pd.read_csv(T_WHY / "steer_readout.tsv", sep="\t")
    m = R[R.assay == "fire"].groupby("scale").r.mean()
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.95, bottom=0.34)
    bars(ax, ["as fitted", "steered (shift)"], [m[0], m[1]], [DUP, INK2], fmt="{:.3f}", xlim=(0, 0.6))
    ax.axvline(m[0], color=DUP, lw=1.6, ls="--", zorder=4)
    ax.set_xlabel("r, predicted vs measured copy difference")
    save(fig, "steer_readout")


def fig_ref_where():
    """Slide "a person's PHRs are often not where the reference has them": per haplotype, the share of sampled bins
    whose sequence hg38 does not hold at the same place (only elsewhere, or absent):
    results/tables/why/reference_status_haplotypes.tsv (5_why/51). One dot = one of the 50 haplotypes."""
    H = pd.read_csv(T_WHY / "reference_status_haplotypes.tsv", sep="\t")
    H["out"] = 100 * (H.elsewhere + H.absent)
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.11)
    rng = np.random.default_rng(4)
    for i, (c, col) in enumerate((("PHR", PHR), ("SD", DUP), ("unique", UNIQ))):
        v = H[H.cls == c].out.to_numpy()
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=95, color=col, edgecolor=SURF, lw=1, alpha=0.85, zorder=3, clip_on=False)
        m = float(np.median(v))
        ax.plot([i - 0.33, i + 0.33], [m, m], color=INK, lw=3.5, zorder=4)
        ax.text(i + 0.37, m + (0.6 if m < 1 else 0), f"{m:.0f}%" if m >= 1 else f"{m:.1f}%", va="center" if m >= 1 else "bottom", fontsize=21, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["PHRs", "other\nduplications", "unique DNA"])
    ax.set_xlim(-0.55, 2.75)
    ax.set_ylim(0, 56)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_yticklabels(["0", "10%", "20%", "30%", "40%", "50%"])
    ax.set_ylabel("sequence not where hg38 has it")
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    save(fig, "ref_where")


if __name__ == "__main__":
    T = phr_table()
    # 1. what are PHRs
    fig_ends()
    fig_phr_calling()
    fig_phr_arms(T)
    fig_phr_lengths(T)
    # 2. can models annotate PHRs: a first test
    fig_models()
    fig_read_placement()
    fig_probe()
    fig_phr_controls()
    # 3. the copy-pair benchmark and its labels
    fig_unit()
    fig_pair_places()
    fig_matching()
    fig_folds()
    fig_fibres()
    fig_rep_single()
    fig_pooling()
    fig_rep_pooled()
    # 4. results
    fig_model_kinds("fire")
    fig_model_kinds("rna")
    fig_more_finetune()
    fig_more_loss()
    fig_identity_scaling()
    # 5. why (the example tracks of "what the predictions look like" are drawn by 5_why/13_examples_plot.py)
    fig_direction()
    fig_swap()
    fig_swap_share()
    fig_context_length()
    fig_ww_design()
    fig_ww_split()
    fig_steer_design()
    fig_steer_ratio()
    fig_steer_readout()
    fig_ref_where()
