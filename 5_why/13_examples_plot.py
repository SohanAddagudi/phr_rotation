"""Step 13 (env hw_core): the example figures of the talk's slide "what the predictions look like".

One figure per example set of step 12: tracks along the pair, matched normal pair (left) beside the copy pair it was
matched to (right). Rows: one person's measured accessibility of copy A and copy B, the frozen Enformer readout's
prediction for each copy, and the copy difference (measured, predicted). y: log1p(% of fibres open). Copy B is drawn at
its aligned partner bin; lines break across stretches that are not test bins.
Output: results/figures/examples/<set>.png
Usage: python 13_examples_plot.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import examples_config as C  # noqa: E402

COPY_COL = {"a": "#2a78d6", "b": "#eb6834"}
PRED_COL = "#4a3aa7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 1.6, "figure.facecolor": "white"})


def runs(pos, *ys, gap=C.BIN):
    """Insert NaN where consecutive bins are more than one bin apart (lines break across non-test stretches)."""
    br = np.flatnonzero(np.diff(pos) > gap) + 1
    return [np.insert(np.asarray(v, float), br, np.nan) for v in (pos, *ys)]


def main():
    E = pd.read_csv(C.RES / "examples.tsv", sep="\t")
    B = pd.read_parquet(C.DATA / "bins.parquet")
    for s in dict.fromkeys(E.example):
        ee = list(E[E.example == s].sort_values("member").itertuples())     # normal, paralog
        fig, ax = plt.subplots(3, 2, figsize=(15, 6.2), sharey="row", gridspec_kw=dict(height_ratios=[1, 1, 1.1]))
        for j, e in enumerate(ee):
            x = B[(B.cat == e.cat) & (B.unit == e.unit)].sort_values("sa")
            kb = (x.sa.to_numpy() - x.sa.min()) / 1000
            pos = x.sa.to_numpy()
            for side, m, p in (("a", "mA", "pA"), ("b", "mB", "pB")):
                lab = f"copy {side.upper()}"
                ax[0, j].plot(*runs(pos, kb, x[m])[1:], color=COPY_COL[side], label=lab)
                ax[1, j].plot(*runs(pos, kb, x[p])[1:], color=COPY_COL[side], label=lab)
            ax[2, j].plot(*runs(pos, kb, x.y)[1:], color=INK, label="measured A - B (full depth)")
            ax[2, j].plot(*runs(pos, kb, x.pdT)[1:], color=PRED_COL, label="predicted A - B")
            ax[2, j].axhline(0, color=INK2, linewidth=0.8)
            for a in ax[:, j]:
                a.legend(fontsize=7, loc="upper right", ncol=2)
            ax[2, j].set_xlabel(f"kb along copy A from {x.ca.iat[0]}:{x.sa.min():,}")
            ident = (f"pair identity {e.pair_identity * 100:.1f}%" if np.isfinite(e.pair_identity)
                     else "unrelated segments") + f", aligned {e.aligned_frac * 100:.0f}%"
            ax[0, j].set_title(f"{C.CAT_LABEL[e.cat][:-1]}: r = {e.r:.2f} (replicate {e.rep_r:.2f}), {e.n} bins, "
                               f"mean level {e.mean_level:.2f}\n{e.unit}   {ident}", fontsize=8.5, color=INK)
        for a, yl in zip(ax[:, 0], ["Measured FIRE", "Predicted FIRE\n(frozen readout)", "Copy difference"]):
            a.set_ylabel(yl, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(C.FIG / f"{s}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        print("wrote", C.FIG / f"{s}.png")


if __name__ == "__main__":
    main()
