"""Registered windows: the regions that get their own model input, and the map from benchmark copies to stored bins.

A region is the merged extent of the aligned 128 bp bins of a pair copy on its haplotype assembly (the subset's
intervals.tsv), or a normal region; regions longer than feat_config.CHUNK are split into equal chunks. Every region is
centred in its own model input (a `job`), and a job stores the embedding of the grid bins that cover its region
(+- 1 bin). A benchmark copy bin is not on the window's 128 bp grid in general: its feature is the overlap-weighted
mean of the (up to 3) grid bins it overlaps.

Used by enformer_embed.py, alphagenome_embed.py and ../b_enformer_lora/finetune.py. The row coordinates are the same
in iter4_v6_lcl and iter6_v6_lcl (same rows), so the subset chosen by PHR_SUBSET does not change anything here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib import subset as dev  # noqa: E402
import feat_config as C  # noqa: E402

BIN = C.BIN
_LUT = np.full(256, 4, dtype=np.int64)
for _i, _ch in enumerate(b"ACGT"):
    _LUT[_ch] = _i
_EYE = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), dtype=np.float32)])


def one_hot(hap, contig, start, end):
    """(end - start, 4) float32 one-hot of the haplotype's assembly (A, C, G, T; N and beyond the contig = zeros)."""
    s_ = dev.sequence(hap, contig, start, end)
    return _EYE[_LUT[np.frombuffer(s_.encode(), np.uint8)]]


def regions():
    """Copy regions of the pair rows and the normal regions, in chunks of at most CHUNK bp: part, hap, contig, start, end."""
    iv = dev.intervals().assign(part="paired")
    nr = dev.normal_regions()[["hap", "contig", "start", "end"]].assign(part="normal")
    r = pd.concat([iv, nr], ignore_index=True)
    rows = []
    for x in r.itertuples():
        n = int(np.ceil((x.end - x.start) / C.CHUNK))
        edges = np.linspace(x.start, x.end, n + 1).round().astype(int)
        rows += [(x.part, x.hap, x.contig, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    return pd.DataFrame(rows, columns=["part", "hap", "contig", "start", "end"])


def copy_tables():
    """The feature rows, side by side: (side, part, hap, contig, start, end) of copy A of every pair row, copy B of
    every pair row, every normal bin. Features are stored in this order (A rows, B rows, N rows)."""
    b = dev.load_bins(["hap_a", "a_contig", "a_start", "a_end", "hap_b", "b_contig", "b_start", "b_end"])
    nb = dev.load_normal(["hap", "contig", "start", "end"])
    return [("A", "paired", b.hap_a.to_numpy(), b.a_contig.astype(str).to_numpy(), b.a_start.to_numpy(np.int64), b.a_end.to_numpy(np.int64)),
            ("B", "paired", b.hap_b.to_numpy(), b.b_contig.astype(str).to_numpy(), b.b_start.to_numpy(np.int64), b.b_end.to_numpy(np.int64)),
            ("N", "normal", nb.hap.to_numpy(), nb.contig.astype(str).to_numpy(), nb.start.to_numpy(np.int64), nb.end.to_numpy(np.int64))]


def copy_map(J, jrow, part, hap, contig, start, end, shift):
    """For each copy bin: up to 3 (stored row, weight) of the job of its region at this shift (-1 when not covered).
    J: jobs table; jrow: for every job, the stored row of its first kept bin."""
    Jp = J[(J.part == part) & (J["shift"] == shift)]
    R = np.full((len(start), 3), -1, np.int64)
    Wt = np.zeros((len(start), 3))
    key = pd.DataFrame({"hap": hap, "contig": contig})
    for (h, c), ix in key.groupby(["hap", "contig"]).indices.items():
        g = Jp[(Jp.hap == h) & (Jp.contig == c)].sort_values("start")
        if not len(g):
            continue
        s, e = start[ix], end[ix]
        mid = (s + e) // 2
        k = np.searchsorted(g.start.to_numpy(), mid, side="right") - 1
        ok = (k >= 0) & (mid < g.end.to_numpy()[np.maximum(k, 0)])
        k = np.maximum(k, 0)
        o, g0, g1 = g.out_start.to_numpy()[k], g.g0.to_numpy()[k], g.g1.to_numpy()[k]
        r0 = jrow[g.job.to_numpy()[k]]
        for q in range(3):
            gb = (s - o) // BIN + q                       # grid bin index in the window
            lo, hi = o + gb * BIN, o + (gb + 1) * BIN
            ov = np.minimum(e, hi) - np.maximum(s, lo)
            use = ok & (ov > 0) & (gb >= g0) & (gb < g1)
            R[ix[use], q] = (r0 + gb - g0)[use]
            Wt[ix[use], q] = ov[use]
    tot = Wt.sum(1, keepdims=True)
    return R, np.divide(Wt, tot, out=np.zeros_like(Wt), where=tot > 0)
