"""Stage 3, step 2: per-bin Fiber-seq truth and fiber-split sums, per haplotype.

From step 1's `ft extract --all` table of one individual:
  - fibers kept as the FIRE pipeline keeps them (>= 10 MSPs, mean MSP length >= 10 bp; primary
    alignments); a fiber covers its annotated span (first to last MSP/nucleosome);
  - accessibility per 128 bp bin = 100 x (FIRE-covered bp) / (fiber-covered bp), FIRE = MSP with a
    nonzero FIRE quality; depth = covered bp / 128; bins without fibers are NaN (never 0);
  - 5mC per bin = methylated / all CpG calls of the bin's fibers (ML >= 128 = methylated);
  - fiber splits: for each of 20 splits (seed 0), every fiber is assigned to one of 4 quarters at
    random; per quarter the raw sums (covered bp, FIRE bp, methylated calls, CpG calls) are stored.
    Split halves = quarters {0,1} vs {2,3}; the fake-copy null splits one copy into fake copies
    {0,1} and {2,3}, each with its own within-copy split (PROTOCOL.md section 5).
Each haplotype uses only fibers aligned to its own contigs (diploid-assembly alignment).
Output: $DATA/truth/<hap>/fiberseq.npz, per region_id: acc, depth, meth, meth_n (n_bins, float32);
q (N_SPLITS x 4 quarters x 4 sums x n_bins, uint16, clipped at 65535); and fiberseq_summary.tsv.
Usage: python 02_fiber_truth.py <individual>
"""
import sys

import numpy as np
import pandas as pd

import config as C
import genomes as G

B = 128


def ints(s):
    if not isinstance(s, str) or s in (".", ""):
        return np.zeros(0, dtype=np.int64)
    return np.array(s.strip(",").split(","), dtype=np.int64)


def load_fibers(path):
    cols = ["#ct", "st", "en", "fiber", "sam_flag", "msp_lengths", "fire", "ref_msp_starts", "ref_msp_lengths",
            "ref_nuc_starts", "ref_nuc_lengths", "ref_5mC", "5mC_qual"]
    d = pd.read_csv(path, sep="\t", usecols=cols, dtype=str).rename(
        columns={"#ct": "ct", "5mC_qual": "cpg_qual", "ref_5mC": "ref_cpg"})
    d = d[(d.sam_flag.astype(int) & 0x900) == 0].sort_values("fiber").reset_index(drop=True)
    fib = []
    for r in d.itertuples(index=False):
        ml = ints(r.msp_lengths)
        if len(ml) < C.FIRE_MIN_MSP or ml.mean() < C.FIRE_MIN_AVE_MSP:
            continue
        ms, mlr, fq = ints(r.ref_msp_starts), ints(r.ref_msp_lengths), ints(r.fire)
        ns, nl = ints(r.ref_nuc_starts), ints(r.ref_nuc_lengths)
        s = np.concatenate([ms, ns])
        e = np.concatenate([ms + mlr, ns + nl])
        ok = s >= 0
        if not ok.any():
            continue
        f_ok = (ms >= 0) & (fq > 0)
        cp, cq = ints(r.ref_cpg), ints(r.cpg_qual)
        keep = cp >= 0
        fib.append((r.ct, int(s[ok].min()), int(e[ok].max()), ms[f_ok], (ms + mlr)[f_ok], cp[keep], cq[keep]))
    return fib


def interval_bins(starts, ends, owner, L):
    """Expand intervals (region coordinates) into per-(interval, bin) covered bp: owner, bin, bp."""
    s, e = np.clip(starts, 0, L), np.clip(ends, 0, L)
    keep = e > s
    s, e, owner = s[keep], e[keep], owner[keep]
    b0, b1 = s // B, (e - 1) // B
    n = b1 - b0 + 1
    rep = np.repeat(np.arange(len(s)), n)
    bins = b0[rep] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    lo = np.maximum(s[rep], bins * B)
    hi = np.minimum(e[rep], (bins + 1) * B)
    return owner[rep], bins, (hi - lo).astype(np.float64)


def region_sums(L, fibers, assign):
    """Full-depth sums (cov_bp, fire_bp, meth_c, meth_n) per bin and per split x quarter."""
    nb = -(-L // B)
    n = len(fibers)
    if n == 0:
        z = np.zeros((4, nb))
        return nb, z, np.zeros((C.N_SPLITS, 4, 4, nb))
    cs = np.array([f[1] for f in fibers]); ce = np.array([f[2] for f in fibers])
    co, cb, cbp = interval_bins(cs, ce, np.arange(n), L)
    fl = [len(f[3]) for f in fibers]
    fo, fb, fbp = interval_bins(np.concatenate([f[3] for f in fibers]), np.concatenate([f[4] for f in fibers]),
                                np.repeat(np.arange(n), fl), L)
    cl = [len(f[5]) for f in fibers]
    cp = np.concatenate([f[5] for f in fibers]); cq = np.concatenate([f[6] for f in fibers])
    po = np.repeat(np.arange(n), cl)
    inr = (cp >= 0) & (cp < L)
    po, pb, pm = po[inr], cp[inr] // B, (cq[inr] >= C.CPG_MIN_ML).astype(np.float64)
    parts = [(co, cb, cbp), (fo, fb, fbp), (po, pb, pm), (po, pb, np.ones(len(pb)))]
    full = np.stack([np.bincount(b, weights=w, minlength=nb)[:nb] for _, b, w in parts])
    q = np.zeros((C.N_SPLITS, 4, 4, nb))
    for s in range(C.N_SPLITS):
        a = assign[s]
        for k, (o, b, w) in enumerate(parts):
            q[s, :, k] = np.bincount(a[o] * nb + b, weights=w, minlength=4 * nb)[:4 * nb].reshape(4, nb)
    return nb, full, q


def ratios(cov, fire, mc, mn):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(cov > 0, 100 * fire / cov, np.nan), cov / B, np.where(mn > 0, mc / mn, np.nan), mn)


def run(ind):
    reg = pd.read_csv(C.REGIONS / ind / "regions.tsv", sep="\t")
    fib = load_fibers(C.FIBER / ind / "extract.tsv.gz")
    print(f"{ind}: {len(fib)} fibers pass the FIRE filters", flush=True)
    rng = np.random.default_rng(C.SEED)
    assign = rng.integers(0, 4, size=(C.N_SPLITS, len(fib)))       # fibers sorted by name: reproducible
    by_contig = {}
    for i, f in enumerate(fib):
        by_contig.setdefault(f[0], []).append(i)
    idx = {c: np.array(v)[np.argsort([fib[i][1] for i in v])] for c, v in by_contig.items()}
    st = {c: np.array([fib[i][1] for i in v]) for c, v in idx.items()}
    maxlen = max(f[2] - f[1] for f in fib)
    for hid, g in reg.groupby("hap"):
        h = G.Hap(hid)
        arrays, summary = {}, []
        for r in g.itertuples():
            c = h.fire_contig(r.contig)
            L, r0 = int(r.end - r.start), int(r.start)
            sel = np.zeros(0, dtype=np.int64)
            if c in idx:
                lo, hi = np.searchsorted(st[c], r0 - maxlen), np.searchsorted(st[c], r0 + L)
                cand = idx[c][lo:hi]
                sel = cand[np.array([fib[i][2] > r0 for i in cand], dtype=bool)] if len(cand) else cand
            fibers = [(None, fib[i][1] - r0, fib[i][2] - r0, fib[i][3] - r0, fib[i][4] - r0, fib[i][5] - r0, fib[i][6])
                      for i in sel]
            nb, full, q = region_sums(L, fibers, assign[:, sel])
            acc, depth, meth, mn = ratios(*full)
            for k, v in (("acc", acc), ("depth", depth), ("meth", meth), ("meth_n", mn)):
                arrays[f"{r.region_id}|{k}"] = v.astype(np.float32)
            arrays[f"{r.region_id}|q"] = np.clip(np.rint(q), 0, 65535).astype(np.uint16)
            summary.append(dict(hap=hid, region_id=r.region_id, cls=r.cls, n_bins=nb, n_fibers=len(sel),
                                median_depth=float(np.nanmedian(depth)) if nb else np.nan,
                                frac_bins_nan=float(np.isnan(acc).mean()),
                                frac_bins_lt5=float(np.mean(depth < 5)),
                                median_cpg_calls=float(np.median(mn)),
                                q_clipped=bool((q > 65535).any())))
        d = C.TRUTH / hid
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "fiberseq.npz", **arrays)
        s = pd.DataFrame(summary)
        s.to_csv(d / "fiberseq_summary.tsv", sep="\t", index=False)
        print(hid, "\n", s.groupby("cls")[["n_fibers", "median_depth", "frac_bins_nan", "frac_bins_lt5",
                                           "median_cpg_calls"]].median().round(3).to_string(),
              "\nregions with clipped quarter sums:", int(s.q_clipped.sum()), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
