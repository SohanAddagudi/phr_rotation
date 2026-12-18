"""Stage 5, step 1: noise model of one individual's long-read truth (PROTOCOL.md section 5).

For every pair of step 2's catalog (paralogous and allelic) and every long-read modality, over the
pair's homologous bins with truth in both copies (copy A's own 128 bp bins; copy B's truth over the
exact bases aligned to each A bin, stage 3 step 4 - so the copies are compared base for base):
  F          Pearson r of the copies' full-depth truth
  r_A, r_B   within-copy split-half r (halves = fiber quarters {0,1} vs {2,3}), mean over 20 splits
  between    mean r of a half of A with a half of B (same depth as the within-copy halves)
  D          sqrt(r_A r_B) - between: > 0 = the copies differ beyond measurement noise (geometric
             mean; the prior's arithmetic-mean version is kept as D_arith, see d_from_sums)
  rel_A/B    full-depth reliability, Spearman-Brown 2r / (1 + r)
  F_corr     F / sqrt(rel_A rel_B)                       (noise-corrected similarity)
  z          D / SE(D), SE from a block bootstrap over homologous bins (blocks of 20 bins,
             200 resamples, 5 splits; seed 0)
Fake-copy null (calibration of the hard-pair call): each copy of each pair, on the same bins, is
split into fake copies (quarters {0,1} vs {2,3}); each fake copy's own split is its two quarters;
D and z are computed the same way. Null z quantiles are taken per pair-length band (quartiles of
the number of homologous bins). Labels:
  low_signal         within-copy r (sqrt(r_A r_B)) < 0.2
  hard               not low_signal and z > the null's 97.5th percentile for the pair's band
  indistinguishable  otherwise
Region-level split-half reliability of every region is written too.
Caveat (as in the prior benchmark): fake copies have half the fibers of a copy, so the null runs
at quarter depth while real pairs use half-depth halves.
Outputs ($DATA/noise/<ind>/): pairs_<mod>.tsv, null_<mod>.tsv, regions_<mod>.tsv
Usage: python 01_noise.py <individual>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hw_paths as C  # noqa: E402
from truth import MODALITIES, PairTruth, Truth  # noqa: E402

N_BOOT, BLOCK, BOOT_SPLITS, MIN_BINS = 200, 20, 5, 20
OUT = C.DATA / "noise"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def sb(r):
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


PAIRS6 = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]      # (A0,A1) (B0,B1) then the 4 between-copy pairs


def block_sums(A, B):
    """Per split, per correlation pair, per block of BLOCK bins: n, Sx, Sy, Sxx, Syy, Sxy over finite bins.
    A, B: (splits, 2, n). Returns (splits, 6, nblk, 6)."""
    V = np.concatenate([A, B], axis=1)                       # (splits, 4, n): A0 A1 B0 B1
    S, _, n = V.shape
    nblk = max(1, n // BLOCK)
    blk = np.minimum(np.arange(n) // BLOCK, nblk - 1)
    out = np.zeros((S, 6, nblk, 6))
    for k, (i, j) in enumerate(PAIRS6):
        x, y = V[:, i], V[:, j]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        for q, v in enumerate((ok.astype(float), x, y, x * x, y * y, x * y)):
            out[:, k, :, q] = np.apply_along_axis(lambda a: np.bincount(blk, weights=a, minlength=nblk), 1, v)
    return out


def r_from(s):
    n, sx, sy, sxx, syy, sxy = np.moveaxis(s, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = (n * sxx - sx * sx) * (n * syy - sy * sy)
        return np.where((den > 0) & (n >= 3), (n * sxy - sx * sy) / np.sqrt(np.where(den > 0, den, 1)), np.nan)


def d_from_sums(tot):
    """tot: (..., splits, 6, 6 sums) -> within, between, rA, rB (each (...,)), averaged over splits.

    within = sqrt(rA rB) (geometric mean): for identical true signals the expected between-copy
    half-vs-half r is sqrt(rA rB), so D = within - between is 0 in expectation whatever the two
    copies' depths. The arithmetic mean (rA + rB) / 2 (prior benchmark) exceeds it when the copies'
    reliabilities differ, which would call depth-imbalanced identical copies "hard" (PROTOCOL.md
    amendment, 2026-10-06)."""
    r = r_from(tot)                                          # (..., splits, 6)
    with np.errstate(invalid="ignore"):
        rA, rB = np.nanmean(r[..., 0], -1), np.nanmean(r[..., 1], -1)
        bt = np.nanmean(np.nanmean(r[..., 2:], -1), -1)
    return np.sqrt(np.clip(rA, 0, None) * np.clip(rB, 0, None)), bt, rA, rB


def d_stat(A, B):
    within, between, rA, rB = d_from_sums(block_sums(A, B).sum(2))
    return float(within), float(between), float(rA), float(rB)


def boot_se(A, B, rng):
    bs = block_sums(A[:BOOT_SPLITS], B[:BOOT_SPLITS])        # (splits, 6, nblk, 6)
    nblk = bs.shape[2]
    counts = rng.multinomial(nblk, np.full(nblk, 1 / nblk), size=N_BOOT).astype(float)   # (boot, nblk)
    tot = np.einsum("bk,sckq->bscq", counts, bs)             # (boot, splits, 6, 6)
    w, bt, _, _ = d_from_sums(tot)
    return float(np.nanstd(w - bt))


def run(ind):
    rng = np.random.default_rng(C.SEED)
    reg_dir = C.DATA / "regions" / ind
    pairs = pd.read_csv(reg_dir / "pairs.tsv", sep="\t")
    bm = pd.read_parquet(reg_dir / "binmaps.parquet")
    bm = {k: g for k, g in bm.groupby("pair_uid")}
    regions = pd.read_csv(reg_dir / "regions.tsv", sep="\t")
    haps = sorted(regions.hap.unique())
    tr = {h: Truth(h) for h in haps}
    pt = PairTruth(ind)                     # copy B on copy A's bins, base-pair precise (stage 3 step 4)
    out = OUT / ind
    out.mkdir(parents=True, exist_ok=True)
    for mod in MODALITIES:
        # ---- region-level reliability
        rrows = []
        for r in regions.itertuples():
            H = tr[r.hap].halves(r.region_id, mod)
            rs = [corr(H[s, 0], H[s, 1]) for s in range(H.shape[0])]
            r_half = float(np.nanmean(rs))
            rrows.append(dict(hap=r.hap, region_id=r.region_id, cls=r.cls, r_half=r_half, rel=sb(r_half),
                              n_bins_truth=int(np.isfinite(tr[r.hap].get(r.region_id, mod)).sum())))
        pd.DataFrame(rrows).to_csv(out / f"regions_{mod}.tsv", sep="\t", index=False)
        # ---- pairs and fake-copy null
        rows, nulls = [], []
        for p in pairs.itertuples():
            m = bm[p.pair_uid]
            ta = tr[p.hap_a].get(p.a, mod)
            tb_all = pt.get(p.pair_uid, mod)                      # B on A's bins, bin-map row order
            ia = m.a_bin.values
            rows_ok = (ia < len(ta)) & np.isfinite(tb_all)
            rows_ok &= np.isfinite(np.where(ia < len(ta), ta[np.minimum(ia, len(ta) - 1)], np.nan))
            ri = np.flatnonzero(rows_ok)
            ia = ia[ri]
            fa, fb = ta[ia], tb_all[ri]
            base = dict(pair_uid=p.pair_uid, kind=p.kind, sd_scope=p.sd_scope, identity=p.identity,
                        n_bins=len(ia))
            if len(ia) < MIN_BINS:
                rows.append({**base, "label": "too_few_bins"})
                continue
            A, B = tr[p.hap_a].halves(p.a, mod)[:, :, ia], pt.halves(p.pair_uid, mod)[:, :, ri]
            within, between, rA, rB = d_stat(A, B)
            D = within - between
            se = boot_se(A, B, rng)
            F = corr(fa, fb)
            relA, relB = sb(rA), sb(rB)
            fcorr = F / np.sqrt(relA * relB) if relA > 0 and relB > 0 else np.nan
            rows.append({**base, "F": F, "r_A": rA, "r_B": rB, "within": within, "between": between, "D": D,
                         "D_arith": (rA + rB) / 2 - between,
                         "se": se, "z": D / se if se > 0 else np.nan, "rel_A": relA, "rel_B": relB,
                         "F_corr": fcorr})
            for side in ("a", "b"):
                Q = (tr[p.hap_a].quarters(p.a, mod)[:, :, ia] if side == "a"
                     else pt.quarters(p.pair_uid, mod)[:, :, ri])               # (splits, 4, n)
                FA, FB = Q[:, [0, 1]], Q[:, [2, 3]]
                w0, b0_, _, _ = d_stat(FA, FB)
                se0 = boot_se(FA, FB, rng)
                nulls.append(dict(pair_uid=p.pair_uid, side=side, n_bins=len(ia), D=w0 - b0_,
                                  z=(w0 - b0_) / se0 if se0 > 0 else np.nan))
        P, N = pd.DataFrame(rows), pd.DataFrame(nulls)
        ok = P.label.isna() if "label" in P else pd.Series(True, index=P.index)
        edges = np.quantile(P.loc[ok, "n_bins"], [0, .25, .5, .75, 1]) if ok.any() else np.array([0, 1])
        edges[0], edges[-1] = 0, np.inf
        P["len_band"] = pd.cut(P.n_bins, edges, labels=False, include_lowest=True)
        N["len_band"] = pd.cut(N.n_bins, edges, labels=False, include_lowest=True)
        thr = N.groupby("len_band").z.quantile(0.975)
        P["z_null975"] = P.len_band.map(thr)
        lab = np.where(P.within < 0.2, "low_signal", np.where(P.z > P.z_null975, "hard", "indistinguishable"))
        P["label"] = np.where(ok, lab, P.get("label"))
        P.to_csv(out / f"pairs_{mod}.tsv", sep="\t", index=False)
        N.to_csv(out / f"null_{mod}.tsv", sep="\t", index=False)
        print(ind, mod, P.groupby(["kind", "label"]).size().unstack(fill_value=0).to_string(),
              "\nnull z 97.5% by length band:", thr.round(2).to_dict(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
