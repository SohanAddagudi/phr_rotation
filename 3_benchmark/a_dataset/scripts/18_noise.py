"""Step 18: noise model v2 and pair labels (P2: labels valid for short pairs) for paralogous and allelic pairs.

The homologous_worse noise model (stage 5) unchanged in its statistics -- F, split-half reliabilities, D = within -
between half correlation, block-bootstrap z, fake-copy null thresholded at its 97.5th percentile per pair-length
quartile band -- with two changes:
  1. bootstrap block = clip(n_bins // NOISE_MIN_BLOCKS, 1, NOISE_BLOCK_MAX) bins instead of a fixed 20: a pair
     with < 40 bins had 1 block, a bootstrap SE of ~0 and an exploding z (the v1 shortest-band null threshold was
     ~10^2-10^16), so short pairs were almost never 'hard'. Every pair now has >= 10 blocks (or one per bin).
  2. a z is only computed when SE > 1e-9 (float noise), else NaN.
Minimum bins per pair: NOISE_MIN_BINS (8). Pairs are processed in parallel; each pair's bootstrap uses its own
generator (seed [SEED, pair index]). Labels: low_signal (sqrt(r_A r_B) < 0.2), hard (z > null 97.5% of its band),
indistinguishable, too_few_bins.
Outputs: $DATA/v2/noise/<ind>/pairs_<mod>.tsv, null_<mod>.tsv
Usage: python 18_noise.py <individual> [workers]
"""
import importlib
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import dx2
from v2io import pairs_all

dx2.use_hw()
sys.path.insert(0, str(dx2.HW / "05_noise"))
N = importlib.import_module("01_noise")
from truth import MODALITIES, PairTruth, Truth  # noqa: E402

G = {}


def init(ind):
    p, b = pairs_all(ind, bm_columns=["pair_uid", "a_bin"])
    G["pairs"] = p
    G["bm"] = {k: g.a_bin.values for k, g in b.groupby("pair_uid")}
    G["tr"] = {h: Truth(h) for h in dx2.haps(ind)}
    G["pt"] = PairTruth(ind)


def zval(d, se):
    return d / se if np.isfinite(se) and se > 1e-9 else np.nan


def one_pair(args):
    i, mod = args
    p = G["pairs"].iloc[i]
    tr, pt = G["tr"], G["pt"]
    rng = np.random.default_rng([dx2.SEED, i])
    ia = G["bm"][p.pair_uid]
    ta = tr[p.hap_a].get(p.a, mod)
    tb_all = pt.get(p.pair_uid, mod)
    ok = (ia < len(ta)) & np.isfinite(tb_all)
    ok &= np.isfinite(np.where(ia < len(ta), ta[np.minimum(ia, len(ta) - 1)], np.nan))
    ri = np.flatnonzero(ok)
    ia = ia[ri]
    base = dict(pair_uid=p.pair_uid, kind=p.kind, identity=p.identity, n_bins=len(ia))
    if len(ia) < dx2.NOISE_MIN_BINS:
        return {**base, "label": "too_few_bins"}, []
    N.BLOCK = int(np.clip(len(ia) // dx2.NOISE_MIN_BLOCKS, 1, dx2.NOISE_BLOCK_MAX))
    N.N_BOOT = dx2.NOISE_N_BOOT
    A, B = tr[p.hap_a].halves(p.a, mod)[:, :, ia], pt.halves(p.pair_uid, mod)[:, :, ri]
    within, between, rA, rB = N.d_stat(A, B)
    D = within - between
    se = N.boot_se(A, B, rng)
    F = N.corr(ta[ia], tb_all[ri])
    relA, relB = N.sb(rA), N.sb(rB)
    fcorr = F / np.sqrt(relA * relB) if relA > 0 and relB > 0 else np.nan
    row = {**base, "block": N.BLOCK, "F": F, "r_A": rA, "r_B": rB, "within": within, "between": between, "D": D,
           "se": se, "z": zval(D, se), "rel_A": relA, "rel_B": relB, "F_corr": fcorr}
    nulls = []
    for side in ("a", "b"):
        Q = tr[p.hap_a].quarters(p.a, mod)[:, :, ia] if side == "a" else pt.quarters(p.pair_uid, mod)[:, :, ri]
        w0, b0, _, _ = N.d_stat(Q[:, [0, 1]], Q[:, [2, 3]])
        se0 = N.boot_se(Q[:, [0, 1]], Q[:, [2, 3]], rng)
        nulls.append(dict(pair_uid=p.pair_uid, side=side, n_bins=len(ia), D=w0 - b0, z=zval(w0 - b0, se0)))
    return row, nulls


def label(P, Nl):
    ok = P.label.isna() if "label" in P else pd.Series(True, index=P.index)
    edges = np.quantile(P.loc[ok, "n_bins"], [0, .25, .5, .75, 1]) if ok.any() else np.array([0, 1])
    edges[0], edges[-1] = 0, np.inf
    edges = np.unique(edges)
    P["len_band"] = pd.cut(P.n_bins, edges, labels=False, include_lowest=True)
    Nl["len_band"] = pd.cut(Nl.n_bins, edges, labels=False, include_lowest=True)
    thr = Nl.groupby("len_band").z.quantile(0.975)
    P["z_null975"] = P.len_band.map(thr)
    lab = np.where(P.within < 0.2, "low_signal", np.where(P.z > P.z_null975, "hard", "indistinguishable"))
    P["label"] = np.where(ok, lab, P.get("label"))
    return P, thr


def run(ind, workers):
    out = dx2.DATA / "noise" / ind
    if (out / "pairs_meth.tsv").exists():
        print(ind, "exists")
        return
    out.mkdir(parents=True, exist_ok=True)
    init(ind)
    n = len(G["pairs"])
    with Pool(workers, initializer=init, initargs=(ind,)) as pool:
        for mod in MODALITIES:
            res = pool.map(one_pair, [(i, mod) for i in range(n)], chunksize=16)
            P = pd.DataFrame([r for r, _ in res])
            Nl = pd.DataFrame([x for _, nn in res for x in nn])
            # paralogous and allelic pairs are calibrated separately (different depth / similarity regimes)
            parts, thrs = [], {}
            for grp, idx in P.groupby(P.kind.str.startswith("AL")).groups.items():
                Pg, Ng = P.loc[idx].copy(), Nl[Nl.pair_uid.isin(P.loc[idx, "pair_uid"])].copy()
                Pg, thr = label(Pg, Ng)
                parts.append(Pg)
                thrs["allelic" if grp else "paralog"] = thr.round(2).to_dict()
            P = pd.concat(parts).sort_index()
            P.to_csv(out / f"pairs_{mod}.tsv", sep="\t", index=False)
            Nl.to_csv(out / f"null_{mod}.tsv", sep="\t", index=False)
            print(ind, mod, P.groupby(["kind", "label"]).size().unstack(fill_value=0).to_string(),
                  "\nnull z 97.5% by length band:", thrs, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
