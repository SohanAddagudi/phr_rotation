"""Step 19: per-bin table of one person (paralogous and allelic pairs).

For every pair and every homologous bin (copy-A 128 bp bin; copy B over the exact bases aligned to it) with FIRE truth
in both copies (pairs need >= PAIR_MIN_BINS such bins):
  truth     per modality (fire; meth with suffix _m): A, B, dT = A - B; dd, aa, bb = mean over the 20 fiber splits of
            half1 x half2 of dT, A, B (independent fibers: mean(dd) estimates the true squared difference);
            dh1, dh2, ah1, ah2, bh1, bh2 split-averaged halves; depthA, depthB; half_ok (FIRE halves in every split)
  sequence  mismatches / indels between the copies' aligned bases and divergence in +-w-bin windows (dupli_pred step 2
            functions); local alignment identity
  placement q20A / q20B, q1A / q1B: fraction of fiber bases from MAPQ >= 20 / >= 1 reads (copy B over its exact
            interval); confident = half_ok and q20 >= MAPQ_MIN in both copies
  segments  seg_a, seg_b: the segment (step 12) of copy A's bin and of copy B's interval midpoint ('' for unique
            allelic loci, which are their own units)
  genomic   a_start, b_start, b_end; rc_b (copy B on the opposite strand)
Output: $DATA/v2/bins/<ind>.parquet
Usage: python 19_bins.py <individual>
"""
import importlib
import sys

import numpy as np
import pandas as pd
import py2bit

import dx2
from v2io import pairs_all, regions_all

dx2.use_hw()
import genomes as G  # noqa: E402
from truth import PairTruth, Truth, resample_bins  # noqa: E402

sys.path.insert(0, str(dx2.DP))
SEQ = importlib.import_module("02_seqdiff")          # counts(), rc()
CONTEXT_W = [0, 1, 4, 16, 80]


def prod(X):
    with np.errstate(invalid="ignore"):
        return np.nanmean(X[:, 0] * X[:, 1], axis=0)


def seqdiff(sa, sb, m, nA):
    n = len(m)
    res = np.zeros((n, 4), np.int32)
    for k, (ab, lo, hi, st) in enumerate(zip(m.a_bin.values, m.b_lo.values, m.b_hi.values, m.strand.values)):
        a = sa[ab * dx2.BIN:(ab + 1) * dx2.BIN]
        b = sb[lo:hi]
        if st == "-":
            b = SEQ.rc(b)
        res[k] = SEQ.counts(a, b)
    div = res[:, 0] + res[:, 3]
    hom = np.zeros(nA, bool)
    dv = np.zeros(nA, np.int64)
    hom[m.a_bin.values] = True
    dv[m.a_bin.values] = div
    cs_d, cs_h = np.r_[0, np.cumsum(dv)], np.r_[0, np.cumsum(hom)]
    d = dict(mism=res[:, 0], ins_bp=res[:, 1], del_bp=res[:, 2], indel_ev=res[:, 3], div=div.astype(np.int32))
    ab = m.a_bin.values
    for w in CONTEXT_W:
        lo, hi = ab - w, ab + w + 1
        lo_c, hi_c = np.clip(lo, 0, nA), np.clip(hi, 0, nA)
        d[f"div_w{w}"] = (cs_d[hi_c] - cs_d[lo_c]).astype(np.int32)
        d[f"nonhom_w{w}"] = ((hi_c - lo_c) - (cs_h[hi_c] - cs_h[lo_c])).astype(np.int32)
        d[f"ident_w{w}"] = (lo >= 0) & (hi <= nA) & (d[f"div_w{w}"] == 0) & (d[f"nonhom_w{w}"] == 0)
    return d


def run(ind):
    out = dx2.DATA / "bins" / f"{ind}.parquet"
    if out.exists():
        print(ind, "exists")
        return
    pairs, bm = pairs_all(ind)
    reg = regions_all(ind).set_index(["hap", "region_id"])
    segs = pd.read_parquet(dx2.DATA / "regions" / ind / "segments.parquet")
    bounds = {(h, r): np.r_[g.start.values, g.end.values[-1]] for (h, r), g in segs.sort_values("k").groupby(["hap", "region_id"])}
    bmg = {k: g.reset_index(drop=True) for k, g in bm.groupby("pair_uid")}
    tr = {h: Truth(h) for h in dx2.haps(ind)}
    pt = PairTruth(ind)
    mq = {h: np.load(dx2.DATA / "bins" / "mapq" / f"{h}.npz") for h in dx2.haps(ind)}
    tbs = {h: py2bit.open(str(G.Hap(h).twobit)) for h in dx2.haps(ind)}
    seq_cache = {}

    def seq(h, r):
        if (h, r) not in seq_cache:
            if len(seq_cache) > 64:
                seq_cache.clear()
            x = reg.loc[(h, r)]
            seq_cache[(h, r)] = tbs[h].sequence(x.contig, int(x.start), int(x.end)).upper()
        return seq_cache[(h, r)]

    rows = []
    for p in pairs.itertuples():
        m = bmg[p.pair_uid]
        ta = tr[p.hap_a].get(p.a, "fire")
        tb = pt.get(p.pair_uid, "fire")
        ia = m.a_bin.values
        inside = ia < len(ta)
        ok = inside & np.isfinite(tb) & np.isfinite(np.where(inside, ta[np.minimum(ia, len(ta) - 1)], np.nan))
        ri = np.flatnonzero(ok)
        if len(ri) < dx2.PAIR_MIN_BINS:
            continue
        mm = m.iloc[ri].reset_index(drop=True)
        ia = ia[ri]
        ra, rb = reg.loc[(p.hap_a, p.a)], reg.loc[(p.hap_b, p.b)]
        full_b = pt.z[f"{p.pair_uid}|full"][:, ri]
        span = np.maximum(mm.b_hi.values - mm.b_lo.values, 1)
        d = dict(pair_uid=p.pair_uid, row=ri.astype(np.int32), a_bin=ia.astype(np.int32),
                 b_lo=mm.b_lo.values, b_hi=mm.b_hi.values, identity=mm.identity.values.astype(np.float32),
                 rc_b=mm.strand.values == "-",
                 a_start=int(ra.start) + ia.astype(np.int64) * dx2.BIN, b_start=int(rb.start) + mm.b_lo.values,
                 b_end=int(rb.start) + mm.b_hi.values,
                 depthA=tr[p.hap_a].depth(p.a)[ia].astype(np.float32), depthB=(full_b[0] / span).astype(np.float32))
        for mod, sfx in (("fire", ""), ("meth", "_m")):
            A = tr[p.hap_a].get(p.a, mod)[ia]
            B = pt.get(p.pair_uid, mod)[ri]
            Ah = tr[p.hap_a].halves(p.a, mod)[:, :, ia]
            Bh = pt.halves(p.pair_uid, mod)[:, :, ri]
            Dh = Ah - Bh
            if mod == "fire":
                d["half_ok"] = np.isfinite(Dh).all(axis=(0, 1))
            with np.errstate(invalid="ignore"):
                d.update({f"A{sfx}": A, f"B{sfx}": B, f"dT{sfx}": A - B, f"dd{sfx}": prod(Dh), f"aa{sfx}": prod(Ah),
                          f"bb{sfx}": prod(Bh), f"dh1{sfx}": np.nanmean(Dh[:, 0], 0), f"dh2{sfx}": np.nanmean(Dh[:, 1], 0),
                          f"ah1{sfx}": np.nanmean(Ah[:, 0], 0), f"ah2{sfx}": np.nanmean(Ah[:, 1], 0),
                          f"bh1{sfx}": np.nanmean(Bh[:, 0], 0), f"bh2{sfx}": np.nanmean(Bh[:, 1], 0)})
        za, zb = mq[p.hap_a][p.a], mq[p.hap_b][p.b]
        for k, name in ((0, "q20"), (1, "q1")):
            d[f"{name}A"] = za[k][np.minimum(ia, za.shape[1] - 1)]
            d[f"{name}B"] = resample_bins(np.nan_to_num(zb[k]), mm.b_lo.values, mm.b_hi.values).astype(np.float32)
        d.update(seqdiff(seq(p.hap_a, p.a), seq(p.hap_b, p.b), mm, -(-int(ra.end - ra.start) // dx2.BIN)))
        if p.kind == "AL_unique":
            d["seg_a"], d["seg_b"] = "", ""
        else:
            ba, bb = bounds[(p.hap_a, p.a)], bounds[(p.hap_b, p.b)]
            ka = np.searchsorted(ba, ia.astype(np.int64) * dx2.BIN + dx2.BIN // 2, side="right") - 1
            kb = np.searchsorted(bb, (mm.b_lo.values + mm.b_hi.values) // 2, side="right") - 1
            d["seg_a"] = [f"{p.hap_a}|{p.a}|{k}" for k in ka]
            d["seg_b"] = [f"{p.hap_b}|{p.b}|{k}" for k in kb]
        df = pd.DataFrame(d)
        rows.append(df.astype({c: np.float32 for c in df.columns if df[c].dtype == np.float64}))
    df = pd.concat(rows, ignore_index=True)
    df["confident"] = df.half_ok & (np.minimum(df.q20A, df.q20B) >= dx2.MAPQ_MIN)
    df.insert(1, "individual", ind)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(ind, df.pair_uid.nunique(), "pairs,", len(df), "bins,", int(df.confident.sum()), "confident", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
