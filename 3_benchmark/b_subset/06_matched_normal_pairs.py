"""Step 6 (env dx2; subsets with DEV_NORMAL_PAIRS = matched, iter4): normal pairs MATCHED to the paralog test pairs.

The random normal pairs (03_halves.py: two random normal test regions of one haplotype and fold, compared bin j with bin
j) differ from paralog pairs in length, activity, depth, sequence composition and genome position, so a model's
paralog-vs-normal gap mixes "homologous copy" with those confounders. Here every paralog test pair gets ONE normal
pseudo-pair built to look like it on everything except homology:

Unit (paralog side): a paralog pair (kind SD / PHR / PHR_SD) on its test bins in fold k (fold_a = fold_b = k, not
exclude_test, confident). Covariates over those bins:
  length      L = number of test bins (the normal segments have exactly L bins, at most NORMAL_BINS)
  chromosome  same contig for both copies or not (exact stratum when the fold's normal regions allow it), and for
              same-contig pairs log10 distance between the copies
  activity    pair-mean FIRE level (A + B) / 2 and pair-mean Kinnex RNA level (RNA-confident bins), log1p scale as the
              targets; pair-mean fibre depth (log). The pair MEAN, never each copy's own level: matching copies' own
              levels would match on the outcome (their difference)
  sequence    GC of each copy (low, high), log10 distance of each copy to its contig end (low, high)
Candidates (normal side): pairs of normal test regions of the SAME haplotype and fold (so the pair is test in the same
fold model as the paralog pair, and normal halves exist: dataset 4.0.0), including two non-overlapping segments of one
region (paralog copies are often < 100 kb apart; distinct regions are Mb apart), segments of L bins at offsets on a
STEP-bin grid, same covariates over the bins confident in both. Distance: Euclidean on covariates scaled
by the paralog units' SD (missing RNA dropped from that unit's distance). Greedy nearest neighbour, each candidate
segment pair used once, units in random order (DEV_SEED).
Outputs ($DATA/iter/<DEV_VERSION>/): normal_pairs.parquet (dev.normal_pairs format: pair, region1, region2, hap, fold,
i1, i2, j = offset in region1; + j2, unit = matched paralog pair_uid), normal_match.tsv (per unit: paralog and matched
covariates), results/normal_match_balance_<DEV_VERSION>.tsv (standardised mean differences of every covariate, paralog
vs random normal pairs and vs matched normal pairs), a "normal_match" section in manifest.json.
Usage: python dev/06_matched_normal_pairs.py
"""
import hashlib
import json

import numpy as np
import pandas as pd

import subset_config as C  # noqa: E402
from lib import subset as dev  # noqa: E402

STEP = 16                     # offset grid of the normal segments, bins
KINDS = ("SD", "PHR", "PHR_SD")
COV = ["fire", "rna", "depth", "gc_lo", "gc_hi", "tel_lo", "tel_hi", "dist"]


def gc_bins(hap, contig, starts):
    s = [dev.sequence(hap, contig, int(a), int(a) + C.BIN) for a in starts]
    return np.array([(x.count("G") + x.count("C")) / max(1, C.BIN - x.count("N")) for x in s])


def tel(hap, contig, pos):
    n = dev._twobit(hap).chroms(contig)
    return np.log10(np.maximum(1, np.minimum(pos, n - pos)))


def units():
    """Paralog test units: one row per (pair_uid, fold) with its covariates."""
    b = dev.load_bins(["pair_uid", "kind", "hap_a", "hap_b", "a_contig", "b_contig", "a_start", "b_start", "fold_a",
                       "fold_b", "exclude_test", "confident", "A", "B", "depthA", "depthB"])
    m = dev.load_modalities()[["A_rna", "B_rna", "confident_rna"]]
    b = pd.concat([b, m], axis=1)
    b = b[b.kind.isin(KINDS) & (b.fold_a == b.fold_b) & ~b.exclude_test & b.confident].copy()
    for c in ("hap_a", "hap_b", "a_contig", "b_contig", "kind"):
        b[c] = b[c].astype(str)
    b["gcA"] = np.nan
    b["gcB"] = np.nan
    for side, h, c, s in (("A", "hap_a", "a_contig", "a_start"), ("B", "hap_b", "b_contig", "b_start")):
        for (hap, contig), g in b.groupby([h, c]):
            b.loc[g.index, f"gc{side}"] = gc_bins(hap, contig, g[s].to_numpy())
            b.loc[g.index, f"tel{side}"] = tel(hap, contig, g[s].to_numpy())
    rna = np.where(b.confident_rna, (b.A_rna + b.B_rna) / 2, np.nan)
    b = b.assign(fire=(b.A + b.B) / 2, rna=rna, depth=np.log((b.depthA + b.depthB) / 2 + 1),
                 same=(b.hap_a == b.hap_b) & (b.a_contig == b.b_contig),
                 dist=np.log10(np.abs(b.a_start - b.b_start) + 1))
    U = b.groupby("pair_uid").agg(kind=("kind", "first"), hap=("hap_a", "first"), fold=("fold_a", "first"),
                                   L=("fire", "size"), same=("same", "first"), fire=("fire", "mean"),
                                   rna=("rna", "mean"), depth=("depth", "mean"), gcA=("gcA", "mean"),
                                   gcB=("gcB", "mean"), telA=("telA", "mean"), telB=("telB", "mean"),
                                   dist=("dist", "median")).reset_index()
    U["L"] = U.L.clip(upper=C.NORMAL_BINS)
    U["gc_lo"], U["gc_hi"] = np.minimum(U.gcA, U.gcB), np.maximum(U.gcA, U.gcB)
    U["tel_lo"], U["tel_hi"] = np.minimum(U.telA, U.telB), np.maximum(U.telA, U.telB)
    U.loc[~U.same, "dist"] = np.nan
    return U.drop(columns=["gcA", "gcB", "telA", "telB"])


def normal_tracks():
    """Per normal region: arrays over its NORMAL_BINS bins (fire, rna, depth, gc, tel, confident) + its rows."""
    n = pd.concat([dev.load_normal(), dev.load_normal_modalities()[["A_rna", "confident_rna"]]], axis=1)
    reg = dev.normal_regions().set_index("region")
    T = {}
    for region, g in n.groupby("region"):
        r = reg.loc[region]
        j = ((g.start.to_numpy() - int(r.start)) // C.BIN).astype(int)
        a = {k: np.full(C.NORMAL_BINS, np.nan) for k in ("fire", "rna", "depth", "gc", "tel")}
        row = np.full(C.NORMAL_BINS, -1)
        conf = np.zeros(C.NORMAL_BINS, bool)
        a["fire"][j] = g.A.to_numpy(float)
        a["rna"][j] = np.where(g.confident_rna, g.A_rna, np.nan)
        a["depth"][j] = np.log(g.n.to_numpy(float) / C.BIN + 1)      # fibre depth (n = covered bp), as depthA = nA / BIN
        starts = int(r.start) + np.arange(C.NORMAL_BINS) * C.BIN
        a["gc"] = gc_bins(r.hap, r.contig, starts)
        a["tel"] = tel(r.hap, r.contig, starts)
        row[j] = g.index.to_numpy()
        conf[j] = g.confident.to_numpy(bool)
        T[region] = dict(a, row=row, conf=conf, hap=r.hap, fold=int(r.fold), contig=r.contig, start=int(r.start))
    return T


def seg_means(t, L, offs):
    """Means of each track over [o, o + L) for every offset o (bins confident and finite), and the confident share."""
    out = {}
    for k in ("fire", "rna", "depth", "gc", "tel"):
        m = t["conf"] & np.isfinite(t[k])
        cs = np.r_[0, np.cumsum(np.where(m, t[k], 0.0))]
        cn = np.r_[0, np.cumsum(m)]
        n = cn[offs + L] - cn[offs]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(n > 0, (cs[offs + L] - cs[offs]) / n, np.nan)
    cc = np.r_[0, np.cumsum(t["conf"])]
    out["cf"] = (cc[offs + L] - cc[offs]) / L
    return out


def candidates(T, regs, L):
    """Segment pairs of L bins of two different regions (offset grid STEP; each segment >= half confident): covariates
    from each segment's own confident bins (the pairs keep only bins confident in both)."""
    offs = np.unique(np.r_[np.arange(0, C.NORMAL_BINS - L + 1, STEP), C.NORMAL_BINS - L])
    S = {r: seg_means(T[r], L, offs) for r in regs}
    parts = []
    for r1 in regs:
        for r2 in regs:
            if r1 > r2:           # unordered (copy-level covariates are sorted low / high)
                continue
            a, b = S[r1], S[r2]
            ok = (a["cf"][:, None] >= 0.5) & (b["cf"][None, :] >= 0.5)
            o1, o2 = np.meshgrid(offs, offs, indexing="ij")
            if r1 == r2:          # two non-overlapping segments of one region: the close (tandem-like) pairs
                ok &= o2 - o1 >= L
            if not ok.any():
                continue
            mean2 = lambda k: (a[k][:, None] + b[k][None, :]) / 2  # noqa: E731
            same = T[r1]["contig"] == T[r2]["contig"]
            dist = (np.log10(np.abs((T[r1]["start"] + o1 * C.BIN) - (T[r2]["start"] + o2 * C.BIN)) + 1.0)
                    if same else np.full(o1.shape, np.nan))
            g1, g2 = np.broadcast_arrays(a["gc"][:, None], b["gc"][None, :])
            e1, e2 = np.broadcast_arrays(a["tel"][:, None], b["tel"][None, :])
            d = dict(region1=r1, region2=r2, o1=o1[ok], o2=o2[ok], same=same, fire=mean2("fire")[ok],
                     rna=mean2("rna")[ok], depth=mean2("depth")[ok], gc_lo=np.minimum(g1, g2)[ok],
                     gc_hi=np.maximum(g1, g2)[ok], tel_lo=np.minimum(e1, e2)[ok], tel_hi=np.maximum(e1, e2)[ok],
                     dist=dist[ok])
            parts.append(pd.DataFrame(d))
    cols = ["region1", "region2", "o1", "o2", "same"] + COV
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def match(U, T):
    rng = np.random.default_rng(C.DEV_SEED)
    sd = U[COV].std().replace(0, 1).to_numpy()
    regs = pd.DataFrame([(k, v["hap"], v["fold"]) for k, v in T.items()], columns=["region", "hap", "fold"])
    out = []
    for (hap, fold), g in U.groupby(["hap", "fold"]):
        rr = sorted(regs.region[(regs.hap == hap) & (regs.fold == fold)])
        if len(rr) < 2:
            continue
        used, cache = set(), {}
        for u in g.iloc[rng.permutation(len(g))].itertuples():
            if u.L not in cache:
                cache[u.L] = candidates(T, rr, int(u.L))
            cand = cache[u.L]
            if cand.empty:
                continue
            pool = cand[cand.same == u.same] if (cand.same == u.same).any() else cand
            x = np.array([getattr(u, c) for c in COV], float)
            Y = pool[COV].to_numpy(float)
            diff = (Y - x) / sd
            use = np.isfinite(x)
            diff = np.where(np.isfinite(diff), diff, 0.0)[:, use]
            miss = ~np.isfinite(Y[:, use]).all(1) & np.isfinite(x[use]).all()   # e.g. no RNA on the normal side
            d2 = (diff ** 2).sum(1) + miss * 4.0
            key = list(zip(pool.region1, pool.region2, pool.o1, pool.o2))
            for i in np.argsort(d2):
                if key[i] not in used:
                    used.add(key[i])
                    out.append(dict(unit=u.pair_uid, hap=hap, fold=fold, L=int(u.L), **pool.iloc[i].to_dict()))
                    break
    return pd.DataFrame(out)


def smd(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2) if len(a) > 1 and len(b) > 1 else np.nan


def random_pair_covariates(T):
    """The same covariates for the random normal pairs (03_halves.py), whole regions."""
    R = pd.read_parquet(dev.path() / "normal_pairs_random.parquet")[["region1", "region2"]].drop_duplicates()
    rows = []
    for r in R.itertuples():
        c = candidates(T, sorted([r.region1, r.region2]), C.NORMAL_BINS)
        if len(c):
            rows.append(c.iloc[0])
    return pd.DataFrame(rows)


def main():
    assert C.DEV_NORMAL_PAIRS == "matched", "this subset uses the random normal pairs (03_halves.py)"
    U = units()
    print(f"{len(U):,} paralog test units; per kind {U.kind.value_counts().to_dict()}", flush=True)
    T = normal_tracks()
    M = match(U, T)
    print(f"matched {len(M):,} of {len(U):,} units", flush=True)
    rows = []
    for m in M.itertuples():
        t1, t2 = T[m.region1], T[m.region2]
        for t in range(m.L):
            j1, j2 = int(m.o1) + t, int(m.o2) + t
            if t1["conf"][j1] and t2["conf"][j2]:
                rows.append((f"M|{m.unit}", m.region1, m.region2, m.hap, int(m.fold), int(t1["row"][j1]),
                             int(t2["row"][j2]), j1, j2, m.unit))
    NP = pd.DataFrame(rows, columns=["pair", "region1", "region2", "hap", "fold", "i1", "i2", "j", "j2", "unit"])
    NP.to_parquet(dev.path() / "normal_pairs.parquet", index=False)
    MU = U.merge(M, left_on="pair_uid", right_on="unit", suffixes=("", "_normal"))
    MU.to_csv(dev.path() / "normal_match.tsv", sep="\t", index=False)
    RN = random_pair_covariates(T)
    bal = pd.DataFrame([dict(covariate=c, paralog_mean=U[c].mean(), random_normal_mean=RN[c].mean(),
                             matched_normal_mean=MU[f"{c}_normal"].mean(),
                             smd_random=smd(U[c].to_numpy(float), RN[c].to_numpy(float)),
                             smd_matched=smd(MU[c].to_numpy(float), MU[f"{c}_normal"].to_numpy(float)))
                        for c in COV]
                       + [dict(covariate="same_contig", paralog_mean=U.same.mean(), random_normal_mean=RN.same.mean(),
                               matched_normal_mean=MU.same_normal.mean(),
                               smd_random=smd(U.same.to_numpy(float), RN.same.to_numpy(float)),
                               smd_matched=smd(MU.same.to_numpy(float), MU.same_normal.to_numpy(float))),
                          dict(covariate="bins_per_pair", paralog_mean=U.L.mean(),
                               random_normal_mean=float(C.NORMAL_BINS), matched_normal_mean=NP.groupby("pair").size().mean(),
                               smd_random=np.nan, smd_matched=np.nan)])
    bal.to_csv(C.RES / "normal_match_balance.tsv", sep="\t", index=False)
    m = dev.manifest()
    m["normal_match"] = dict(units=len(U), matched=len(M), normal_pairs=int(NP.pair.nunique()), normal_pair_bins=len(NP),
                             step_bins=STEP, covariates=COV + ["same_contig (exact when possible)", "length (exact)"],
                             md5={f: hashlib.md5((dev.path() / f).read_bytes()).hexdigest()
                                  for f in ("normal_pairs.parquet", "normal_match.tsv")})
    (dev.path() / "manifest.json").write_text(json.dumps(m, indent=1, default=str))
    pd.set_option("display.width", 200)
    print(bal.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
