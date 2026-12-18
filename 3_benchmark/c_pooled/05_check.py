"""Step 5 (env mp_torch, CPU): checks of the pooled subset and its replicate r (the numbers of the talk's "is the
data reliable" slides). -> results/tables/benchmark/checks.txt, replicate_r.tsv, normal_pair_balance.tsv
 1 pooled sums re-derived from the full dataset for a random sample of pooled units (must match exactly); single-tier
   rows and every *_ind column equal to iter4's
 2 registration of the paralog rows: a row's own single-person FIRE fraction vs the fraction pooled over the OTHER
   people of its unit, and of the units 1, 2, 4, 8 cells away (the correlation must peak at shift 0)
 3 registration of the normal bins: own haplotype's fraction vs the fraction pooled over the OTHER people, and of the
   bins 1, 2, 4, 8 bins away
 4 matched normal pairs: depth, people, haplotypes, activity of the pooled normal bins beside their paralog
   counterpart bins (standardised mean differences)
 5 loaders and folds: the trainers' Fold (lib/folds.py) on the new subset; no family on two sides
 6 replicate r of the copy difference on the test rows of all folds, per tier (pooled: halves of the people; single:
   fibre / read halves of one person), paralogs and matched normal pairs
"""
import os

import numpy as np
import pandas as pd

import pool_config as C

os.environ["PHR_SUBSET"] = C.SUBSET_OUT
from lib import folds  # noqa: E402
from lib import subset as dev  # noqa: E402

LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def wr(x, y, w=None):
    w = np.ones(len(x)) if w is None else w
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def rep_r(h1, h2, w):
    """Fisher-z mean over the splits of r(half 1, half 2); h: (splits, rows)."""
    return float(np.tanh(np.mean([np.arctanh(wr(h1[s], h2[s], w)) for s in range(len(h1))])))


def smd(a, b):
    return (np.nanmean(a) - np.nanmean(b)) / np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)


def main():
    C.RES.mkdir(parents=True, exist_ok=True)
    b = dev.load_bins_all()
    b4 = dev.load_bins(version=C.SUBSET_IN)
    un = pd.read_parquet(C.DATA / "units" / "units.parquet")
    rows = pd.read_parquet(C.DATA / "units" / "rows.parquet")
    pooled = (b.tier == "pooled").to_numpy()
    par = b.kind.isin(C.PARALOG).to_numpy()
    say(f"iter6 rows {len(b):,} (= iter4's {len(b4):,}); pooled tier {pooled.sum():,} rows, {b.unit[pooled].nunique():,} units, "
        f"{b.family_a[pooled].nunique():,} families; single tier (confident paralogs) "
        f"{int((par & b.confident & ~pooled).sum()):,} rows, {b.family_a[par & b.confident & ~pooled].nunique():,} families")
    # ---- 1
    rng = np.random.default_rng(0)
    us = rng.choice(b.unit[pooled].unique(), 2000, replace=False)
    rr = rows[rows.unit.isin(us)]
    cnt = pd.read_parquet(C.COUNTS, columns=["kA", "nA", "kB", "nB"]).iloc[rr.i.to_numpy()]
    s = cnt.groupby(rr.unit.to_numpy()).sum()
    bu = b[pooled].drop_duplicates("unit").set_index("unit").loc[s.index]
    d = max(float(np.abs(s[c].to_numpy() - bu[c].to_numpy()).max()) for c in ("kA", "nA", "kB", "nB"))
    lab = np.abs(np.log1p(100 * s.kA / s.nA).to_numpy() - bu.A.to_numpy()).max()
    same = all(np.array_equal(b[c][~pooled].to_numpy(), b4[c][~pooled].to_numpy(), equal_nan=True) for c in ("A", "B", "dT", "kA", "nA"))
    ind = all(np.array_equal(b[c + "_ind"].to_numpy(), b4[c].to_numpy(), equal_nan=True) for c in ("A", "B", "dT", "kA", "nA"))
    say(f"1 pooled sums of 2,000 random units re-derived from bins_counts: max |difference| {d:.3g}; label {lab:.2g}; "
        f"single-tier rows equal to iter4: {same}; *_ind equal to iter4: {ind}; row order equal: {(b.i.to_numpy() == b4.i.to_numpy()).all()}")
    assert d == 0 and lab < 1e-5 and same and ind
    # ---- 2
    own = (b.kA_ind / b.nA_ind).to_numpy()
    say("2 registration (paralogs): r(own single-person fraction of copy A, pooled fraction of the OTHER people) by cell shift")
    ur = b.unit_raw.to_numpy()
    for nm, mk in (("pooled rows", pooled),):
        u0 = ur[mk]
        line = []
        for sh in (0, 1, -1, 2, 4, 8):
            if sh == 0:
                v, ok = u0, np.ones(len(u0), bool)
            else:
                q = pd.DataFrame(dict(locA=un.locA.to_numpy()[u0], locB=un.locB.to_numpy()[u0],
                                      cellA=un.cellA.to_numpy()[u0] + sh, repB0=un.repB.to_numpy()[u0], r=np.arange(len(u0))))
                j = q.merge(un[["locA", "locB", "cellA", "repB", "unit"]], on=["locA", "locB", "cellA"], how="inner")
                j["d"] = (j.repB - j.repB0).abs()
                j = j.sort_values("d").drop_duplicates("r")
                j = j[j.d <= 128 * abs(sh) + C.B_TOL]
                ok = np.zeros(len(u0), bool)
                ok[j.r.to_numpy()] = True
                v = np.zeros(len(u0), np.int64)
                v[j.r.to_numpy()] = j.unit.to_numpy()
                v = v[ok]
            kk, nn = un.kA.to_numpy()[v].astype(float), un.nA.to_numpy()[v].astype(float)
            if sh == 0:
                kk, nn = kk - b.kA_ind.to_numpy()[mk][ok], nn - b.nA_ind.to_numpy()[mk][ok]
            good = nn > 0
            w = dev.du.weights(b[mk][ok][good].reset_index(drop=True))
            line.append(f"{sh:+d}: {wr(own[mk][ok][good], (kk / np.maximum(nn, 1))[good], w):.3f}")
        say(f"   {nm} ({int(mk.sum()):,}): " + "  ".join(line))
    # ---- 3
    nb = dev.load_normal_all()
    z = np.load(C.DATA / "normal" / "people.npz")
    K, N = z["k"].sum(0), z["n"].sum(0)
    npool = (nb.tier == "pooled").to_numpy()
    own_n = (nb.k_ind / nb.n_ind.clip(lower=1)).to_numpy()
    reg = pd.factorize(nb.region)[0]
    say(f"3 registration (normal bins; {npool.mean():.1%} pooled): r(own haplotype's fraction, fraction pooled over the OTHER people) by bin shift")
    pi = pd.Categorical(nb.individual, categories=list(z["people"])).codes
    kp, np_ = z["k"][pi, np.arange(len(nb))], z["n"][pi, np.arange(len(nb))]          # the bin's own person (both haplotypes)
    line = []
    for sh in (0, 1, -1, 2, 4, 8):
        j = np.arange(len(nb)) + sh
        ok = (j >= 0) & (j < len(nb))
        ok &= reg[j.clip(0, len(nb) - 1)] == reg
        ok &= npool & npool[j.clip(0, len(nb) - 1)]
        jj = j[ok]
        kk, nn = K[jj] - kp[jj], N[jj] - np_[jj]
        good = nn > 0
        line.append(f"{sh:+d}: {wr(own_n[ok][good], (kk / np.maximum(nn, 1))[good]):.3f}")
    say("   " + "  ".join(line))
    # ---- 4
    NP = dev.normal_pairs()
    say(f"4 matched normal pairs: {len(NP):,} bins of {NP.pair.nunique():,} pairs; counterpart paralog bin pooled "
        f"{(NP.cp_tier == 'pooled').mean():.1%}; normal bins pooled over the same people {(NP.tier == 'pooled').mean():.1%} "
        f"(not possible for {((NP.cp_tier == 'pooled') & (NP.tier != 'pooled')).mean():.1%}: not lifted or too few people)")
    q = NP[NP.tier == "pooled"]
    cp = b.iloc[q.cp.to_numpy()]
    bal = []
    for nm, a, c in (("fibres (log)", np.log((q.depth1 + q.depth2) / 2), np.log(q.cp_depth)),
                     ("people", q.people, q.cp_people), ("haplotypes", q.haps, q.cp_haps),
                     ("active (share)", q.active.astype(float), q.cp_active.astype(float)),
                     ("FIRE level, pair mean", (q.A1 + q.A2) / 2, ((cp.A + cp.B) / 2).to_numpy())):
        bal.append(dict(covariate=nm, normal_mean=float(np.nanmean(a)), paralog_mean=float(np.nanmean(c)), smd=float(smd(np.asarray(a, float), np.asarray(c, float)))))
    q = NP[NP.tier == "single"]
    cp = b.iloc[q.cp.to_numpy()]
    bal.append(dict(covariate="single tier: fibres (log)", normal_mean=float(np.nanmean(np.log((q.depth1 + q.depth2) / 2))),
                    paralog_mean=float(np.nanmean(np.log(((cp.depthA_ind + cp.depthB_ind) / 2)))),
                    smd=float(smd(np.log((q.depth1 + q.depth2) / 2).to_numpy(), np.log(((cp.depthA_ind + cp.depthB_ind) / 2)).to_numpy()))))
    bal = pd.DataFrame(bal)
    bal.to_csv(C.RES / "normal_pair_balance.tsv", sep="\t", index=False)
    say("   pooled normal pair bins vs their paralog counterpart bins (standardised mean difference):")
    for r in bal.itertuples():
        say(f"     {r.covariate:28s} normal {r.normal_mean:8.3f}  paralog {r.paralog_mean:8.3f}  smd {r.smd:+.3f}")
    # ---- 5
    say("5 folds (trainer Fold): fit / validation / test pair rows; test pooled / pooled active; families fit / val / test")
    fam = b.family_a.to_numpy()
    for k in range(5):
        Fd = folds.Fold(b, nb, NP, k)
        say(f"   fold {k}: {len(Fd.fit_p):,} / {len(Fd.val_p):,} / {len(Fd.ite):,}; {int(pooled[Fd.ite].sum()):,} / "
            f"{int((pooled & b.active.to_numpy())[Fd.ite].sum()):,}; {len(set(fam[Fd.fit_p]))} / {len(set(fam[Fd.val_p]))} / "
            f"{len(set(fam[Fd.ite]))}; RNA share of test rows {Fd.has[Fd.ite, 1].mean():.2f}")
        assert not (set(fam[Fd.fit_p]) & set(fam[Fd.ite])) and not (set(fam[Fd.val_p]) & set(fam[Fd.ite]))
    # ---- 6
    Hh, Mh = dev.halves(), dev.modality_halves()
    te = np.zeros(len(b), bool)
    for k in range(5):
        te |= dev.split(b, k)[1]
    te &= par
    act = b.active.to_numpy(bool)
    rpool = (b.tier_rna == "pooled").to_numpy()
    rc = b.confident_rna.fillna(False).to_numpy(bool)
    say(f"6 replicate r of the copy difference, paralog test rows of all folds ({int(te.sum()):,} rows)")
    reps = []
    for nm, HA, HB, mk in (("FIRE pooled, active", Hh["pair_fire_A"], Hh["pair_fire_B"], te & pooled & act),
                           ("FIRE pooled, all", Hh["pair_fire_A"], Hh["pair_fire_B"], te & pooled),
                           ("FIRE single", Hh["pair_fire_A"], Hh["pair_fire_B"], te & ~pooled),
                           ("FIRE all (hybrid)", Hh["pair_fire_A"], Hh["pair_fire_B"], te),
                           ("RNA pooled", Mh["pair_rna_A"], Mh["pair_rna_B"], te & rc & rpool),
                           ("RNA single", Mh["pair_rna_A"], Mh["pair_rna_B"], te & rc & ~rpool),
                           ("RNA all (hybrid)", Mh["pair_rna_A"], Mh["pair_rna_B"], te & rc)):
        mk = mk & np.isfinite(HA).all((0, 1)) & np.isfinite(HB).all((0, 1))
        w = dev.du.weights(b[mk].reset_index(drop=True))
        r = rep_r(HA[:, 0, mk] - HB[:, 0, mk], HA[:, 1, mk] - HB[:, 1, mk], w)
        say(f"   {nm:22s}: rows {int(mk.sum()):9,} units {b.unit[mk].nunique():9,} families {b.family_a[mk].nunique():5d}  replicate r {r:.3f}")
        reps.append(dict(set=nm, rows=int(mk.sum()), families=int(b.family_a[mk].nunique()), replicate_r=r))
    z = np.load(dev.path() / "normal_pairs_halves.npz")
    h1, h2 = z["h1"], z["h2"]
    fin = np.isfinite(h1).all((0, 1)) & np.isfinite(h2).all((0, 1))
    for nm, mk in (("normal pairs pooled, active", (NP.tier == "pooled") & NP.active), ("normal pairs pooled, all", NP.tier == "pooled"),
                   ("normal pairs single", NP.tier == "single"), ("normal pairs all", NP.tier != "")):
        mk = mk.to_numpy() & fin
        pr = NP.pair.to_numpy()[mk]
        w = 1.0 / pd.Series(pr).groupby(pr).transform("size").to_numpy(float)
        r = rep_r(h1[:, 0, mk] - h2[:, 0, mk], h1[:, 1, mk] - h2[:, 1, mk], w)
        say(f"   {nm:28s}: rows {int(mk.sum()):9,} pairs {len(set(pr)):6,}  replicate r {r:.3f}")
        reps.append(dict(set=nm, rows=int(mk.sum()), families=len(set(pr)), replicate_r=r))
    pd.DataFrame(reps).to_csv(C.RES / "replicate_r.tsv", sep="\t", index=False, float_format="%.4f")
    (C.RES / "checks.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
