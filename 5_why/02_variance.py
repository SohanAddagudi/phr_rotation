"""Step 2 (env mp_torch, CPU, ~5 min): how large is the real difference between two copies, two people, two
haplotypes, two unrelated regions?

Every number is a MEAN SQUARE OF A TRUE DIFFERENCE, estimated without a noise model from independent replicates:
the product of the same difference measured twice on disjoint molecules (or disjoint people) has the expectation of
the squared true difference, because the two measurement errors are independent.

  quantity            the two things compared                         replicates
  within              copy A - copy B on one haplotype of one person  fibre halves (reads: read halves) of that row
  shared              copy A - copy B, the part common to all people  two different people (every pair of people)
  individual          within - shared: the part of one person's copy difference that the other people do not share
  between_people      the same copy in two different people           fibre halves, both people split
  between_people_phase_matched   the same, only instances whose bins sit within 8 bp of each other on the locus
                      representative (a unit pools bins that can be offset by up to 64 bp between haplotypes)
  between_people_owner   the same without fibre halves of the second person: the owner haplotype's two fibre halves
                      against two DIFFERENT other people's full-depth levels (>= 5 fibres). This is the estimator of
                      the unique regions (their other people have no fibre halves); for the copies it is a cross-check
  allelic (within)    a person's two haplotypes at one locus          fibre halves
  normal (within)     two unrelated single-copy bins of one haplotype fibre halves
  observed            the single-person difference as measured (true difference + sampling noise)

No group is selected on the measurement that is being split: choosing "active" rows by one person's own level makes
that person's two fibre halves negatively dependent (the few FIRE fibres are in one half or the other) and the
products negative. Groups called active / expressed use the level pooled over all people.
FIRE is on the scale of the fraction of fibres (reported in percentage points); RNA on the benchmark's label scale
log(1 + reads per million). Units are weighted as in the benchmark (every family equally; column weighting = family) and,
for the paralogs, also equally per unit (weighting = unit); intervals: 1,000 family resamples either way.
Outputs: results/variance_budget.tsv, results/variance_checks.txt
Usage: python 02_variance.py
"""
import sys

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

OUT = []
CHK = []
MIN_FIB_OTHER = 5                     # another person's level counts with >= 5 fibres on the copy (as for the unique regions)
PHASE_TOL = 8                         # bp: instances of a unit within this distance of its median place are "phase-matched"


WEIGHTING = ["family"]                # current weighting of the units: "family" (the benchmark's: every family equally) or "unit"


def add(assay, group, quantity, boot_vec, n_units, n_fam, scale=1.0):
    p, lo, hi = I.ci(np.asarray(boot_vec) * scale)
    OUT.append(dict(assay=assay, weighting=WEIGHTING[0], group=group, quantity=quantity, ms=p, ms_lo=lo, ms_hi=hi,
                    units=int(n_units), families=int(n_fam)))


def halves_prod(HA, HB):
    """Mean over the splits of (A - B in half 1) x (A - B in half 2): (rows,)."""
    return np.nanmean((HA[:, 0] - HB[:, 0]) * (HA[:, 1] - HB[:, 1]), axis=0)


def between_people(H, unit_code, person_code, nU):
    """Mean-square true difference of one copy between two people, per unit (NaN: fewer than 2 people).
    H (splits, 2, rows): the copy's level in two fibre halves; rows of one person in one unit are averaged first."""
    g, ginv = np.unique(np.stack([unit_code, person_code]), axis=1, return_inverse=True)
    G = g.shape[1]
    cnt = np.bincount(ginv, minlength=G)
    gu = g[0]
    n = np.bincount(gu, minlength=nU).astype(float)
    out = np.zeros(nU)
    S = H.shape[0]
    for s in range(S):
        y1 = np.bincount(ginv, H[s, 0], G) / cnt
        y2 = np.bincount(ginv, H[s, 1], G) / cnt
        s1, s2, s12 = np.bincount(gu, y1, nU), np.bincount(gu, y2, nU), np.bincount(gu, y1 * y2, nU)
        with np.errstate(invalid="ignore", divide="ignore"):
            out += 2 * (n * s12 - s1 * s2) / (n * (n - 1))
    out /= S
    out[n < 2] = np.nan
    return out


def cross_people(d, unit_code, nU):
    """Mean over the pairs of different people of d_p d_q, per unit (NaN: fewer than 2 people); and the within-unit
    sample variance of d."""
    n = np.bincount(unit_code, minlength=nU).astype(float)
    s, ss = np.bincount(unit_code, d, nU), np.bincount(unit_code, d * d, nU)
    with np.errstate(invalid="ignore", divide="ignore"):
        shared = (s * s - ss) / (n * (n - 1))
        var = (ss - s * s / n) / (n - 1)
    shared[n < 2], var[n < 2] = np.nan, np.nan
    return shared, var, n


def owner_vs_others(a1, a2, sf, sff, m):
    """Variance of the true level of one copy (or bin) between haplotypes of different people, without a noise model.
    a1, a2 (splits, items): the owner haplotype's level in two disjoint fibre halves; sf, sff, m (items): sum, sum of
    squares and number of the OTHER people's full-depth levels. For two different other people q != r,
    E[(a1 - f_q)(a2 - f_r)] = Var(true level): the four measurement errors are independent. Returned: twice that, the
    mean-square true difference between two people (NaN: fewer than 2 other people)."""
    s1, s2 = m * a1 - sf, m * a2 - sf
    s12 = m * a1 * a2 - (a1 + a2) * sf + sff
    with np.errstate(invalid="ignore", divide="ignore"):
        est = np.nanmean((s1 * s2 - s12) / (m * (m - 1)), axis=0)
    return np.where(m >= 2, 2 * est, np.nan)


def paralog(assay, U, R, P, HA, HB, d_full, scale):
    """U: units (with weight, family, masks); R: rows (unit code, person code); P: per-person table of these units."""
    nU = len(U)
    uc = R.ucode.to_numpy()
    ok = np.isfinite(HA).all((0, 1)) & np.isfinite(HB).all((0, 1)) & np.isfinite(d_full)
    cnt = np.bincount(uc[ok], minlength=nU).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        within = np.bincount(uc[ok], halves_prod(HA[:, :, ok], HB[:, :, ok]), nU) / cnt
        observed = np.bincount(uc[ok], d_full[ok] ** 2, nU) / cnt
    pc = pd.factorize(R.individual)[0]
    bA = between_people(HA[:, :, ok], uc[ok], pc[ok], nU)
    bB = between_people(HB[:, :, ok], uc[ok], pc[ok], nU)
    between = np.nanmean(np.stack([bA, bB]), 0)
    # the same with phase-matched instances only: a unit pools bins whose centres fall in one 128 bp cell of the locus
    # representative, so two people's bins can be offset by up to 64 bp; here only rows within PHASE_TOL bp of the
    # unit's median position are compared (a positional offset is not a difference between people)
    pmA, pmB = R.pmA.to_numpy(), R.pmB.to_numpy()
    bAm = between_people(HA[:, :, ok & pmA], uc[ok & pmA], pc[ok & pmA], nU)
    bBm = between_people(HB[:, :, ok & pmB], uc[ok & pmB], pc[ok & pmB], nU)
    between_pm = np.nanmean(np.stack([bAm, bBm]), 0)
    shared, var_d, npeople = cross_people(P.d.to_numpy(), P.ucode.to_numpy(), nU)
    with np.errstate(invalid="ignore", divide="ignore"):
        obs_person = np.where(npeople > 0, np.bincount(P.ucode.to_numpy(), P.d.to_numpy() ** 2, nU) / npeople, np.nan)
    # cross-check with the estimator that is used for the unique regions (owner haplotype's fibre halves against the
    # other people's full-depth levels from the per-person table)
    own = []
    for H, col in ((HA, "la"), (HB, "lb")):
        Pv = P[np.isfinite(P[col])]
        su = Pv.groupby("ucode")[col].agg(["sum", "count"]).reindex(np.arange(nU)).fillna(0)
        suu = (Pv[col] ** 2).groupby(Pv.ucode).sum().reindex(np.arange(nU)).fillna(0)
        mine = pd.Series(Pv[col].to_numpy(), index=pd.MultiIndex.from_arrays([Pv.ucode, Pv.person]))
        f_own = mine.reindex(pd.MultiIndex.from_arrays([uc, R.individual.to_numpy()])).to_numpy()
        has = np.isfinite(f_own)
        sf = su["sum"].to_numpy()[uc] - np.where(has, f_own, 0)
        sff = suu.to_numpy()[uc] - np.where(has, f_own ** 2, 0)
        mo = su["count"].to_numpy()[uc] - has
        e = np.where(ok, owner_vs_others(H[:, 0], H[:, 1], sf, sff, mo.astype(float)), np.nan)
        okk = np.isfinite(e)
        own.append(np.bincount(uc[okk], e[okk], nU) / np.where(np.bincount(uc[okk], minlength=nU) > 0, np.bincount(uc[okk], minlength=nU), np.nan))
    between_own = np.nanmean(np.stack(own), 0)
    boot = I.Boot(U.family.to_numpy(), seed=I.seed_of("var", assay))

    def mean(x, m, wname, also=None):
        """Weighted mean of x over the units of m that have x (and `also`): every family equally (its units equally), or every unit."""
        mm = m & np.isfinite(x) if also is None else m & np.isfinite(x) & np.isfinite(also)
        return boot.mean(x, boot.fw(mm) if wname == "family" else mm.astype(float)), int(mm.sum()), mm
    for wname, group, m in [(wn_, g_, m_) for wn_ in ("family", "unit") for g_, m_ in U.attrs["groups"].items()]:
        WEIGHTING[0] = wname
        if m.sum() < 30:
            continue
        nf = boot.n_fam(within, np.where(m, 1.0, 0.0))
        W_, nu, _ = mean(within, m, wname)
        O_, _, _ = mean(observed, m, wname)
        S_, ns, _ = mean(shared, m, wname)
        add(assay, group, "observed", O_, nu, nf, scale)
        add(assay, group, "within", W_, nu, nf, scale)
        add(assay, group, "shared", S_, ns, nf, scale)
        # differences and ratios: both terms on the SAME units, with the weights of that common set
        Wb, nb_, _ = mean(within, m, wname, also=shared)
        Sb, _, _ = mean(shared, m, wname, also=within)
        add(assay, group, "individual", Wb - Sb, nb_, nf, scale)
        with np.errstate(invalid="ignore", divide="ignore"):
            add(assay, group, "share_shared", Sb / Wb, nb_, nf)
            add(assay, group, "share_signal_single_person", W_ / O_, nu, nf)
        for q, x in (("between_people", between), ("between_people_phase_matched", between_pm), ("between_people_owner", between_own)):
            B_, nbt, _ = mean(x, m, wname)
            add(assay, group, q, B_, nbt, nf, scale)
            Bc, nc, _ = mean(x, m, wname, also=within)
            Wc, _, _ = mean(within, m, wname, also=x)
            with np.errstate(invalid="ignore", divide="ignore"):
                add(assay, group, q.replace("between_people", "ratio_people_to_copies"), Bc / Wc, nc, nf)
        add(assay, group, "observed_person", mean(obs_person, m, wname)[0], nu, nf, scale)
    WEIGHTING[0] = "family"
    return dict(within=within, shared=shared, between=between, observed=observed, between_own=between_own)


def main():
    C.RES.mkdir(parents=True, exist_ok=True)
    U = I.units()
    P = I.people()
    rows = pd.read_parquet(C.DATA / "unit_rows.parquet")
    b = pd.read_parquet(C.SUB6 / "bins.parquet", columns=["kind", "allelic_tier", "confident", "family_a", "bin_weight_ind", "A_ind",
                                                         "B_ind", "depthA_ind", "depthB_ind", "A", "B", "tier", "unit"])
    md = pd.read_parquet(C.SUB6 / "modalities.parquet", columns=["A_rna_ind", "B_rna_ind", "confident_rna_ind"])
    lp_ig = pd.read_parquet(C.LOCUS_PAIRS, columns=["ig"]).ig.to_numpy() != ""
    ucode = pd.Series(np.arange(len(U)), index=U.unit.to_numpy())
    rows["ucode"] = ucode.reindex(rows.unit).to_numpy()
    P["ucode"] = ucode.reindex(P.unit).to_numpy()
    ir = rows.irow.to_numpy()
    for s_ in "AB":
        med = rows.groupby("ucode")[f"rep{s_}"].transform("median")
        rows[f"pm{s_}"] = ((rows[f"rep{s_}"] - med).abs() <= PHASE_TOL).to_numpy()
    par = U.kind.isin(C.PARALOG).to_numpy()
    phr = U.kind.isin(["PHR", "PHR_SD"]).to_numpy()
    groups = {"paralogs": par, "SD": (U.kind == "SD").to_numpy(), "PHR": phr, "PHR only": (U.kind == "PHR").to_numpy(),
              "PHR_SD": (U.kind == "PHR_SD").to_numpy(), "paralogs, active": par & U.active.to_numpy(),
              "SD, active": (U.kind == "SD").to_numpy() & U.active.to_numpy(), "PHR, active": phr & U.active.to_numpy()}
    for nm in C.ID_NAMES:
        groups[f"identity {nm}"] = (U.id_class == nm).to_numpy()
    for nm in C.ID_NAMES:
        groups[f"active, identity {nm}"] = (U.id_class == nm).to_numpy() & U.active.to_numpy()
    # how alike are the instances of one copy on different haplotypes (lowest local identity to the locus representative)
    am = U.allele_id_min.to_numpy(float)
    groups.update({"alleles >= 99.5% alike": am >= 0.995, "alleles 98 - 99.5% alike": (am >= 0.98) & (am < 0.995), "alleles < 98% alike": am < 0.98})
    # local sequence difference between the two copies
    groups.update({"copies identical within +-512 bp": U.ident_w4.to_numpy(float) >= 0.5, "copies differ within +-512 bp": U.ident_w4.to_numpy(float) < 0.5,
                   "copies identical within +-2 kb": U.ident_w16.to_numpy(float) >= 0.5, "copies identical in the bin": U.ident_w0.to_numpy(float) >= 0.5,
                   "copies differ in the bin": U.ident_w0.to_numpy(float) < 0.5,
                   "reads well placed (>= 99% MAPQ >= 20)": U.q20.to_numpy(float) >= 0.99})

    # =============================================================================================== FIRE
    I.log("FIRE: fibre halves")
    z = np.load(C.SUB4 / "halves.npz")
    HA, HB = I.frac(z["pair_fire_A"][:, :, ir]), I.frac(z["pair_fire_B"][:, :, ir])
    fA, fB = I.frac(b.A_ind.to_numpy()[ir]), I.frac(b.B_ind.to_numpy()[ir])
    Pf = P[(P.nA > 0) & (P.nB > 0)].copy()
    Pf["d"] = Pf.kA / Pf.nA - Pf.kB / Pf.nB
    Pf["la"] = np.where(Pf.fA >= MIN_FIB_OTHER, Pf.kA / Pf.nA, np.nan)      # levels of the other people (>= 5 fibres)
    Pf["lb"] = np.where(Pf.fB >= MIN_FIB_OTHER, Pf.kB / Pf.nB, np.nan)
    U.attrs["groups"] = groups
    pct2 = 1e4                                   # fraction^2 -> percentage points^2
    est = paralog("fire", U, rows, Pf, HA, HB, fA - fB, pct2)
    pd.DataFrame(dict(unit=U.unit, **{f"fire_{k}": v for k, v in est.items()})).to_parquet(C.DATA / "unit_variance_fire.parquet", index=False)

    del HA, HB

    # ---- allelic rows (a person's two haplotypes)
    al = np.flatnonzero((b.kind.isin(C.ALLELIC) & (b.allelic_tier == "allele") & b.confident).to_numpy())
    HA, HB = I.frac(z["pair_fire_A"][:, :, al]), I.frac(z["pair_fire_B"][:, :, al])
    ok = np.isfinite(HA).all((0, 1)) & np.isfinite(HB).all((0, 1))
    t = np.where(ok, halves_prod(HA, HB), np.nan)
    dA = I.frac(b.A_ind.to_numpy()[al]) - I.frac(b.B_ind.to_numpy()[al])
    wal = b.bin_weight_ind.to_numpy(float)[al]
    act = np.maximum(I.frac(b.A_ind.to_numpy()[al]), I.frac(b.B_ind.to_numpy()[al])) >= C.TAU_FIRE
    boot = I.Boot(b.family_a.to_numpy()[al], seed=I.seed_of("var", "allelic"))
    for group, m in (("allelic", np.ones(len(al), bool)), ("allelic, duplicated DNA", (b.kind.to_numpy()[al] == "AL_dup")),
                     ("allelic, unique DNA", (b.kind.to_numpy()[al] == "AL_unique"))):
        wm = np.where(m & ok, wal, 0.0)
        add("fire", group, "within", boot.mean(t, wm), (wm > 0).sum(), boot.n_fam(t, wm), pct2)
        add("fire", group, "observed", boot.mean(np.where(ok, dA ** 2, np.nan), wm), (wm > 0).sum(), boot.n_fam(t, wm), pct2)
        with np.errstate(invalid="ignore", divide="ignore"):
            add("fire", group, "share_signal_single_person", boot.mean(t, wm) / boot.mean(np.where(ok, dA ** 2, np.nan), wm),
                (wm > 0).sum(), boot.n_fam(t, wm))
    del HA, HB

    # ---- matched normal pairs (two unrelated single-copy bins of one haplotype) and normal bins between people
    NP = pd.read_parquet(C.SUB6 / "normal_pairs.parquet")
    nrm = pd.read_parquet(C.SUB6 / "normal.parquet", columns=["A_ind", "A", "tier", "n_ind", "confident", "individual"])
    hn = I.frac(z["normal_fire"])
    i1, i2 = NP.i1.to_numpy(), NP.i2.to_numpy()
    okn = np.isfinite(hn[:, :, i1]).all((0, 1)) & np.isfinite(hn[:, :, i2]).all((0, 1))
    t = np.where(okn, np.nanmean((hn[:, 0, i1] - hn[:, 0, i2]) * (hn[:, 1, i1] - hn[:, 1, i2]), axis=0), np.nan)
    fn = I.frac(nrm.A_ind.to_numpy())
    dn = fn[i1] - fn[i2]
    wn = 1.0 / NP.groupby("pair").pair.transform("size").to_numpy()
    bootn = I.Boot(NP.pair.to_numpy(), seed=I.seed_of("var", "normal"))
    actn = np.maximum(fn[i1], fn[i2]) >= C.TAU_FIRE
    pz = np.load(C.POOL / "normal" / "people.npz")
    kk, nn = pz["k"].astype(float), pz["n"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        fp = np.where(nn >= 5 * C.BIN, kk / nn, np.nan)                       # (25 people, normal bins); >= 5 fibres
    pooled_pair = (NP.tier == "pooled").to_numpy()
    d_p = fp[:, i1] - fp[:, i2]                                               # (25, pair rows)
    npp = np.isfinite(d_p).sum(0).astype(float)
    s, ss = np.nansum(d_p, 0), np.nansum(d_p ** 2, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shared_n = np.where(npp >= 2, (s * s - ss) / (npp * (npp - 1)), np.nan)
    # between people at one normal bin, without a noise model: the bin's own haplotype in two fibre halves against
    # the other people's levels (owner_vs_others)
    people_n = [str(x) for x in pz["people"]]
    own_i = pd.Series(np.arange(len(people_n)), index=people_n).reindex(nrm.individual).to_numpy()
    fo = fp.copy()
    fo[own_i, np.arange(fo.shape[1])] = np.nan                              # the owner is not one of the "other people"
    mo = np.isfinite(fo).sum(0).astype(float)
    btw_bin = owner_vs_others(hn[:, 0], hn[:, 1], np.nansum(fo, 0), np.nansum(fo ** 2, 0), mo)
    btw_bin = np.where(np.isfinite(hn).all((0, 1)), btw_bin, np.nan)
    btw = np.nanmean(np.stack([btw_bin[i1], btw_bin[i2]]), 0)
    del fo
    for group, m in (("normal pairs", np.ones(len(NP), bool)), ("normal pairs, pooled tier", pooled_pair),
                     ("normal pairs, pooled tier, active", pooled_pair & NP.active.to_numpy())):
        wm = np.where(m & okn, wn, 0.0)
        nf = bootn.n_fam(t, wm)
        add("fire", group, "within", bootn.mean(t, wm), (wm > 0).sum(), nf, pct2)
        add("fire", group, "observed", bootn.mean(np.where(okn, dn ** 2, np.nan), wm), (wm > 0).sum(), nf, pct2)
        add("fire", group, "shared", bootn.mean(shared_n, wm), (np.isfinite(shared_n) & (wm > 0)).sum(), nf, pct2)
        add("fire", group, "between_people", bootn.mean(btw, wm), (np.isfinite(btw) & (wm > 0)).sum(), nf, pct2)
        add("fire", group, "between_people_owner", bootn.mean(btw, wm), (np.isfinite(btw) & (wm > 0)).sum(), nf, pct2)
        both = np.isfinite(t) & np.isfinite(shared_n)
        with np.errstate(invalid="ignore", divide="ignore"):
            add("fire", group, "share_shared", bootn.mean(np.where(both, shared_n, np.nan), wm) / bootn.mean(np.where(both, t, np.nan), wm),
                (both & (wm > 0)).sum(), nf)
            add("fire", group, "share_signal_single_person", bootn.mean(t, wm) / bootn.mean(np.where(okn, dn ** 2, np.nan), wm),
                (wm > 0).sum(), nf)
            bt = np.isfinite(t) & np.isfinite(btw)
            for q in ("ratio_people_to_copies", "ratio_people_to_copies_owner"):
                add("fire", group, q, bootn.mean(np.where(bt, btw, np.nan), wm) / bootn.mean(np.where(bt, t, np.nan), wm), (bt & (wm > 0)).sum(), nf)
    del z, hn

    # =============================================================================================== RNA
    I.log("RNA: read halves")
    zr = np.load(C.SUB4 / "modality_halves.npz")
    RA, RB = zr["pair_rna_A"][:, :, ir].astype(float), zr["pair_rna_B"][:, :, ir].astype(float)
    cr = md.confident_rna_ind.fillna(False).to_numpy(bool)[ir]
    RA[:, :, ~cr], RB[:, :, ~cr] = np.nan, np.nan
    rA, rB = md.A_rna_ind.to_numpy(float)[ir], md.B_rna_ind.to_numpy(float)[ir]
    Pr = P[(P.n_rna > 0) & np.isfinite(P.rA) & np.isfinite(P.rB)].copy()
    Pr["d"] = np.log1p(Pr.rA) - np.log1p(Pr.rB)
    Pr["la"], Pr["lb"] = np.log1p(Pr.rA), np.log1p(Pr.rB)
    rna_u = (U.tier_rna == "pooled").to_numpy()
    ig = (U.ig != "").to_numpy()
    U.attrs["groups"] = {"paralogs": par & rna_u & ~ig, "SD": (U.kind == "SD").to_numpy() & rna_u & ~ig, "PHR": phr & rna_u & ~ig,
                         "paralogs, expressed": par & rna_u & ~ig & U.active_rna.to_numpy(),
                         "SD, expressed": (U.kind == "SD").to_numpy() & rna_u & ~ig & U.active_rna.to_numpy(),
                         "PHR, expressed": phr & rna_u & ~ig & U.active_rna.to_numpy(),
                         "immunoglobulin loci": par & rna_u & ig,
                         **{f"identity {nm}": (U.id_class == nm).to_numpy() & rna_u & ~ig for nm in C.ID_NAMES},
                         **{f"expressed, identity {nm}": (U.id_class == nm).to_numpy() & rna_u & ~ig & U.active_rna.to_numpy() for nm in C.ID_NAMES}}
    est = paralog("rna", U, rows, Pr, RA, RB, rA - rB, 1.0)
    pd.DataFrame(dict(unit=U.unit, **{f"rna_{k}": v for k, v in est.items()})).to_parquet(C.DATA / "unit_variance_rna.parquet", index=False)
    del RA, RB
    # allelic
    crA = md.confident_rna_ind.fillna(False).to_numpy(bool)[al] & ~lp_ig[al]
    RA, RB = zr["pair_rna_A"][:, :, al].astype(float), zr["pair_rna_B"][:, :, al].astype(float)
    ok = np.isfinite(RA).all((0, 1)) & np.isfinite(RB).all((0, 1)) & crA
    t = np.where(ok, halves_prod(RA, RB), np.nan)
    dA = md.A_rna_ind.to_numpy(float)[al] - md.B_rna_ind.to_numpy(float)[al]
    expr = np.maximum(md.A_rna_ind.to_numpy(float)[al], md.B_rna_ind.to_numpy(float)[al]) >= np.log1p(0.1)
    for group, m in (("allelic", np.ones(len(al), bool)),):
        wm = np.where(m & ok, wal, 0.0)
        add("rna", group, "within", boot.mean(t, wm), (wm > 0).sum(), boot.n_fam(t, wm))
        add("rna", group, "observed", boot.mean(np.where(ok, dA ** 2, np.nan), wm), (wm > 0).sum(), boot.n_fam(t, wm))
    # normal pairs (single person; no pooled RNA for normal bins)
    nm_ = pd.read_parquet(C.SUB6 / "normal_modalities.parquet", columns=["A_rna", "confident_rna"])
    hr = zr["normal_rna"].astype(float)
    okr = (nm_.confident_rna.to_numpy(bool)[i1] & nm_.confident_rna.to_numpy(bool)[i2]
           & np.isfinite(hr[:, :, i1]).all((0, 1)) & np.isfinite(hr[:, :, i2]).all((0, 1)))
    t = np.where(okr, np.nanmean((hr[:, 0, i1] - hr[:, 0, i2]) * (hr[:, 1, i1] - hr[:, 1, i2]), axis=0), np.nan)
    an = nm_.A_rna.to_numpy(float)
    dn = an[i1] - an[i2]
    exprn = np.maximum(an[i1], an[i2]) >= np.log1p(0.1)
    for group, m in (("normal pairs", np.ones(len(NP), bool)),):
        wm = np.where(m & okr, wn, 0.0)
        add("rna", group, "within", bootn.mean(t, wm), (wm > 0).sum(), bootn.n_fam(t, wm))
        add("rna", group, "observed", bootn.mean(np.where(okr, dn ** 2, np.nan), wm), (wm > 0).sum(), bootn.n_fam(t, wm))

    T = pd.DataFrame(OUT)
    for a_ in ("fire", "rna"):
        q_ = T[(T.assay == a_) & (T.weighting == "unit") & (T.group == "paralogs")].set_index("quantity")
        CHK.append(f"{a_}, paralog copies, between two people (unit weights): fibre halves of both people {q_.ms['between_people']:.3g} "
                   f"[{q_.ms_lo['between_people']:.3g}, {q_.ms_hi['between_people']:.3g}]; phase-matched {q_.ms['between_people_phase_matched']:.3g}; "
                   f"owner halves against the other people's levels (the estimator of the unique regions) {q_.ms['between_people_owner']:.3g} "
                   f"[{q_.ms_lo['between_people_owner']:.3g}, {q_.ms_hi['between_people_owner']:.3g}]")
    T["rms"] = np.sqrt(T.ms.clip(lower=0))
    T.to_csv(C.RES / "variance_budget.tsv", sep="\t", index=False, float_format="%.5g")
    (C.RES / "variance_checks.txt").write_text("\n".join(CHK) + "\n")
    print("\n".join(CHK))
    pd.set_option("display.width", 220, "display.max_rows", 500)
    for a in ("fire", "rna"):
        q = T[(T.assay == a) & (T.weighting == "family")].pivot_table(index="group", columns="quantity", values="ms", sort=False)
        print(f"\n{a} (mean squares; FIRE in percentage points^2, RNA in log units^2):\n", q.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
