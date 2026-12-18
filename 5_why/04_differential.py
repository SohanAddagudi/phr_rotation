"""Step 4 (env mp_torch, CPU, ~5 min): differential accessibility and differential expression between the two
copies of a pair, with the people as replicates.

Per pooled unit (one 128 bp bin of copy A and its aligned bin of copy B, found in >= 5 people):
  FIRE   d_p = fraction of FIRE fibres of copy A - copy B in person p (people with >= 3 fibres on both copies).
         Paired t-test of mean(d_p) = 0 over the people -> p, Benjamini-Hochberg q over the tested units.
         Differentially accessible (DA): q < 0.05 and |pooled difference| >= 5 percentage points.
         Tested: the active units (either copy open in >= 3% of the pooled fibres; the rule is symmetric in the two
         copies, so it does not favour a direction).
  RNA    d_p = log2((reads per million of A + 0.1) / (B + 0.1)); the same test.
         Differentially expressed (DE): q < 0.05 and |pooled log2 fold change| >= 1.
         Tested: either copy >= 0.1 reads per million.
FIRE peaks: a bin holds ~25 fibres per person, so the bin-level test has little power. Neighbouring active units of
one copy pair are merged into a peak (the usual unit of differential accessibility); per person the counts are summed
over the peak's bins and tested the same way. Neighbours = adjacent on copy A and on copy B (see runs()).
Neighbouring DE units of one copy pair (<= 2 bins apart on both copies, same direction) are merged into DE regions.
Genes: units are grouped by the RefSeq genes of the two copies (03_annotate.py); per gene pair the reads of every
person are summed over the pair's bins and tested the same way (paralogous genes differentially expressed). The
pooled FIRE counts of the pair's promoter bins give the promoter accessibility of each copy.
Check: the t-tests under random sign flips of d_p (the null of no copy difference).
A per-unit test of "the copy difference differs between people" was tried and dropped: on technical replicates
(two fibre halves of one person) its chi-square had the right mean (1.02) but 6 times too many p < 0.001, so its
calls could not be told from the tail of fibre sampling. The between-people share is in 02_variance.py instead.
Outputs: $DATA/diff_units.parquet, $DATA/diff_peaks.parquet, $DATA/unit_gene_pairs.parquet; results/differential_summary.tsv,
differential_regions.tsv (RNA), differential_peaks.tsv (FIRE), differential_genes.tsv, differential_checks.txt
Usage: python 04_differential.py
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import why_config as C
import ilib as I

MIN_FIB = 3
PSEUDO = 0.1


def paired_t(d, uc, nU, min_n=C.MIN_PEOPLE):
    """Paired t-test per unit of d (one value per person): n, mean, sd, t, two-sided p (NaN if n < min_n)."""
    n = np.bincount(uc, minlength=nU).astype(float)
    s, ss = np.bincount(uc, d, nU), np.bincount(uc, d * d, nU)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var = np.clip((ss - s * s / n) / (n - 1), 0, None)
        t = mean / np.sqrt(var / n)
    t = np.where((var == 0) & (mean == 0), 0.0, t)
    p = 2 * stats.t.sf(np.abs(t), np.maximum(n - 1, 1))
    bad = n < min_n
    p[bad], t[bad] = np.nan, np.nan
    return n, mean, np.sqrt(var), t, p


def runs(T, mask, max_step, sign=None):
    """Runs of neighbouring units of one copy pair: run id per unit (-1 outside mask). Two units are neighbours if they
    are 1 .. max_step cells apart on copy A AND their copy-B places moved by the same distance (within one bin): a
    (locus A, cell A, locus B) can hold several units whose copy B lies elsewhere, and those belong to other runs.
    With sign: only units of the same direction are joined."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    x = T.loc[mask, ["locA", "locB", "cellA", "repB"]].copy()
    x["node"] = np.arange(len(x))
    if sign is not None:
        x["sg"] = sign[mask]
    src, dst = [], []
    for d in range(1, max_step + 1):
        y = x.assign(cellA=x.cellA - d)                                       # y is d cells further along copy A
        e = x.merge(y, on=["locA", "locB", "cellA"] + (["sg"] if sign is not None else []), suffixes=("", "_r"))
        e = e[(np.abs(np.abs(e.repB_r - e.repB) - C.BIN * d) <= C.BIN)]
        src.append(e.node.to_numpy())
        dst.append(e.node_r.to_numpy())
    src, dst = np.concatenate(src), np.concatenate(dst)
    _, lab_ = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(x), len(x))), directed=False)
    out = np.full(len(T), -1, np.int64)
    out[np.flatnonzero(mask)] = lab_
    return out


def main():
    U = I.units()
    P = I.people()
    A = pd.read_parquet(C.DATA / "annot_units.parquet")
    assert (A.unit.to_numpy() == U.unit.to_numpy()).all()
    un = pd.read_parquet(C.POOL / "units" / "units.parquet", columns=["unit", "locA", "cellA", "locB", "repB"]).set_index("unit").loc[U.unit]
    nU = len(U)
    ucode = pd.Series(np.arange(nU), index=U.unit.to_numpy())
    P["uc"] = ucode.reindex(P.unit).to_numpy()
    T = pd.DataFrame(dict(unit=U.unit, kind=U.kind, family=U.family, identity=U.identity, id_class=U.id_class, weight=U.weight,
                          locA=un.locA.to_numpy(), cellA=un.cellA.to_numpy(), locB=un.locB.to_numpy(), repB=un.repB.to_numpy(), ig=U.ig))
    chk = []
    rng = np.random.default_rng(C.SEED)

    # ================================================================================== FIRE: copy A against copy B
    Pf = P[(P.fA >= MIN_FIB) & (P.fB >= MIN_FIB)].copy()
    Pf["pa"], Pf["pb"] = Pf.kA / Pf.nA, Pf.kB / Pf.nB
    Pf["d"] = Pf.pa - Pf.pb
    uc = Pf.uc.to_numpy()
    n, mean, sd, t, p = paired_t(Pf.d.to_numpy(), uc, nU)
    fA, fB = I.frac(U.A.to_numpy()), I.frac(U.B.to_numpy())
    tested = np.isfinite(p) & U.active.to_numpy()
    T["fire_n"], T["fire_A"], T["fire_B"], T["fire_diff"] = n, fA, fB, fA - fB
    T["fire_mean_d"], T["fire_sd_d"], T["fire_t"] = mean, sd, t
    T["fire_p"] = np.where(tested, p, np.nan)
    T["fire_q"] = I.bh(T.fire_p.to_numpy())
    T["fire_tested"] = tested
    T["fire_DA"] = tested & (T.fire_q < C.FDR) & (T.fire_diff.abs() >= C.MIN_EFFECT_FIRE)
    T["fire_sig"] = tested & (T.fire_q < C.FDR)
    # null check: random sign flips of d_p
    flip = rng.choice([-1.0, 1.0], len(Pf))
    _, _, _, _, p0 = paired_t(Pf.d.to_numpy() * flip, uc, nU)
    chk.append(f"FIRE paired t-test under random sign flips (null), tested units: share with p < 0.05 = {np.mean(p0[tested] < 0.05):.4f}, "
               f"p < 0.01 = {np.mean(p0[tested] < 0.01):.4f}, p < 0.001 = {np.mean(p0[tested] < 0.001):.5f} "
               f"(real data: {np.mean(p[tested] < 0.05):.4f}, {np.mean(p[tested] < 0.01):.4f}, {np.mean(p[tested] < 0.001):.5f})")
    # ---- FIRE peaks: runs of neighbouring active units of one copy pair
    act = U.active.to_numpy()
    peak = runs(T, act, 1)
    T["fire_peak"] = peak
    nP = int(peak.max()) + 1
    Pk = P[peak[P.uc.to_numpy()] >= 0].copy()
    Pk["pk"] = peak[Pk.uc.to_numpy()]
    g = Pk.groupby(["pk", "person"])[["kA", "nA", "kB", "nB", "fA", "fB"]].sum().reset_index()
    nb_ = np.bincount(peak[peak >= 0], minlength=nP)
    g["fAm"], g["fBm"] = g.fA / nb_[g.pk], g.fB / nb_[g.pk]
    g = g[(g.fAm >= MIN_FIB) & (g.fBm >= MIN_FIB) & (g.nA > 0) & (g.nB > 0)]
    g["d"] = g.kA / g.nA - g.kB / g.nB
    n, mean, sd, t, p = paired_t(g.d.to_numpy(), g.pk.to_numpy(), nP)
    tot = Pk.groupby("pk")[["kA", "nA", "kB", "nB"]].sum().reindex(np.arange(nP))
    xk = T[peak >= 0].assign(pk=peak[peak >= 0])
    gk = xk.groupby("pk")
    rank = {c: i for i, c in enumerate(["promoter", "exon", "intron", "intergenic"])}
    Ak = A[peak >= 0].assign(pk=peak[peak >= 0])
    best = lambda q: min(list(q.catA) + list(q.catB), key=rank.get)  # noqa: E731
    K = pd.DataFrame(dict(peak=np.arange(nP), kind=gk.kind.first(), family=gk.family.first(), identity=gk.identity.mean(),
                          locA=gk.locA.first(), locB=gk.locB.first(), cell0=gk.cellA.min(), cell1=gk.cellA.max(), bins=gk.size(),
                          weight=gk.weight.sum(), people=n, A=(tot.kA / tot.nA).to_numpy(), B=(tot.kB / tot.nB).to_numpy(),
                          mean_d=mean, sd_d=sd, t=t, p=p))
    K["diff"] = K.A - K.B
    K["q"] = I.bh(K.p.to_numpy())
    K["sig"] = K.q < C.FDR
    K["DA"] = K.sig & (K["diff"].abs() >= C.MIN_EFFECT_FIRE)
    Ug = U.assign(pk=peak)[peak >= 0].groupby("pk")
    K["chromA"], K["posA"], K["chromB"], K["posB"] = Ug.chromA.first(), Ug.posA.median().astype(np.int64), Ug.chromB.first(), Ug.posB.median().astype(np.int64)
    Akg = Ak.groupby("pk")
    K["context"] = Akg.apply(best)
    K["genes"] = Akg.apply(lambda q: ",".join(sorted(set(q.geneA[q.geneA != ""]) | set(q.geneB[q.geneB != ""]))[:6]))
    flipk = rng.choice([-1.0, 1.0], len(g))
    _, _, _, _, p0 = paired_t(g.d.to_numpy() * flipk, g.pk.to_numpy(), nP)
    okp = np.isfinite(p)
    chk.append(f"FIRE peak-level t-test under random sign flips (null): share with p < 0.05 = {np.mean(p0[okp] < 0.05):.4f}, "
               f"p < 0.01 = {np.mean(p0[okp] < 0.01):.4f} (real data: {np.mean(p[okp] < 0.05):.4f}, {np.mean(p[okp] < 0.01):.4f}); "
               f"peaks {nP:,}, tested {int(okp.sum()):,}, median bins per peak {np.median(nb_):.0f}")
    K.to_parquet(C.DATA / "diff_peaks.parquet", index=False)
    K.sort_values("p").to_csv(C.RES / "differential_peaks.tsv", sep="\t", index=False, float_format="%.4g")

    # ================================================================================== RNA
    Pr = P[(P.n_rna > 0) & np.isfinite(P.rA) & np.isfinite(P.rB)].copy()
    Pr["d"] = np.log2((Pr.rA + PSEUDO) / (Pr.rB + PSEUDO))
    ucr = Pr.uc.to_numpy()
    n, mean, sd, t, p = paired_t(Pr.d.to_numpy(), ucr, nU)
    S = Pr.groupby("uc")[["cA", "cB", "L"]].sum().reindex(np.arange(nU))
    with np.errstate(invalid="ignore", divide="ignore"):
        RA, RB = (S.cA / S.L).to_numpy(), (S.cB / S.L).to_numpy()
    tested_r = np.isfinite(p) & (np.maximum(RA, RB) >= PSEUDO)
    T["rna_n"], T["rna_A"], T["rna_B"] = n, RA, RB
    T["rna_lfc"] = np.log2((RA + PSEUDO) / (RB + PSEUDO))
    T["rna_mean_d"], T["rna_sd_d"], T["rna_t"] = mean, sd, t
    T["rna_p"] = np.where(tested_r, p, np.nan)
    T["rna_q"] = I.bh(T.rna_p.to_numpy())
    T["rna_tested"] = tested_r
    T["rna_sig"] = tested_r & (T.rna_q < C.FDR)
    T["rna_DE"] = tested_r & (T.rna_q < C.FDR) & (T.rna_lfc.abs() >= C.MIN_EFFECT_RNA)
    flip = rng.choice([-1.0, 1.0], len(Pr))
    _, _, _, _, p0 = paired_t(Pr.d.to_numpy() * flip, ucr, nU)
    chk.append(f"RNA paired t-test under random sign flips (null), tested units: share with p < 0.05 = {np.mean(p0[tested_r] < 0.05):.4f}, "
               f"p < 0.01 = {np.mean(p0[tested_r] < 0.01):.4f} (real data: {np.mean(p[tested_r] < 0.05):.4f}, {np.mean(p[tested_r] < 0.01):.4f})")

    # ================================================================================== regions
    T["rna_region"] = runs(T, T.rna_DE.to_numpy(), 3, np.sign(T.rna_lfc.to_numpy()))
    T = pd.concat([T, A.drop(columns=["unit"])], axis=1)
    T.to_parquet(C.DATA / "diff_units.parquet", index=False)
    R = []
    for assay, call, eff in (("rna", "rna_DE", "rna_lfc"),):
        x = T[T[f"{assay}_region"] >= 0]
        g = x.groupby(f"{assay}_region")
        r = g.agg(kind=("kind", "first"), family=("family", "first"), locA=("locA", "first"), locB=("locB", "first"), cell0=("cellA", "min"),
                  cell1=("cellA", "max"), units=("unit", "size"), effect=(eff, "mean"), identity=("identity", "mean"),
                  chromA=("unit", "first")).reset_index(drop=True)
        first = U.set_index("unit").loc[r.chromA.to_numpy()]
        r["chromA"], r["posA"], r["chromB"], r["posB"] = first.chromA.to_numpy(), first.posA.to_numpy(), first.chromB.to_numpy(), first.posB.to_numpy()
        r["genes"] = g.apply(lambda q: ",".join(sorted(set(q.geneA[q.geneA != ""]) | set(q.geneB[q.geneB != ""]))[:6])).to_numpy()
        r["contexts"] = g.apply(lambda q: ",".join(sorted(set(q.catA) | set(q.catB)))).to_numpy()
        r.insert(0, "assay", assay)
        R.append(r)
    R = pd.concat(R, ignore_index=True)
    R["length_bp"] = (R.cell1 - R.cell0 + 1) * C.BIN
    R.to_csv(C.RES / "differential_regions.tsv", sep="\t", index=False, float_format="%.4g")

    # ================================================================================== summary by class
    rowsS = []
    groups = {"paralogs": np.ones(nU, bool), "SD": (U.kind == "SD").to_numpy(), "PHR": U.kind.isin(["PHR", "PHR_SD"]).to_numpy(),
              **{f"identity {nm}": (U.id_class == nm).to_numpy() for nm in C.ID_NAMES}}
    noig = (U.ig == "").to_numpy()
    kgroups = {"paralogs": np.ones(nP, bool), "SD": (K.kind == "SD").to_numpy(), "PHR": K.kind.isin(["PHR", "PHR_SD"]).to_numpy(),
               **{f"identity {nm}": (pd.cut(K.identity, C.ID_EDGES, labels=C.ID_NAMES, right=False).astype(str) == nm).to_numpy() for nm in C.ID_NAMES}}
    for grp, m in groups.items():
        for level, tested_, sig, call, extra in (("FIRE, 128 bp units", "fire_tested", "fire_sig", "fire_DA", np.ones(nU, bool)),
                                                 ("RNA, 128 bp units", "rna_tested", "rna_sig", "rna_DE", noig)):
            mm = m & extra
            tt = T[tested_].to_numpy() & mm
            cc = T[call].to_numpy() & mm
            rowsS.append(dict(group=grp, level=level, n=int(mm.sum()), tested=int(tt.sum()), significant=int((T[sig].to_numpy() & mm).sum()),
                              called=int(cc.sum()), share_called_of_tested=float(cc.sum() / max(tt.sum(), 1)),
                              families_with_call=int(T.loc[cc, "family"].nunique()), families_tested=int(T.loc[tt, "family"].nunique())))
        km = kgroups[grp]
        tt, cc = km & np.isfinite(K.p.to_numpy()), km & K.DA.to_numpy()
        rowsS.append(dict(group=grp, level="FIRE, peaks", n=int(km.sum()), tested=int(tt.sum()), significant=int((km & K.sig.to_numpy()).sum()),
                          called=int(cc.sum()), share_called_of_tested=float(cc.sum() / max(tt.sum(), 1)),
                          families_with_call=int(K.family[cc].nunique()), families_tested=int(K.family[tt].nunique())))
        rr = T.loc[m & noig & (T.rna_region >= 0)]
        rowsS.append(dict(group=grp, level="RNA, DE regions", n=int(rr.rna_region.nunique()), tested=-1, significant=-1,
                          called=int(rr.rna_region.nunique()), share_called_of_tested=np.nan, families_with_call=int(rr.family.nunique()),
                          families_tested=-1))
    Ssum = pd.DataFrame(rowsS)
    Ssum.to_csv(C.RES / "differential_summary.tsv", sep="\t", index=False, float_format="%.4f")

    # ================================================================================== genes
    # one orientation per unit (copy with the smaller CHM13 place first), then gene pairs
    sw = ((U.chromA.to_numpy() > U.chromB.to_numpy()) | ((U.chromA.to_numpy() == U.chromB.to_numpy()) & (U.posA.to_numpy() > U.posB.to_numpy())))
    g1, g2 = np.where(sw, A.geneB, A.geneA), np.where(sw, A.geneA, A.geneB)
    c1, c2 = np.where(sw, A.catB, A.catA), np.where(sw, A.catA, A.catB)
    key = pd.Series(g1 + "|" + g2)
    named = lambda g: (g != "") & ~pd.Series(g).str.startswith("LOC").to_numpy()  # noqa: E731
    use = (named(g1) | named(g2)) & (U.tier_rna == "pooled").to_numpy()
    kc, kn = pd.factorize(key.where(use))
    # a (locus A, cell A) can be in several units of one gene pair (copy B at different places): count each bin once,
    # in the unit with RNA from the most people
    od = pd.DataFrame(dict(k=kc, locA=T.locA.to_numpy(), cellA=T.cellA.to_numpy(), n=U.people_rna.to_numpy(), i=np.arange(nU)))
    od = od[od.k >= 0].sort_values("n", ascending=False).drop_duplicates(["k", "locA", "cellA"])
    keepu = np.zeros(nU, bool)
    keepu[od.i.to_numpy()] = True
    kc = np.where(keepu, kc, -1)
    pd.DataFrame(dict(unit=U.unit.to_numpy(), gene_pair=np.where(kc >= 0, key.to_numpy(), ""), swapped=sw)).to_parquet(C.DATA / "unit_gene_pairs.parquet", index=False)
    Pr["k"] = kc[ucr]
    Pr["s"] = sw[ucr]
    x = Pr[Pr.k >= 0].copy()
    x["r1"], x["r2"] = np.where(x.s, x.rB, x.rA), np.where(x.s, x.rA, x.rB)
    gp = x.groupby(["k", "person"])[["r1", "r2"]].sum().reset_index()
    gp["d"] = np.log2((gp.r1 + PSEUDO) / (gp.r2 + PSEUDO))
    nK = len(kn)
    n, mean, sd, t, p = paired_t(gp.d.to_numpy(), gp.k.to_numpy(), nK)
    tot = gp.groupby("k")[["r1", "r2"]].mean().reindex(np.arange(nK))
    uk = pd.DataFrame(dict(k=kc, unit=U.unit.to_numpy(), w=1.0))[kc >= 0]
    # promoter accessibility of each copy: pooled FIRE counts summed over the pair's promoter bins (oriented as the genes)
    k1, n1 = np.where(sw, U.kB, U.kA).astype(float), np.where(sw, U.nB, U.nA).astype(float)
    k2, n2 = np.where(sw, U.kA, U.kB).astype(float), np.where(sw, U.nA, U.nB).astype(float)
    prom = pd.DataFrame(dict(k=kc, k1=k1, n1=n1, k2=k2, n2=n2, prom=((c1 == "promoter") | (c2 == "promoter"))))[kc >= 0]
    Gt = pd.DataFrame(dict(family=pd.DataFrame(dict(k=kc, f=U.family.to_numpy()))[kc >= 0].groupby("k").f.first().reindex(np.arange(nK)).to_numpy(),
                           gene1=[s.split("|")[0] for s in kn], gene2=[s.split("|")[1] for s in kn],
                           bins=uk.groupby("k").size().reindex(np.arange(nK)).to_numpy(), people=n,
                           rpm_sum1=tot.r1.to_numpy(), rpm_sum2=tot.r2.to_numpy(), lfc=mean, t=t, p=p))
    Gt["expressed"] = np.maximum(Gt.rpm_sum1, Gt.rpm_sum2) >= 1.0
    Gt["p"] = np.where(Gt.expressed, Gt.p, np.nan)
    Gt["q"] = I.bh(Gt.p.to_numpy())
    Gt["DE"] = Gt.expressed & (Gt.q < C.FDR) & (Gt.lfc.abs() >= C.MIN_EFFECT_RNA)
    pg = prom[prom.prom].groupby("k")[["k1", "n1", "k2", "n2"]].sum().reindex(np.arange(nK))
    Gt["fire_promoter1"], Gt["fire_promoter2"] = (pg.k1 / pg.n1).to_numpy(), (pg.k2 / pg.n2).to_numpy()
    Gt["fire_promoter_diff"] = Gt.fire_promoter1 - Gt.fire_promoter2
    Gt["fire_promoter_bins"] = prom[prom.prom].groupby("k").size().reindex(np.arange(nK)).fillna(0).astype(int).to_numpy()
    first = pd.DataFrame(dict(k=kc, kind=U.kind.to_numpy(), identity=U.identity.to_numpy(), ig=U.ig.to_numpy(),
                              chrom1=np.where(sw, U.chromB, U.chromA), pos1=np.where(sw, U.posB, U.posA),
                              chrom2=np.where(sw, U.chromA, U.chromB), pos2=np.where(sw, U.posA, U.posB)))[kc >= 0].groupby("k").first().reindex(np.arange(nK))
    Gt = pd.concat([Gt, first.reset_index(drop=True)], axis=1)
    Gt = Gt.sort_values("p").reset_index(drop=True)
    Gt.to_csv(C.RES / "differential_genes.tsv", sep="\t", index=False, float_format="%.4g")
    ge = Gt[Gt.expressed & (Gt.ig == "")]
    chk.append(f"gene pairs (named RefSeq gene on at least one copy, RNA pooled): {len(Gt):,}; expressed (>= 1 summed reads per million "
               f"in a copy) outside immunoglobulin loci: {len(ge):,}; differentially expressed: {int(ge.DE.sum()):,} "
               f"({ge.DE.mean():.1%}); in {ge[ge.DE].family.nunique()} families")
    gpz = ge[(ge.fire_promoter_bins > 0) & np.isfinite(ge.fire_promoter_diff) & (np.maximum(ge.fire_promoter1, ge.fire_promoter2) >= C.TAU_FIRE)]
    if len(gpz) > 10:
        r_, p_ = stats.spearmanr(gpz.lfc, gpz.fire_promoter_diff)
        same = np.sign(gpz.lfc) == np.sign(gpz.fire_promoter_diff)
        de = gpz.DE.to_numpy()
        chk.append(f"expressed gene pairs with an open promoter (>= 3% of fibres in a copy) in the pooled tier: {len(gpz):,}; Spearman r of "
                   f"the RNA log2 fold change with the promoter FIRE difference {r_:.3f} (p = {p_:.2g}); the more expressed copy has the "
                   f"more open promoter in {same.mean():.1%} of them ({same[de].mean():.1%} of the {int(de.sum())} DE pairs)")
    (C.RES / "differential_checks.txt").write_text("\n".join(chk) + "\n")
    print("\n".join(chk))
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 50)
    print(Ssum.to_string())
    print("\nDE regions: length (bp)\n", R.groupby("assay").length_bp.describe().round(0).to_string())
    print("\nDA peaks by gene context (share DA of tested):\n", K[np.isfinite(K.p)].groupby("context").DA.agg(["size", "sum", "mean"]).round(3).to_string())
    print("\ntop DA peaks:\n", K[K.DA].sort_values("p").head(20)[["kind", "identity", "bins", "people", "A", "B", "q", "chromA", "posA", "chromB", "posB", "context", "genes"]].to_string())
    print("\ntop differentially expressed gene pairs:\n", ge[ge.DE].head(15)[["gene1", "gene2", "kind", "identity", "bins", "people", "rpm_sum1", "rpm_sum2", "lfc", "q", "chrom1", "pos1", "chrom2", "pos2"]].to_string())


if __name__ == "__main__":
    sys.exit(main())
