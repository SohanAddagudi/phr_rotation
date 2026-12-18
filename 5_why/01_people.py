"""Step 1 (env mp_torch, CPU, ~10 min): the per-person table behind every pooled label.

iter6 pools a copy pair's FIRE and RNA over the people that carry it; the per-person numbers are not in the subset.
Here they are rebuilt from dataset 6.0.0 for every unit of the pooled tier, exactly as 3_benchmark/c_pooled/02_units.py
pooled them (the registered, confident, unmasked paralog bins of all 25 LCLs):

  $DATA/people.parquet   one row per (unit, person): FIRE k, n (fibre x bp inside FIRE elements / covering) and
                         fibres (n / bin length) of copy A and copy B; Kinnex reads per million of both copies (mean
                         of the person's RNA-confident rows) and their number of rows and haplotypes
  $DATA/units.parquet    one row per pooled unit: kind, family, fold, identity, local divergence, pooled labels,
                         CHM13 place of both copies, immunoglobulin flag, scope (same / different chromosome), the
                         iter6 rows that carry it, and how alike the instances of each copy are between haplotypes
                         (allele_id_min: lowest local identity of any instance to the locus representative)

Checks (asserted): the per-person counts of every unit sum to the subset's pooled counts; the per-person RNA
reproduces the subset's pooled RNA label.
Usage: python 01_people.py
"""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import why_config as C

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def take(path, cols, idx):
    """Columns of a dataset parquet at the (sorted) rows idx."""
    t = pq.read_table(path, columns=cols)
    return t.take(idx).to_pandas()


def main():
    C.DATA.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(C.SUB6 / "bins.parquet")
    m = pd.read_parquet(C.SUB6 / "modalities.parquet", columns=["A_rna", "B_rna", "dT_rna", "tier_rna", "people_rna",
                                                                "active_rna", "confident_rna"])
    b = pd.concat([b, m], axis=1)
    b["irow"] = np.arange(len(b))
    lp = pd.read_parquet(C.LOCUS_PAIRS)
    assert (lp.row.to_numpy() == b.irow.to_numpy()).all()
    for c in ("chromA", "posA", "chromB", "posB", "ig"):
        b[c] = lp[c].to_numpy()
    p = b[(b.tier == "pooled") & b.kind.isin(C.PARALOG)]
    units = np.sort(p.unit.unique())
    log(f"pooled rows {len(p):,}, units {len(units):,}")

    # ---- per-person counts of every pooled unit, from every registered row of the 25 LCLs
    r = pd.read_parquet(C.POOL / "units" / "rows.parquet")
    r = r[r.unit.isin(units)].sort_values("i").reset_index(drop=True)
    idx = r.i.to_numpy()
    log(f"registered rows of the pooled units: {len(r):,}")
    c = take(C.COUNTS, ["kA", "nA", "kB", "nB", "lenA", "lenB"], idx)
    h = take(C.BINS, ["hap_a", "individual"], idx)
    assert (h.individual.to_numpy() == r.individual.to_numpy()).all()
    md = take(C.MODS, ["A_rna", "B_rna", "confident_rna"], idx)
    lib = {}
    for f in (C.DX / "modalities" / "rna").glob("*.info.tsv"):
        x = pd.read_csv(f, sep="\t").iloc[0]
        lib[x.individual] = x.reads / 1e6
    L6 = r.individual.map(lib).to_numpy(float)
    ok = (md.confident_rna.fillna(False).to_numpy(bool) & np.isfinite(md.A_rna.to_numpy(float))
          & np.isfinite(md.B_rna.to_numpy(float)) & np.isfinite(L6))
    d = pd.DataFrame(dict(unit=r.unit.to_numpy(), person=r.individual.to_numpy(), hap=h.hap_a.to_numpy(),
                          kA=c.kA.to_numpy(float), nA=c.nA.to_numpy(float), kB=c.kB.to_numpy(float), nB=c.nB.to_numpy(float),
                          fA=(c.nA / c.lenA.clip(lower=1)).to_numpy(float), fB=(c.nB / c.lenB.clip(lower=1)).to_numpy(float),
                          rA=np.where(ok, np.expm1(md.A_rna.to_numpy(float)), 0.0),
                          rB=np.where(ok, np.expm1(md.B_rna.to_numpy(float)), 0.0), n_rna=ok.astype(float),
                          cA=np.where(ok, np.expm1(md.A_rna.to_numpy(float)) * L6, 0.0),
                          cB=np.where(ok, np.expm1(md.B_rna.to_numpy(float)) * L6, 0.0), L=np.where(ok, L6, 0.0)))
    g = d.groupby(["unit", "person"], sort=True)
    P = g[["kA", "nA", "kB", "nB", "fA", "fB", "rA", "rB", "n_rna", "cA", "cB", "L"]].sum()
    P["haps"] = g.hap.nunique()
    P["rows"] = g.size()
    P = P.reset_index()
    with np.errstate(invalid="ignore", divide="ignore"):
        P["rA"], P["rB"] = P.rA / P.n_rna, P.rB / P.n_rna              # mean reads per million of the person's rows
    P.loc[P.n_rna == 0, ["rA", "rB"]] = np.nan
    P.to_parquet(C.DATA / "people.parquet", index=False)
    # local identity (+- 1 kb) of every registered instance to its locus representative (3_benchmark/c_pooled/01_register.py):
    # how alike are the instances of "the same copy" on different haplotypes?
    rg = pd.concat([pd.read_parquet(f, columns=["i", "idA", "idB", "repA", "repB"]) for f in sorted((C.POOL / "register").glob("*.parquet"))], ignore_index=True)
    rg = rg.set_index("i").reindex(idx)
    ident = pd.DataFrame(dict(unit=r.unit.to_numpy(), idA=rg.idA.to_numpy(), idB=rg.idB.to_numpy())).groupby("unit").agg(
        allele_idA_min=("idA", "min"), allele_idB_min=("idB", "min"), allele_idA_mean=("idA", "mean"), allele_idB_mean=("idB", "mean"))
    log(f"people table: {len(P):,} (unit, person) rows; people per unit median {P.groupby('unit').size().median():.0f}")

    # ---- unit table
    gp = p.groupby("unit", sort=True)
    first = gp.first()
    U = pd.DataFrame(dict(
        unit=first.index.to_numpy(), kind=first.kind, family=first.family_a, fold=first.fold_a,
        pair_uid=first.pair_uid, a=first.a, b=first.b, people=first.people, haps=first.haps,
        A=first.A, B=first.B, dT=first.dT, kA=first.kA, nA=first.nA, kB=first.kB, nB=first.nB,
        depthA=first.depthA, depthB=first.depthB, active=first.active,
        A_rna=first.A_rna, B_rna=first.B_rna, dT_rna=first.dT_rna, tier_rna=first.tier_rna, people_rna=first.people_rna,
        active_rna=first.active_rna, rna_ok=gp.confident_rna.max(),
        identity=gp.pair_identity.mean(), rows6=gp.size(), people6=gp.individual.nunique(),
        weight=gp.bin_weight.sum(), q20=gp[["q20A", "q20B"]].min().min(axis=1),
        mism=gp.mism.mean(), div=gp["div"].mean(), div_w1=gp.div_w1.mean(), div_w4=gp.div_w4.mean(),
        div_w16=gp.div_w16.mean(), div_w80=gp.div_w80.mean(),
        nonhom_w4=gp.nonhom_w4.mean(), nonhom_w16=gp.nonhom_w16.mean(), nonhom_w80=gp.nonhom_w80.mean(),
        ident_w0=gp.ident_w0.mean(), ident_w1=gp.ident_w1.mean(), ident_w4=gp.ident_w4.mean(),
        ident_w16=gp.ident_w16.mean(), ident_w80=gp.ident_w80.mean(),
        chromA=first.chromA, posA=gp.posA.median().astype(np.int64), chromB=first.chromB,
        posB=gp.posB.median().astype(np.int64), ig=first.ig, row_first=gp.irow.min())).reset_index(drop=True)
    pairs = pd.read_csv(C.SUB6 / "pairs.tsv", sep="\t", usecols=["pair_uid", "sd_scope", "aligned_len", "strand"]).drop_duplicates("pair_uid")
    U = U.merge(pairs, on="pair_uid", how="left")
    U = U.merge(ident.reset_index(), on="unit", how="left")
    U["allele_id_min"] = U[["allele_idA_min", "allele_idB_min"]].min(axis=1)
    U["id_class"] = pd.cut(U.identity, C.ID_EDGES, labels=C.ID_NAMES, right=False).astype(str)
    U["same_chrom"] = U.chromA == U.chromB
    U["dist"] = np.where(U.same_chrom, (U.posA - U.posB).abs(), -1)

    # ---- checks: per-person counts sum to the pooled counts; pooled RNA reproduced
    S = P.groupby("unit")[["kA", "nA", "kB", "nB", "cA", "cB", "L"]].sum().reindex(U.unit)
    for k in ("kA", "nA", "kB", "nB"):
        dmax = np.abs(S[k].to_numpy() - U[k].to_numpy(float)).max()
        assert dmax == 0, (k, dmax)
    npeople = P.groupby("unit").size().reindex(U.unit).to_numpy()
    assert (npeople == U.people.to_numpy()).all()
    pr = U.tier_rna.to_numpy() == "pooled"
    with np.errstate(invalid="ignore", divide="ignore"):
        ra = np.log1p(S.cA.to_numpy() / S.L.to_numpy())
    err = np.abs(ra[pr] - U.A_rna.to_numpy(float)[pr])
    assert np.nanmax(err) < 1e-3, np.nanmax(err)
    log(f"checks passed: per-person FIRE counts sum to the pooled counts for all {len(U):,} units; people per unit "
        f"equal; pooled RNA label reproduced (max error {np.nanmax(err):.1e}) for {pr.sum():,} units")
    U.to_parquet(C.DATA / "units.parquet", index=False)
    rr = rg.reset_index().drop_duplicates("i").set_index("i").reindex(p.i.to_numpy())
    p = p.assign(idA=rr.idA.to_numpy(), idB=rr.idB.to_numpy(), repA=rr.repA.to_numpy(), repB=rr.repB.to_numpy())
    p[["irow", "unit", "individual", "hap_a", "fold_a", "bin_weight", "idA", "idB", "repA", "repB"]].to_parquet(C.DATA / "unit_rows.parquet", index=False)
    log("units by kind:", U.kind.value_counts().to_dict(), "| active:", int(U.active.sum()),
        "| RNA pooled:", int(pr.sum()))


if __name__ == "__main__":
    sys.exit(main())
