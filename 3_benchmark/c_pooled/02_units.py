"""Step 2 (env mp_torch, CPU): pooled units. A unit is one 128 bp cell of copy A's locus representative paired with
one place of copy B's locus: (locus A, representative cell of copy A, locus B, cluster of copy-B positions). Every
registered paralog bin (step 1) of every LCL haplotype falls in one unit.

Two loci can be aligned to each other in more than one register (tandem arrays, several alignment records of one
region pair), so the rows of one (locus A, cell A, locus B) can point at different places of copy B. The rows of each
(locus A, cell A, locus B) are sorted by copy-B position and a new unit starts wherever two neighbours are more than
B_TOL bp apart, so every paralogous alignment gets its own unit.

Per unit, summed over its rows (all haplotypes, all people):
  FIRE   k and n (fibre x bp in FIRE elements / covering) of copy A and copy B -> pooled fraction k / n
  RNA    Kinnex reads over the bin (expm1(A_rna) x library in millions) and library, rows that are RNA-confident,
         -> pooled reads per million
and the same for N_SPLITS random splits of the 25 people into two halves (population pseudo-replicates: the two
halves share no person, so their agreement counts only signal shared between people).
Outputs ($DATA/units/): rows.parquet (i, unit, individual), units.parquet (one row per unit: sums, people, haplotypes,
spanB = range of its rows' copy-B positions), halves.npz (fire_A, fire_B, rna_A, rna_B: (splits, 2, units) pooled
fraction / rate, NaN without data; fire_people, rna_people: people per half), splits.tsv (the people of half 0 / 1
per split; step 3 pools the normal regions over the same halves).
Usage: python 02_units.py
"""
import numpy as np
import pandas as pd

import pool_config as C

OUT = C.DATA / "units"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.concat([pd.read_parquet(p) for p in sorted((C.DATA / "register").glob("*.parquet"))], ignore_index=True)
    n0 = len(r)
    r = r[(r.repA >= 0) & (r.repB >= 0)].sort_values("i").reset_index(drop=True)
    print(f"registered rows: {len(r):,} of {n0:,} ({len(r) / n0:.1%})", flush=True)
    i = r.i.to_numpy()
    b = pd.read_parquet(C.BINS, columns=["individual", "hap_a", "family_a", "kind"]).iloc[i].reset_index(drop=True)
    c = pd.read_parquet(C.COUNTS, columns=["kA", "nA", "kB", "nB", "lenA", "lenB"]).iloc[i].reset_index(drop=True)
    m = pd.read_parquet(C.MODS, columns=["A_rna", "B_rna", "confident_rna"]).iloc[i].reset_index(drop=True)
    key0 = pd.MultiIndex.from_arrays([r.locA, r.repA // C.BIN, r.locB]).factorize()[0]
    rb = r.repB.to_numpy()
    o = np.lexsort((rb, key0))
    new = np.r_[True, (key0[o][1:] != key0[o][:-1]) | (np.diff(rb[o]) > C.B_TOL)]
    key = np.empty(len(r), np.int64)
    key[o] = np.cumsum(new) - 1
    g = pd.Series(rb).groupby(key)
    med, span = g.transform("median").to_numpy(), (g.transform("max") - g.transform("min")).to_numpy()
    print(f"units per (locus A, cell A, locus B): 1 for {(pd.Series(key).groupby(key0).nunique() == 1).mean():.1%} of them; "
          f"rows in a unit whose copy-B positions span <= 128 / 256 / 512 bp: "
          f"{(span <= 128).mean():.1%} / {(span <= 256).mean():.1%} / {(span <= 512).mean():.1%}", flush=True)
    U = key.max() + 1
    people = np.sort(b.individual.unique())
    ind = pd.Categorical(b.individual, categories=people).codes.astype(np.int64)
    hap = pd.factorize(b.hap_a)[0]
    lib = {}
    for f in (C.DX / "modalities" / "rna").glob("*.info.tsv"):
        x = pd.read_csv(f, sep="\t").iloc[0]
        lib[x.individual] = x.reads / 1e6
    L6 = b.individual.map(lib).to_numpy(float)
    rna_ok = m.confident_rna.fillna(False).to_numpy(bool) & np.isfinite(m.A_rna.to_numpy(float)) & \
        np.isfinite(m.B_rna.to_numpy(float)) & np.isfinite(L6)
    q = dict(kA=c.kA.to_numpy(float), nA=c.nA.to_numpy(float), kB=c.kB.to_numpy(float), nB=c.nB.to_numpy(float),
             fA=(c.nA / c.lenA.clip(lower=1)).to_numpy(float), fB=(c.nB / c.lenB.clip(lower=1)).to_numpy(float),
             cA=np.where(rna_ok, np.expm1(m.A_rna.to_numpy(float)) * L6, 0.0),
             cB=np.where(rna_ok, np.expm1(m.B_rna.to_numpy(float)) * L6, 0.0), L=np.where(rna_ok, L6, 0.0))
    s = lambda v, mk=None: np.bincount(key if mk is None else key[mk], v if mk is None else v[mk], U)  # noqa: E731
    nun = lambda g, mk=None: pd.DataFrame(dict(u=key if mk is None else key[mk], g=g if mk is None else g[mk])) \
        .drop_duplicates().u.value_counts().reindex(range(U), fill_value=0).to_numpy()  # noqa: E731
    un = pd.DataFrame(dict(unit=np.arange(U), locA=pd.Series(r.locA.to_numpy()).groupby(key).first().to_numpy(),
                           cellA=pd.Series((r.repA // C.BIN).to_numpy()).groupby(key).first().to_numpy(),
                           locB=pd.Series(r.locB.to_numpy()).groupby(key).first().to_numpy(),
                           repB=pd.Series(med).groupby(key).first().to_numpy(),
                           family=pd.Series(b.family_a.to_numpy()).groupby(key).first().to_numpy(),
                           kind=pd.Series(b.kind.to_numpy()).groupby(key).first().to_numpy(),
                           spanB=pd.Series(span).groupby(key).first().to_numpy(),
                           rows=np.bincount(key, minlength=U), people=nun(ind), haps=nun(hap),
                           people_rna=nun(ind, rna_ok), **{k: s(v) for k, v in q.items()}))
    un.to_parquet(OUT / "units.parquet", index=False)
    pd.DataFrame(dict(i=r.i.to_numpy(), unit=key, individual=b.individual.to_numpy())).to_parquet(OUT / "rows.parquet", index=False)
    # population pseudo-replicates
    rng = np.random.default_rng(C.SEED)
    H = {k: np.full((C.N_SPLITS, 2, U), np.nan, np.float32) for k in ("fire_A", "fire_B", "rna_A", "rna_B")}
    PP = {k: np.zeros((C.N_SPLITS, 2, U), np.int16) for k in ("fire_people", "rna_people")}
    sp_rows = []
    for sp in range(C.N_SPLITS):
        g = rng.permutation(len(people)) % 2
        sp_rows.append(dict(split=sp, half0=",".join(people[g == 0]), half1=",".join(people[g == 1])))
        for h in (0, 1):
            mk = g[ind] == h
            with np.errstate(invalid="ignore", divide="ignore"):
                H["fire_A"][sp, h] = s(q["kA"], mk) / s(q["nA"], mk)
                H["fire_B"][sp, h] = s(q["kB"], mk) / s(q["nB"], mk)
                H["rna_A"][sp, h] = s(q["cA"], mk) / s(q["L"], mk)
                H["rna_B"][sp, h] = s(q["cB"], mk) / s(q["L"], mk)
            PP["fire_people"][sp, h] = nun(ind, mk)
            PP["rna_people"][sp, h] = nun(ind, mk & rna_ok)
        print("split", sp, flush=True)
    np.savez(OUT / "halves.npz", **H, **PP)
    pd.DataFrame(sp_rows).to_csv(OUT / "splits.tsv", sep="\t", index=False)
    print(f"units: {U:,}; rows pooled: {len(r):,}; people per unit: " +
          str(pd.cut(un.people, [0, 1, 2, 4, 7, 11, 15, 19, 25]).value_counts().sort_index().to_dict()), flush=True)
    print("rows by people of their unit:", un.groupby(pd.cut(un.people, [0, 1, 2, 4, 7, 11, 15, 19, 25])).rows.sum().to_dict())


if __name__ == "__main__":
    main()
