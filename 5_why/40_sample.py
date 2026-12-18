"""Step 40 (env hw_core, CPU, ~5 min): a random sample of PHR, SD and unique bins with their frozen AlphaGenome
embedding, for the short-read blind-spot analysis (steps 41, 42) and the comparison with the reference genome
(steps 50, 51). Nothing is computed with a model here.

Copies (one row = one 128 bp bin of one haplotype; a bin that is in several pairs is used once):
    PHR      bins of the dataset's PHR regions (coordinates = the PHR repository's; 60,000 at random)
    SD       bins of SD regions (60,000 at random, plus 25,000 of those inside a subtelomeric flank)
    unique   bins of the matched normal regions (single-copy DNA; 60,000 at random, plus all inside a flank)
Per copy: the embedding (3,072; scaled as the readouts see it), the measured accessibility of that person (f_ind) and,
where the bin is in the pooled tier, of all people (f_pool), RNA of that person, its place on CHM13, the identity to
the most similar partner (SD copies), its family, and, inside one of the 500 kb subtelomeric flanks, the distance
from the flank's telomere end. Column `sample`: random / flank; the analyses use the random sample.
Outputs ($DATA/latent/): region_copies.parquet, region_emb.f16.npy
Usage: python 40_sample.py
"""
import sys

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

OUT = C.DATA / "latent"
N_PER, N_SD_FLANK = 60_000, 25_000
NEAR = 400_000
rng = np.random.default_rng(C.SEED + 18)


def flanks(people):
    """The PHR repo's 500 kb subtelomeric flanks of the given people: hap, contig, fs, fe (1-based), arm."""
    T = pd.read_csv(C.PHR_TABLE, sep="\t")
    T["sample"] = T.seq.str.split("#").str[0]
    T = T[T["sample"].isin(people)].copy()
    T["hap"] = T["sample"] + "." + T.seq.str.split("#").str[1]
    T["contig"] = T.seq.str.split(":").str[0]
    fl = T.seq.str.split(":").str[1].str.split("_").str[0]
    T["fs"], T["fe"] = fl.str.split("-").str[0].astype(int), fl.str.split("-").str[1].astype(int)
    T["flank_arm"] = T.seq.str.rsplit("_", n=2).str[1] + "_" + T.arm.str[0]
    return T[["hap", "contig", "fs", "fe", "flank_arm"]]


def tel_distance(d, Fk):
    """Distance (kb) of every row of d (hap, contig, start) from the telomere end of its flank; NaN outside a flank."""
    m = d[["hap", "contig", "start"]].reset_index().merge(Fk, on=["hap", "contig"], how="inner")
    m = m[(m.start >= m.fs - 1) & (m.start < m.fe)]
    m["tel_kb"] = np.where(m.flank_arm.str.endswith("_p"), m.start - (m.fs - 1), m.fe - m.start - 128) / 1000
    m = m.drop_duplicates("index").set_index("index")
    return m.tel_kb.reindex(d.index), m.flank_arm.reindex(d.index)


def read_rows(X, rows):
    """Rows of the stored feature matrix (any order), float16."""
    o = np.argsort(rows)
    out = np.empty((len(rows), X.shape[1]), np.float16)
    for s in range(0, len(rows), 4000):
        ix = o[s:s + 4000]
        out[ix] = X[rows[ix]]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["kind", "tier", "a", "b", "hap_a", "hap_b", "a_contig", "a_start", "b_contig", "b_start", "individual", "family_a", "family_b",
            "A", "B", "A_ind", "B_ind", "identity", "pair_identity", "div_w16", "confident", "rc_b"]
    b = pd.read_parquet(C.SUB6 / "bins.parquet", columns=cols)
    md = pd.read_parquet(C.SUB6 / "modalities.parquet", columns=["A_rna_ind", "B_rna_ind", "confident_rna_ind"])
    lp = pd.read_parquet(C.LOCUS_PAIRS, columns=["chromA", "posA", "chromB", "posB"])
    for c in ("kind", "tier", "a", "b", "hap_a", "hap_b", "a_contig", "b_contig", "individual"):
        b[c] = b[c].astype(str)                                # stored as categoricals
    nA = len(b)
    b["irow"] = np.arange(nA)
    near = ((b.a_contig == b.b_contig) & ((b.a_start - b.b_start).abs() <= NEAR) & b.kind.isin(C.PARALOG)).to_numpy()
    par = b.kind.isin(C.PARALOG).to_numpy()
    sides = []
    for s, o in (("a", "A"), ("b", "B")):
        d = pd.DataFrame(dict(hap=b[f"hap_{s}"], contig=b[f"{s}_contig"], start=b[f"{s}_start"], rid=b[s], individual=b.individual,
                              family=b[f"family_{s}"].astype(str), f_ind=I.frac(b[f"{o}_ind"]), f_pool=np.where(b.tier == "pooled", I.frac(b[o]), np.nan),
                              rna=np.where(md.confident_rna_ind.fillna(False).to_numpy(bool), md[f"{o}_rna_ind"].to_numpy(float), np.nan),
                              chrom=lp[f"chrom{o}"].astype(str), pos=lp[f"pos{o}"], emb_row=b.irow + (0 if s == "a" else nA),
                              ident=np.where(par, b.pair_identity, np.nan), near=near, paralog=par, confident=b.confident))
        sides.append(d)
    cop = pd.concat(sides, ignore_index=True)
    g = cop.groupby(["hap", "contig", "start"], sort=False)
    cop["ident_max"], cop["near_any"] = g.ident.transform("max"), g.near.transform("max")
    cop = cop[cop.confident].drop_duplicates(["hap", "contig", "start"]).drop(columns=["ident", "near", "paralog", "confident"])
    cop["cls"] = cop.rid.str[:2].map({"PH": "PHR", "SD": "SD"})
    cop = cop[cop.cls.notna()]
    nb = pd.read_parquet(C.SUB6 / "normal.parquet", columns=["hap", "contig", "start", "region", "individual", "A", "A_ind", "tier", "confident"])
    for c in ("hap", "contig", "individual", "tier"):
        nb[c] = nb[c].astype(str)
    nm = pd.read_parquet(C.SUB6 / "normal_modalities.parquet", columns=["A_rna", "confident_rna"])
    ln = pd.read_parquet(C.LOCUS_NORMAL, columns=["chrom", "pos"])
    nrm = pd.DataFrame(dict(hap=nb.hap, contig=nb.contig, start=nb.start, rid=nb.region.astype(str), individual=nb.individual, family="",
                            f_ind=I.frac(nb.A_ind), f_pool=np.where(nb.tier == "pooled", I.frac(nb.A), np.nan),
                            rna=np.where(nm.confident_rna.fillna(False).to_numpy(bool), nm.A_rna.to_numpy(float), np.nan),
                            chrom=ln.chrom.astype(str), pos=ln.pos, emb_row=2 * nA + np.arange(len(nb)), ident_max=np.nan, near_any=False, cls="unique"))[nb.confident.to_numpy(bool)]
    people = sorted(b.individual.unique())
    Fk = flanks(people)
    allc = pd.concat([cop, nrm], ignore_index=True)
    allc["tel_kb"], allc["flank_arm"] = tel_distance(allc, Fk)
    I.log("confident copies: " + str(allc.cls.value_counts().to_dict()) + " | inside a flank: " + str(allc[allc.tel_kb.notna()].cls.value_counts().to_dict()))
    take = []
    for c in ("PHR", "SD", "unique"):
        q = allc[allc.cls == c]
        s = q.sample(min(N_PER, len(q)), random_state=int(rng.integers(1 << 31)))
        fl = q[q.tel_kb.notna() & ~q.index.isin(s.index)]
        if c == "SD":
            fl = fl.sample(min(N_SD_FLANK, len(fl)), random_state=int(rng.integers(1 << 31)))
        take += [s.assign(sample="random"), fl.assign(sample="flank") if c != "PHR" else fl.iloc[:0].assign(sample="flank")]
    S = pd.concat(take, ignore_index=True)
    I.log("sampled copies: " + str(S.groupby(["cls", "sample"]).size().to_dict()))

    X = np.load(C.FEAT_AG / "agraw.f16.npy", mmap_mode="r")
    assert len(X) == 2 * nA + len(nb)
    I.log("reading the embeddings of the copies")
    np.save(OUT / "region_emb.f16.npy", read_rows(X, S.emb_row.to_numpy()))
    S.to_parquet(OUT / "region_copies.parquet", index=False)

    I.log("done")


if __name__ == "__main__":
    sys.exit(main())
