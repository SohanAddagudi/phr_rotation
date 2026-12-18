"""Step 51 (env mp_torch, CPU, < 1 min): does the reference genome hold a person's duplicated sequence where the
person has it? (the talk's slide "a person's PHRs are often not where the reference has them")

AlphaGenome was trained on one human genome, the reference hg38; the benchmark gives it each person's own assembly.
Input: the place of every sampled bin on hg38 (step 50) for the random sample of step 40 (60,000 PHR bins, 60,000
bins of other duplications, the unique bins). A bin is
    in place    hg38 holds its sequence between the hg38 positions of the unique anchors beside it
    elsewhere   hg38 holds its sequence, but only somewhere else
    absent      hg38 does not hold it
(bins without an anchor, or whose two flanks disagree with hg38, are left out of the per-haplotype shares).
Outputs (results/tables/why/):
    reference_status.tsv              shares per class (PHR, SD, unique), bases that differ where in place, and for
                                      the bins held only elsewhere: identity of the hg38 copy, share on another
                                      chromosome, share within 500 kb of an hg38 chromosome end
    reference_status_haplotypes.tsv   the same shares per haplotype (one dot of the slide's figure = one haplotype)
Usage: python 51_reference_status.py
"""
import numpy as np
import pandas as pd

import why_config as C
import ilib as I

REF = C.DATA / "refgenome"
LAT = C.DATA / "latent"
CLASSES = ["PHR", "SD", "unique"]


def sample_table():
    """The random sample of step 40 with its place on hg38."""
    S = pd.read_parquet(LAT / "region_copies.parquet")
    R = pd.read_parquet(REF / "copies_ref.parquet").drop(columns=["src_sample", "src_unit"])
    T = S.merge(R, on=["hap", "contig", "start"], how="left", validate="m:1")
    assert T.status.notna().all()
    # "unique" = matched normal bins with a place on CHM13; the normal regions also hold pericentromeric satellite bins
    # without one (many copies on hg38): not single-copy DNA, left out
    sat = (T.cls == "unique") & (T.chrom.astype(str) == "")
    T["cls"] = np.where(sat, "normal, no CHM13 place", T.cls)
    return T[T["sample"] == "random"]


def main():
    q = sample_table()
    fai = pd.read_csv(str(C.P.HG38_FA) + ".fai", sep="\t", header=None, usecols=[0, 1], names=["c", "n"]).set_index("c").n
    rows = []
    for c in CLASSES:
        d = q[q.cls == c]
        ip, el = d[d.status == "in place"], d[d.status == "elsewhere"]
        end = np.minimum(el.best_pos.to_numpy(float), el.best_chrom.map(fai).to_numpy(float) - el.best_pos.to_numpy(float))
        rows.append(dict(cls=c, bins=len(d), haplotypes=d.hap.nunique(),
                         **{f"share_{s.replace(' ', '_')}": float((d.status == s).mean())
                            for s in ("in place", "elsewhere", "absent", "flanks disagree", "no anchor")},
                         in_place_identical_512=float((ip.ref_w_diff == 0).mean()), in_place_diff_median=float(ip.ref_w_diff.median()),
                         elsewhere_best_identity_median=float(el.best_w_ident.median()),
                         elsewhere_other_chromosome=float((el.best_chrom != el.exp_chrom).mean()) if len(el) else np.nan,
                         elsewhere_within_500kb_of_end=float((end <= 500_000).mean()) if len(el) else np.nan))
    St = pd.DataFrame(rows)
    St.to_csv(C.RES / "reference_status.tsv", sep="\t", index=False, float_format="%.4f")
    print(St.T.to_string())
    d = q[~q.status.isin(["no anchor", "flanks disagree"])]
    H = d.groupby(["cls", "hap"]).apply(lambda v: pd.Series(dict(bins=len(v), in_place=(v.status == "in place").mean(),
                                                                 elsewhere=(v.status == "elsewhere").mean(), absent=(v.status == "absent").mean(),
                                                                 identical_512=((v.status == "in place") & (v.ref_w_diff == 0)).mean()))).reset_index()
    H = H[H.cls.isin(CLASSES)]
    H.to_csv(C.RES / "reference_status_haplotypes.tsv", sep="\t", index=False, float_format="%.4f")
    I.log("\n" + H.assign(out=H.elsewhere + H.absent).groupby("cls").out.describe()[["count", "min", "50%", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
