"""Step 6 (env mp_torch, CPU, < 1 min): where the two copies of a pair lie, PHR pairs against the other
segmental duplications (the bar on the talk's dataset slide).

PHR pairs = kinds PHR (both copies in PHRs of the PHR repository's table) and PHR_SD (a PHR copy and its duplicate
elsewhere); SD = the other segmental duplications. One row per pooled pair of copies (units.parquet of step 1, by
its two regions): on different chromosomes, or on the same chromosome less / more than 1 Mb apart (CHM13 places).
Also the counts behind it: pairs of copies in one person's genome, families, pooled benchmark bins.
Output: results/tables/why/pair_kinds.tsv
Usage: python 06_pair_kinds.py
"""
import numpy as np
import pandas as pd

import why_config as C
import ilib as I

GROUP = {"PHR": "PHR", "PHR_SD": "PHR", "SD": "SD"}
PLACES = ("same chromosome, < 1 Mb apart", "same chromosome, >= 1 Mb apart", "different chromosomes")


def main():
    P = pd.read_csv(C.SUB6 / "pairs.tsv", sep="\t", usecols=["pair_uid", "kind", "family_a"])
    P = P[P.kind.isin(GROUP)].assign(group=lambda d: d.kind.map(GROUP))
    U = pd.read_parquet(C.DATA / "units.parquet", columns=["unit", "kind", "family", "a", "b", "same_chrom", "dist"])
    U = U[U.kind.isin(GROUP)].assign(group=lambda d: d.kind.map(GROUP))
    rows = []
    for g in ("PHR", "SD"):
        p, u = P[P.group == g], U[U.group == g]
        rows += [dict(group=g, measure="pairs (one person's two copies)", value=len(p)), dict(group=g, measure="families", value=p.family_a.nunique()),
                 dict(group=g, measure="benchmark bins", value=len(u)), dict(group=g, measure="benchmark bin families", value=u.family.nunique())]
        q = u.groupby(["a", "b"]).agg(same=("same_chrom", "first"), dist=("dist", "first"))
        place = np.where(~q.same.to_numpy(bool), PLACES[2], np.where(q.dist < 1_000_000, PLACES[0], PLACES[1]))
        rows += [dict(group=g, measure=f"pairs of copies: {nm}", value=float(np.mean(place == nm)), n=len(q)) for nm in PLACES]
    R = pd.DataFrame(rows)
    R.to_csv(C.RES / "pair_kinds.tsv", sep="\t", index=False, float_format="%.5f")
    I.log("\n" + R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
