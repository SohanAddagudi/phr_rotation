"""Step 11 (env dx2: minimap2; CPU, ~10 min with 32 processes): how alike the two segments of every pair are.

Per pair of step 10 (copy pairs and matched normal pairs): the two segments (the span of the pair's test bins on each
copy) are aligned with minimap2 (asm20): share of segment A that aligns, and identity. Used by step 12 to leave out
the few "normal" pairs whose two segments are old duplications of each other.
Output: $DATA/examples/pair_alignment.parquet
Usage: python 11_examples_alignment.py
"""
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd

import examples_config as C

dev = C.dev


def pair_job(args):
    cat, unit, hap, hap_b, ca, a0, a1, cb, b0, b1 = args
    tag = f"{abs(hash((cat, unit))):x}"
    fa, fb = C.TMP / f"{tag}_a.fa", C.TMP / f"{tag}_b.fa"
    fa.write_text(f">a\n{dev.sequence(hap, ca, a0, a1)}\n")
    fb.write_text(f">b\n{dev.sequence(hap_b, cb, b0, b1)}\n")
    paf = subprocess.run(["minimap2", "-x", C.MM2_PRESET, "-c", "-t", str(C.MM2_THREADS), str(fb), str(fa)],
                         capture_output=True, text=True, check=True).stdout
    fa.unlink(), fb.unlink()
    iv, mat, blk = [], 0, 0
    for line in paf.splitlines():
        f = line.split("\t")
        iv.append((int(f[2]), int(f[3])))
        mat, blk = mat + int(f[9]), blk + int(f[10])
    cov, end = 0, -1                           # union of query intervals
    for s, e in sorted(iv):
        s = max(s, end)
        if e > s:
            cov, end = cov + e - s, e
    return dict(cat=cat, unit=unit, seg_len=a1 - a0, n_aln=len(iv), aligned_frac=cov / max(1, a1 - a0),
                mm2_identity=mat / blk if blk else np.nan)


def main():
    B = pd.read_parquet(C.DATA / "bins.parquet")
    g = B.groupby(["cat", "unit"])
    S = pd.DataFrame({"hap": g.hap.first(), "hap_b": g.hap_b.first(), "ca": g.ca.first(), "a0": g.sa.min(),
                      "a1": g.ea.max(), "cb": g.cb.first(), "b0": g.sb.min(), "b1": g.eb.max()}).reset_index()
    pj = [(r.cat, r.unit, r.hap, r.hap_b, r.ca, int(r.a0), int(r.a1), r.cb, int(r.b0), int(r.b1)) for r in S.itertuples()]
    with Pool(C.N_PROC) as p:
        A = pd.DataFrame(p.map(pair_job, pj, chunksize=4))
    A.to_parquet(C.DATA / "pair_alignment.parquet", index=False)
    print(A.groupby("cat")[["aligned_frac", "mm2_identity"]].describe().round(3).to_string(), flush=True)
    print("pairs with no alignment:", A.assign(none=A.n_aln == 0).groupby("cat").none.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
