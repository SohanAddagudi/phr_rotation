"""Step 42 (env mp_torch, CPU, ~45 GB RAM, ~10 min): does the short-read blind spot hurt the benchmark's long-read
readout? The steering edit of step 41 applied to both copies of every validation pair.

Step 41 showed that one direction of the frozen embedding ("duplicated, not unique") makes AlphaGenome's own heads
under-call duplicated DNA, and that moving duplicated bins along it lifts their signal. Here the same vector is added
to the embedding of both copies of every benchmark pair (every benchmark copy is duplicated DNA) and the depth-aware
readout `ag-glm-nb` (unchanged) is applied:
    eta' = c + w . (x + s delta),    predicted difference = link(eta'_A) - link(eta'_B)
A shift moves both copies by the same amount on the readout's linear scale, so it can change the predicted difference
only through the readout's floor.
The vector of fold k is fitted on step 40's closed sample bins whose family is not in fold k (unique bins: all).
Scored on the nested-validation rows of each fold, the benchmark's main categories (accessibility: pooled, active;
expression: all paralog bins), family weights; s = 0 is the readout as fitted, s = 1 the steering of step 41.
Output: results/tables/why/steer_readout.tsv (r per fold, assay and s; the talk shows the mean over folds)
Usage: python 42_steer_readout.py
"""
import importlib.util
import os
import sys

os.environ["PHR_SUBSET"] = "iter6_v6_lcl"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import why_config as C  # noqa: E402
import ilib as I  # noqa: E402

from lib import bench as L  # noqa: E402
from lib import stats  # noqa: E402

sys.path.insert(0, str(C.P.REPO / "4_models" / "c_readouts"))
import glm_readout as G  # noqa: E402   (the pooled input features of the readout)

spec = importlib.util.spec_from_file_location("steer", C.HOME / "41_steer.py")
S41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S41)
SCALES = (0, 0.5, 1, 2)


def steering_vectors(b):
    """One vector per benchmark fold (raw embedding units): mean of closed unique sample bins minus mean of closed
    duplicated sample bins whose family is outside the fold."""
    S, E = S41.sample()
    fam_fold = b.drop_duplicates("family_a").set_index("family_a").fold_a
    ff = S.family.map(fam_fold).to_numpy()
    dup = (S.cls.to_numpy() != "unique").astype(float)
    closed = np.isfinite(S.f_ind.to_numpy(float)) & (S.f_ind.to_numpy(float) < S41.CLOSED)
    out = {}
    for k in range(5):
        tr = closed & ((dup == 0) | (np.nan_to_num(ff, nan=-1) != k))
        out[k] = (E[tr & (dup == 0)].mean(0) - E[tr & (dup == 1)].mean(0)).astype(np.float32)
    return out


def main():
    b, nb, NP = L.tables()
    nA = len(b)
    X = G.load_features("agraw", b, I.log)                              # standardised, pooled over each unit's instances
    pz = np.load(C.FEAT_AG / "agpca.npz")
    delta = steering_vectors(b)
    RW = I.readout_weights()
    rows = []
    for k in range(5):
        D = L.FoldData(b, nb, NP, k)
        for assay in L.T:
            m, y, w = D.val_eval[(assay, L.MAIN[assay])]
            r_ = D.Fd.val_p[m]
            xa, xb = X[r_].float().numpy(), X[r_ + nA].float().numpy()
            W, c = RW[assay]
            wk = W[k].astype(np.float32)
            ea, eb = xa @ wk + c[k], xb @ wk + c[k]
            sh = float((delta[k] / pz["sd"]).astype(np.float32) @ wk)   # the shift on the readout's linear scale
            for s in SCALES:
                rows.append(dict(assay=assay, fold=k, scale=s, rows=int(m.sum()),
                                 r=stats.wcorr(I.link(ea + s * sh, assay) - I.link(eb + s * sh, assay), np.asarray(y, float), np.asarray(w, float))))
        I.log(f"fold {k} scored")
    R = pd.DataFrame(rows)
    R.to_csv(C.RES / "steer_readout.tsv", sep="\t", index=False, float_format="%.5f")
    I.log("\nmean validation r over the five folds:\n" + R.groupby(["assay", "scale"]).r.mean().unstack("assay").round(4).to_string())


if __name__ == "__main__":
    main()
