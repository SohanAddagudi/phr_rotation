"""Step 33 (env mp_torch, CPU, ~1 min): the swap in the model's latent space (inputs of step 31, embeddings of
step 32): how much of the difference between two copies is "what" (the block's own sequence) and how much is "where"
(its surroundings), and do the two simply add?

For a block X at two places A and B four embeddings exist, each pooled over the block's own bins:
    AA natural at A,   BB natural at B,   BA = B's copy pasted over X at A,   AB = A's copy pasted over X at B.
The natural offset D = AA - BB splits exactly into
    what   S  = [(AA - BA) + (AB - BB)] / 2      same surroundings, other copy of the block
    where  Cx = [(AA - AB) + (BA - BB)] / 2      same letters, other surroundings
and the interaction In = [(AA - BA) - (AB - BB)] / 2 measures how far what and where fail to add ("left over").
Per group of pairs of places (SD, PHR on two chromosome ends, PHR with an SD partner, a person's two haplotypes,
unrelated single-copy regions): mean squared size of S, Cx and In (the talk's bar shows each as a share of their
sum), the share of the offset that travels with the block (sum S.D / sum D.D), the interaction's share, and the
cosine of S and Cx. Families of pairs of regions are resampled (1,000 times); every family counts equally.
Outputs (results/tables/why/): transplant_split.tsv, transplant_blocks.tsv (one row per block)
Usage: python 33_transplant.py
"""
import glob

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

WW = C.DATA / "whatwhere"
B0, BIN, NB = 24, 128, 16
GROUPS = ["unrelated", "allelic", "SD", "PHR-PHR", "PHR-SD"]


def ratio(B, num, den, w):
    a, _ = B.sums(num, w)
    b, _ = B.sums(den, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return I.ci(a / b)


def region_units():
    """Resampling unit of a pair of regions: the commonest family among all blocks of the two regions, over all
    people (step 30's blocks). One pair of regions seen in several people is then one observation."""
    T = pd.read_parquet(WW / "tiles.parquet", columns=["cls", "a", "b", "a_contig", "b_contig", "a_pos", "b_pos", "family"])
    # a pair whose two copies lie in ONE region is listed in both directions; one direction is kept
    mir = ((T.cls != "allelic") & (T.a == T.b) & np.where(T.a_contig == T.b_contig, T.a_pos > T.b_pos, T.a_contig > T.b_contig)).to_numpy()
    T = T[~mir]
    rp = np.where(T.a.to_numpy() < T.b.to_numpy(), T.a.to_numpy() + "|" + T.b.to_numpy(), T.b.to_numpy() + "|" + T.a.to_numpy())
    return pd.Series(T.family.to_numpy()).groupby(rp).agg(lambda v: v.mode().iat[0])


def main():
    S = pd.read_parquet(WW / "tp_inst.parquet")
    U = region_units()
    rp = np.where(S.a.to_numpy() < S.b.to_numpy(), S.a.to_numpy() + "|" + S.b.to_numpy(), S.b.to_numpy() + "|" + S.a.to_numpy())
    S["unit"] = U.reindex(rp).to_numpy()
    S["unit"] = S.unit.fillna(S.family)                                 # unrelated pairs: their first region
    J = pd.read_parquet(WW / "tp_jobs.parquet")
    E = np.load(WW / "tp_emb.f16.npy", mmap_mode="r")
    done = np.zeros(len(J), bool)
    for f in glob.glob(str(WW / "done_tp_p*of*.npy")):
        k, m = (int(v) for v in f.split("_p")[-1].replace(".npy", "").split("of"))
        done[np.arange(len(J))[k::m][np.load(f)]] = True
    I.log(f"inputs done: {done.sum():,} of {len(J):,}")
    pz = np.load(C.FEAT_AG / "agpca.npz")
    mu, sd = pz["mu"].astype(np.float32), pz["sd"].astype(np.float32)
    nb = ((J.don_hi - J.don_lo) // BIN).to_numpy()
    Z = {c: np.full((len(S), 3072), np.nan, np.float32) for c in ("AA", "BB", "BA", "AB")}
    for i in np.flatnonzero(done):
        j = J.iloc[i]
        e = (np.asarray(E[i], np.float32) - mu) / sd
        Z[j.cond][j.block] = e[B0:B0 + min(nb[i], NB + 3)].mean(0)
    ok = np.all([np.isfinite(Z[c][:, 0]) for c in Z], 0)
    AA, BB, BA, AB = (Z[c] for c in ("AA", "BB", "BA", "AB"))
    D, Sv, Cx, In = AA - BB, ((AA - BA) + (AB - BB)) / 2, ((AA - AB) + (BA - BB)) / 2, ((AA - BA) - (AB - BB)) / 2
    assert np.nanmax(np.abs(D - Sv - Cx)) < 1e-3
    sq = lambda v: np.einsum("ij,ij->i", v, v)  # noqa: E731
    S["ok"] = ok
    S["D2"], S["S2"], S["C2"], S["I2"], S["SD"], S["SC"] = sq(D), sq(Sv), sq(Cx), sq(In), np.einsum("ij,ij->i", Sv, D), np.einsum("ij,ij->i", Sv, Cx)
    S.to_csv(C.RES / "transplant_blocks.tsv", sep="\t", index=False, float_format="%.5g")
    I.log("blocks with all four inputs: " + str(S[S.ok].grp.value_counts().to_dict()))
    rows = []
    for g in GROUPS:
        m = (S.grp == g).to_numpy() & ok
        if m.sum() < 10:
            continue
        q = S[m]
        B = I.Boot(q.unit.to_numpy())
        w = B.fw(np.ones(len(q), bool))
        tot3 = q.S2 + q.C2 + q.I2
        rows.append(dict(group=g, n_blocks=len(q), n_families=B.G, **dict(zip(["share_block", "share_block_lo", "share_block_hi"], ratio(B, q.SD, q.D2, w))),
                         **dict(zip(["interaction", "interaction_lo", "interaction_hi"], ratio(B, q.I2, tot3, w))),
                         **dict(zip(["context_over_content", "coc_lo", "coc_hi"], ratio(B, q.C2, q.S2, w))),
                         D2=float(np.average(q.D2, weights=w)), S2=float(np.average(q.S2, weights=w)), C2=float(np.average(q.C2, weights=w)),
                         I2=float(np.average(q.I2, weights=w)),
                         cos_S_C=float(np.average(q.SC, weights=w) / np.sqrt(np.average(q.S2, weights=w) * np.average(q.C2, weights=w)))))
    SP = pd.DataFrame(rows)
    SP.to_csv(C.RES / "transplant_split.tsv", sep="\t", index=False, float_format="%.5g")
    print(SP.round(3).T.to_string())


if __name__ == "__main__":
    main()
