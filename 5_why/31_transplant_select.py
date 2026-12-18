"""Step 31 (env hw_core, CPU, ~2 min): blocks and model inputs of the block-transplant experiment, the swap in the
model's latent space (step 32 runs them).

For a block X present at two places A and B (step 30) four 1 Mb inputs are built, each with the block at the same
position of the input (it starts on output bin 4,088 and covers 16 bins):

    AA   X's copy of A in A's surroundings (natural)        BA   X's copy of B pasted over X at A
    BB   X's copy of B in B's surroundings (natural)        AB   X's copy of A pasted over X at B

Only the block's own 2 kb is exchanged, so between AA and AB (and between BA and BB) the block's sequence is the
same letter for letter and only its surroundings differ. Two blocks X and Y are taken per pair of places (half of
the pairs: the nearest other block; the other half: the farthest), to ask whether the change caused by the
surroundings is the same vector for different blocks.

Pairs of places (copies on different contigs or more than 1 Mb apart; at most 2 per family, 8 for PHRs):
  SD 350, PHR-PHR 150, PHR with an SD partner 100, allelic 100 (one place, a person's two haplotypes), and
  100 pairs of unrelated single-copy regions of one haplotype (no homology: X at B is a different sequence).
Outputs ($DATA/whatwhere/): tp_inst.parquet (one row per block), tp_jobs.parquet (one row per model input)
Usage: python 31_transplant_select.py
"""
import numpy as np
import pandas as pd

import why_config as C
import ilib as I

from lib import subset as dev  # noqa: E402

WW = C.DATA / "whatwhere"
N = {"SD": 350, "PHR-PHR": 150, "PHR-SD": 100, "allelic": 100, "unrelated": 100}
CAP = {"SD": 2, "PHR-PHR": 8, "PHR-SD": 8, "allelic": 2, "unrelated": 1}
PER_PLACES = {"SD": 1, "PHR-PHR": 3, "PHR-SD": 1, "allelic": 99}       # people per pair of regions (PHR-PHR: few arm pairs)
TILE, NEAR_KB = 2048, 1000
rng = np.random.default_rng(C.SEED + 24)


def clean(hap, contig, lo, hi):
    s = dev.sequence(hap, contig, int(lo), int(hi))
    return "N" not in s


def main():
    T = pd.read_parquet(WW / "tiles.parquet")
    T["gap_kb"] = np.where(T.a_contig == T.b_contig, (T.a_pos - T.b_pos).abs() / 1000, np.inf)
    T["pfam"] = T.groupby("pid").family.transform(lambda v: v.mode().iat[0])
    lb = T.b_hi - T.b_lo
    T = T[(T.n == 16) & (T.a_hi - T.a_lo == TILE) & (lb >= 0.8 * TILE) & (lb <= 1.2 * TILE)].copy()
    far = (T.gap_kb > NEAR_KB) | (T.kind.isin(["AL_dup", "AL_unique"]))
    T = T[far]
    T["grp"] = np.select([T.kind == "SD", T.kind == "PHR", T.kind == "PHR_SD"], ["SD", "PHR-PHR", "PHR-SD"], "allelic")
    inst = []
    for grp, n in N.items():
        if grp == "unrelated":
            continue
        q = T[T.grp == grp]
        cnt = q.groupby("pid").size()
        pids = cnt[cnt >= 2].index.to_numpy()
        info = q.drop_duplicates("pid").set_index("pid").loc[pids]
        o = rng.permutation(len(pids))
        # few instances per pair of regions (different people repeat the same two places), then the family cap
        info = info.iloc[o]
        info = info[info.groupby(["a", "b"]).cumcount() < PER_PLACES[grp]]
        info = info[info.groupby("pfam").cumcount() < CAP[grp]]
        took = 0
        for i, pid in enumerate(info.index):
            if took >= n:
                break
            g = q[q.pid == pid].sort_values("a_lo")
            g = g[[clean(r.hap_a, r.a_contig, r.a_lo, r.a_hi) and clean(r.hap_b, r.b_contig, r.b_lo, r.b_hi) for r in g.itertuples()]]
            if len(g) < 2:
                continue
            x = g.iloc[rng.integers(len(g))]
            d = (g.a_lo - x.a_lo).abs()
            oth = g[d >= TILE]
            if len(oth) == 0:
                continue
            d = d[oth.index]
            y = oth.loc[d.idxmin()] if took % 2 == 0 else oth.loc[d.idxmax()]
            for slot, r in (("X", x), ("Y", y)):
                inst.append(dict(inst=f"{grp}|{pid}", grp=grp, slot=slot, tid=int(r.tid), family=r.pfam, identity=r.identity, sep_kb=abs(y.a_lo - x.a_lo) / 1000,
                                 hap_a=r.hap_a, a_contig=r.a_contig, a_lo=int(r.a_lo), a_hi=int(r.a_hi), hap_b=r.hap_b, b_contig=r.b_contig, b_lo=int(r.b_lo), b_hi=int(r.b_hi),
                                 rc=bool(r.rc_b), a=r.a, b=r.b, individual=r.individual))
            took += 1
        I.log(f"{grp}: {took} pairs of places from {info.pfam.nunique()} families (candidates {len(pids)})")
    # unrelated single-copy regions: tile k of region 1 against tile k of region 2
    Nt = pd.read_parquet(WW / "ntiles.parquet")
    Nt = Nt[Nt.n == 16]
    reg = Nt.groupby("region").agg(hap=("hap", "first"), chrom=("chrom", "first")).reset_index()
    took = 0
    for hap, g in reg.groupby("hap"):
        r = g.region.to_numpy()[rng.permutation(len(g))]
        for r1, r2 in zip(r[0::2], r[1::2]):
            if took >= N["unrelated"] or took >= 2 * (list(reg.hap.unique()).index(hap) + 1):
                break
            t1, t2 = Nt[Nt.region == r1].set_index("tile"), Nt[Nt.region == r2].set_index("tile")
            if t1.chrom.iat[0] == t2.chrom.iat[0]:
                continue
            common = np.intersect1d(t1.index, t2.index)
            common = [k for k in common if clean(hap, t1.contig.iat[0], t1.lo[k], t1.lo[k] + TILE) and clean(hap, t2.contig.iat[0], t2.lo[k], t2.lo[k] + TILE)]
            if len(common) < 2:
                continue
            kx = int(rng.choice(common))
            oth = [k for k in common if k != kx]
            ky = min(oth, key=lambda k: abs(k - kx)) if took % 2 == 0 else max(oth, key=lambda k: abs(k - kx))
            for slot, k in (("X", kx), ("Y", ky)):
                inst.append(dict(inst=f"unrelated|{r1}|{r2}", grp="unrelated", slot=slot, tid=-1, family=r1, identity=np.nan, sep_kb=abs(ky - kx) * TILE / 1000,
                                 hap_a=hap, a_contig=t1.contig.iat[0], a_lo=int(t1.lo[k]), a_hi=int(t1.lo[k]) + TILE, hap_b=hap, b_contig=t2.contig.iat[0],
                                 b_lo=int(t2.lo[k]), b_hi=int(t2.lo[k]) + TILE, rc=False, a=r1, b=r2, individual=t1.individual.iat[0]))
            took += 1
    I.log(f"unrelated: {took} pairs of regions")
    S = pd.DataFrame(inst)
    S["block"] = np.arange(len(S))
    jobs = []
    for r in S.itertuples():
        A, B = (r.hap_a, r.a_contig, r.a_lo, r.a_hi), (r.hap_b, r.b_contig, r.b_lo, r.b_hi)
        for cond, ctx, don in (("AA", A, A), ("BB", B, B), ("BA", A, B), ("AB", B, A)):
            jobs.append(dict(block=r.block, cond=cond, ctx_hap=ctx[0], ctx_contig=ctx[1], cut_lo=ctx[2], cut_hi=ctx[3],
                             don_hap=don[0], don_contig=don[1], don_lo=don[2], don_hi=don[3], don_rc=bool(r.rc) and ctx is not don))
    J = pd.DataFrame(jobs)
    J["job"] = np.arange(len(J))
    S.to_parquet(WW / "tp_inst.parquet")
    J.to_parquet(WW / "tp_jobs.parquet")
    I.log(f"{len(S)} blocks, {len(J)} inputs | separation of the two blocks (kb), quartiles by group:\n"
          + S[S.slot == "X"].groupby("grp").sep_kb.describe()[["count", "25%", "50%", "75%", "max"]].round(1).to_string())


if __name__ == "__main__":
    main()
