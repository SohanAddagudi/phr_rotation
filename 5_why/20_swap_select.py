"""Step 20 (env mp_torch, CPU, ~3 min): loci and input recipes of the copy-versus-context experiment.

Question: when AlphaGenome predicts that the two copies of a pair differ, is that because of the copy's own sequence
or because of what surrounds it in the 1 Mb input? For a pair (A, B) the homologous block around a bin is exchanged
between the two inputs, a 2 x 2 design (sequence of A or B) x (context of A or B):

    f(seq A, ctx A)   natural A        f(seq B, ctx A)   B's block pasted into A's surroundings
    f(seq A, ctx B)   A's block in B   f(seq B, ctx B)   natural B

so the predicted difference D = f(AA) - f(BB) splits EXACTLY into
    sequence effect  S  = [ (f(AA) - f(BA)) + (f(AB) - f(BB)) ] / 2      (same context, other sequence)
    context effect   Cx = [ (f(AA) - f(AB)) + (f(BA) - f(BB)) ] / 2      (same sequence, other context)
The block is the homologous sequence within +- m bins of the target bin (m = 4, 16, 64, 256: blocks of 1.2, 4.2,
16.5 and 65.7 kb) and "full": the whole collinear homologous stretch that holds the bin (clipped at +- 3,000 bins).
A radius that reaches beyond the homologous stretch on both sides is the same swap as "full" and is not run twice.

Homologous stretch (chain): the pair's aligned bins sorted along copy A; neighbours are linked if they are on the
same strand, <= 5 kb apart on A, in the same order on B, and their A and B distances differ by <= max(256 bp, 20%).
Unaligned bins between two linked bins (insertions, deletions) travel with their own copy's block.

Loci (one bin per unit, at most 2 per family and stratum, 8 for PHRs; all from held-out test rows):
  SD, PHR (PHR + PHR_SD)   pooled tier.  strata: active (random active units), predicted (random among the 10%
                           largest predicted FIRE differences of the final model), rna (random RNA-active units)
  allelic                  a person's two haplotypes (AL_dup, AL_unique, tier `allele`), single-person labels; same strata
  normal                   matched normal pairs (two unrelated single-copy regions of one haplotype), pooled tier:
                           active and random. No homology: the block is +- m bins around each bin.
Outputs ($DATA/swap/): loci.parquet (one row per locus: labels, stored predictions, extents), jobs.parquet (one row
per model input: the recipe to build it).
Usage: python 20_swap_select.py
"""
import sys

import numpy as np
import pandas as pd

import why_config as C

OUT = C.DATA / "swap"
RADII = [4, 16, 64, 256]
FULL_CLIP = 3000
N = {"SD": dict(active=150, predicted=100, rna=100), "PHR": dict(active=100, predicted=75, rna=75),
     "allelic": dict(active=100, predicted=75, rna=75), "normal": dict(active=125, random=125)}
MAX_PER_FAMILY = {"SD": 2, "PHR": 8, "allelic": 2, "normal": 2}     # PHRs: few families (most PHRs are linked)
MAX_GAP, TOL_ABS, TOL_REL = 5000, 256, 0.2
rng = np.random.default_rng(C.SEED)


def chains(g):
    """Chain id of every row of one pair (rows sorted by a_start)."""
    a, bs, rc = g.a_start.to_numpy(), g.b_start.to_numpy(), g.rc_b.to_numpy()
    dA = np.diff(a)
    dB = np.where(rc[1:], bs[:-1] - bs[1:], bs[1:] - bs[:-1])
    link = (rc[1:] == rc[:-1]) & (dA > 0) & (dA <= MAX_GAP) & (dB > 0) & (np.abs(dB - dA) <= np.maximum(TOL_ABS, TOL_REL * dA))
    return np.r_[0, np.cumsum(~link)]


def pick(cand, n, fam, cap):
    """n random rows of cand, at most cap per family."""
    c = cand.iloc[rng.permutation(len(cand))]
    c = c[c.groupby(fam).cumcount() < cap]
    return c.head(n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["pair_uid", "kind", "allelic_tier", "a_bin", "a_start", "a_end", "b_start", "b_end", "rc_b", "confident", "a_contig",
            "b_contig", "hap_a", "hap_b", "tier", "unit", "family_a", "fold_a", "pair_identity", "A", "B", "dT", "active",
            "people", "individual", "ident_w4", "ident_w16", "ident_w80", "div_w4", "div_w16", "div_w80", "depthA", "depthB"]
    b = pd.read_parquet(C.SUB6 / "bins.parquet", columns=cols)
    m = pd.read_parquet(C.SUB6 / "modalities.parquet", columns=["A_rna", "B_rna", "dT_rna", "confident_rna", "active_rna", "tier_rna"])
    b = pd.concat([b, m], axis=1)
    b["irow"] = np.arange(len(b))
    pr = pd.concat([pd.read_parquet(f) for f in sorted((C.RUNS / C.FINAL).glob("f*_test.parquet"))], ignore_index=True)
    b["test"] = False
    b.loc[pr.row.to_numpy(), "test"] = True
    for t in ("fire", "rna"):
        b[f"pd_{t}"] = np.nan
        b.loc[pr.row.to_numpy(), f"pd_{t}"] = (pr[f"pA_{t}"] - pr[f"pB_{t}"]).to_numpy()

    # ---- chains of every pair; extents of every row inside its chain
    b = b.sort_values(["pair_uid", "a_start"], kind="stable").reset_index(drop=True)
    ch = np.zeros(len(b), np.int64)
    for _, ix in b.groupby("pair_uid", sort=False).indices.items():
        ch[ix] = chains(b.iloc[ix])
    b["chain"] = pd.MultiIndex.from_arrays([b.pair_uid, ch]).factorize()[0]
    gc = b.groupby("chain").a_bin
    b["eL"], b["eR"] = b.a_bin - gc.transform("min"), gc.transform("max") - b.a_bin
    print(f"chains: {b.chain.nunique():,} in {b.pair_uid.nunique():,} pairs; rows with >= 4 bins of homology on both sides "
          f"{((b.eL >= 4) & (b.eR >= 4)).mean():.1%}; median extent (bins) {np.median(b.eL + b.eR + 1):.0f}", flush=True)
    ok = b.test & (b.eL >= RADII[0]) & (b.eR >= RADII[0]) & np.isfinite(b.dT)
    sel = []
    for cls, kinds in (("SD", ["SD"]), ("PHR", ["PHR", "PHR_SD"]), ("allelic", C.ALLELIC)):
        c = b[ok & b.kind.isin(kinds)]
        if cls == "allelic":
            c = c[(c.allelic_tier == "allele") & c.confident]
        else:
            c = c[c.tier == "pooled"]
        c = c.iloc[rng.permutation(len(c))].drop_duplicates("unit")       # one row per unit
        thr = c.pd_fire.abs().quantile(0.9)
        taken = set()
        for stratum, n in N[cls].items():
            q = c[~c.irow.isin(taken)]
            q = {"active": q[q.active], "predicted": q[q.pd_fire.abs() >= thr],
                 "rna": q[q.active_rna & q.confident_rna.fillna(False) & np.isfinite(q.dT_rna)]}[stratum]
            s = pick(q, n, "family_a", MAX_PER_FAMILY[cls])
            taken |= set(s.irow)
            sel.append(s.assign(cls=cls, stratum=stratum))
            print(f"{cls} / {stratum}: {len(s)} of {len(q):,} candidates, {s.family_a.nunique()} families", flush=True)
    S = pd.concat(sel, ignore_index=True)

    # ---- matched normal pairs (pooled tier, test predictions stored)
    NP = pd.read_parquet(C.SUB6 / "normal_pairs.parquet")
    nb = pd.read_parquet(C.SUB6 / "normal.parquet", columns=["hap", "contig", "start", "region", "individual"])
    q = pd.concat([pd.read_parquet(f) for f in sorted((C.RUNS / C.FINAL).glob("f*_normal_pairs.parquet"))]).set_index("i_pair")
    NP["pd_fire"], NP["pd_rna"] = q.pd_fire.reindex(NP.index), q.pd_rna.reindex(NP.index)
    c = NP[(NP.tier == "pooled") & np.isfinite(NP.pd_fire) & np.isfinite(NP.dT)].copy()
    c["inp"] = c.index
    taken, nsel = set(), []
    for stratum, n in N["normal"].items():
        qn = c[~c.inp.isin(taken)]
        qn = qn[qn.active] if stratum == "active" else qn
        s = pick(qn, n, "pair", MAX_PER_FAMILY["normal"])
        taken |= set(s.inp)
        nsel.append(s.assign(cls="normal", stratum=stratum))
        print(f"normal / {stratum}: {len(s)} of {len(qn):,} candidates", flush=True)
    NS = pd.concat(nsel, ignore_index=True)

    # ---- recipes
    jobs, loci = [], []
    bi = b.set_index("irow")
    by_chain = {k: v for k, v in b.groupby("chain").indices.items() if k in set(S.chain)}

    def nat(lid, cond, hap, contig, ts):
        jobs.append(dict(locus=lid, cond=cond, ctx_hap=hap, ctx_contig=contig, cut_lo=int(ts), cut_hi=int(ts), don_hap="",
                         don_contig="", don_lo=0, don_hi=0, don_rc=False, t_off=0))

    for lid, r in enumerate(S.itertuples()):
        g = b.iloc[by_chain[r.chain]]
        ab = g.a_bin.to_numpy()
        tsA = int(r.a_start)
        cB = (r.b_start + r.b_end) / 2
        tsB = int(np.floor(cB + 0.5)) - 64                          # the 128 bp read out on copy B: [tsB, tsB + 128)
        nat(lid, "AA", r.hap_a, r.a_contig, tsA)
        nat(lid, "BB", r.hap_b, r.b_contig, tsB)
        conds = {}
        for name, mm in [(f"m{m}", m) for m in RADII] + [("full", FULL_CLIP)]:
            if name != "full" and r.eL <= mm and r.eR <= mm:
                continue                                           # the same swap as "full"
            w = np.flatnonzero(np.abs(ab - r.a_bin) <= mm)
            L, R = g.iloc[w[0]], g.iloc[w[-1]]
            aLo, aHi = int(L.a_start), int(R.a_end)
            bLo, bHi = (int(R.b_start), int(L.b_end)) if r.rc_b else (int(L.b_start), int(R.b_end))
            assert aLo < aHi and bLo < bHi, (lid, name)
            offB = (bHi - tsB - 128) if r.rc_b else (tsB - bLo)    # start of B's target bin inside its block, A orientation
            offA = (aHi - tsA - 128) if r.rc_b else (tsA - aLo)    # start of A's target bin inside its block, B orientation
            if not (offA >= 0 and offB >= 0 and offA + 128 <= aHi - aLo and offB + 128 <= bHi - bLo):
                continue                                           # the read-out bin does not lie inside the block
            jobs.append(dict(locus=lid, cond=f"BA_{name}", ctx_hap=r.hap_a, ctx_contig=r.a_contig, cut_lo=aLo, cut_hi=aHi,
                             don_hap=r.hap_b, don_contig=r.b_contig, don_lo=bLo, don_hi=bHi, don_rc=bool(r.rc_b),
                             t_off=int(offB)))
            jobs.append(dict(locus=lid, cond=f"AB_{name}", ctx_hap=r.hap_b, ctx_contig=r.b_contig, cut_lo=bLo, cut_hi=bHi,
                             don_hap=r.hap_a, don_contig=r.a_contig, don_lo=aLo, don_hi=aHi, don_rc=bool(r.rc_b),
                             t_off=int(offA)))
            conds[name] = (aHi - aLo, bHi - bLo)
        loci.append(dict(locus=lid, cls=r.cls, stratum=r.stratum, kind=r.kind, irow=r.irow, inp=-1, unit=r.unit,
                         family=r.family_a, fold=r.fold_a, pair_uid=r.pair_uid, individual=r.individual, tier=r.tier,
                         identity=r.pair_identity, rc_b=r.rc_b, eL=r.eL, eR=r.eR, same_contig=r.a_contig == r.b_contig,
                         dist=abs(r.a_start - r.b_start) if r.a_contig == r.b_contig else -1,
                         A=r.A, B=r.B, dT=r.dT, A_rna=r.A_rna, B_rna=r.B_rna, dT_rna=r.dT_rna, active=r.active,
                         active_rna=bool(r.active_rna), rna_ok=bool(r.confident_rna) if r.confident_rna == r.confident_rna else False,
                         people=r.people, pd_fire=r.pd_fire, pd_rna=r.pd_rna,
                         ident_w4=r.ident_w4, ident_w16=r.ident_w16, ident_w80=r.ident_w80,
                         div_w4=r.div_w4, div_w16=r.div_w16, div_w80=r.div_w80,
                         full_lenA=conds.get("full", (0, 0))[0], full_lenB=conds.get("full", (0, 0))[1], conds=",".join(conds)))
    del bi
    base = len(S)
    for k, r in enumerate(NS.itertuples()):
        lid = base + k
        n1, n2 = nb.iloc[r.i1], nb.iloc[r.i2]
        nat(lid, "AA", n1.hap, n1.contig, n1.start)
        nat(lid, "BB", n2.hap, n2.contig, n2.start)
        for m in RADII:
            lo1, hi1, lo2, hi2 = n1.start - 128 * m, n1.start + 128 * (m + 1), n2.start - 128 * m, n2.start + 128 * (m + 1)
            jobs.append(dict(locus=lid, cond=f"BA_m{m}", ctx_hap=n1.hap, ctx_contig=n1.contig, cut_lo=int(lo1), cut_hi=int(hi1),
                             don_hap=n2.hap, don_contig=n2.contig, don_lo=int(lo2), don_hi=int(hi2), don_rc=False, t_off=128 * m))
            jobs.append(dict(locus=lid, cond=f"AB_m{m}", ctx_hap=n2.hap, ctx_contig=n2.contig, cut_lo=int(lo2), cut_hi=int(hi2),
                             don_hap=n1.hap, don_contig=n1.contig, don_lo=int(lo1), don_hi=int(hi1), don_rc=False, t_off=128 * m))
        loci.append(dict(locus=lid, cls="normal", stratum=r.stratum, kind="normal", irow=-1, inp=r.inp, unit=-1, family=r.pair,
                         fold=r.fold, pair_uid=r.pair, individual=n1.individual, tier=r.tier, identity=np.nan, rc_b=False,
                         eL=-1, eR=-1, same_contig=n1.contig == n2.contig,
                         dist=abs(n1.start - n2.start) if n1.contig == n2.contig else -1, A=r.A1, B=r.A2, dT=r.dT,
                         A_rna=np.nan, B_rna=np.nan, dT_rna=np.nan, active=r.active, active_rna=False, rna_ok=False,
                         people=r.people, pd_fire=r.pd_fire, pd_rna=r.pd_rna, full_lenA=0, full_lenB=0,
                         conds=",".join(f"m{m}" for m in RADII)))
    Lc, J = pd.DataFrame(loci), pd.DataFrame(jobs)
    J["job"] = np.arange(len(J))
    Lc.to_parquet(OUT / "loci.parquet", index=False)
    J.to_parquet(OUT / "jobs.parquet", index=False)
    print(f"loci {len(Lc):,}: {Lc.groupby(['cls', 'stratum']).size().to_dict()}")
    print(f"model inputs {len(J):,} ({len(J) / len(Lc):.1f} per locus); by condition: {J.cond.value_counts().to_dict()}")
    hom = Lc[Lc.cls != "normal"]
    print("full block length on A (bp), quartiles by class:\n", hom.groupby("cls").full_lenA.describe()[["25%", "50%", "75%", "max"]].round(0))


if __name__ == "__main__":
    sys.exit(main())
