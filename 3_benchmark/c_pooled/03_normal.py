"""Step 3 (env dx2: pyBigWig; CPU): FIRE counts of every normal bin of iter4 in every LCL haplotype.

iter4's normal bins are single-copy DNA measured in one haplotype of one person (~17 fibres). Unique DNA has one
place in every genome, so it is registered through the whole-genome chains of dataset 6.0.0
(genomes/<hap>/to_chm13.chain.gz): a bin's first and last base are lifted from its own haplotype to CHM13 and from
CHM13 into each other haplotype (the block of the best-scoring chain that covers the position). A bin is found in
another haplotype when both ends map to the same contig, strand and chain and the mapped length is within
NORMAL_MAX_SHIFT bp of 128; its counts there are the per-base FIRE (k) and coverage (n) tracks summed over the 128 bp
centred on the mapped interval. The bin's own haplotype goes through the same code (identity map), which checks the
tracks against iter4's own counts.

Outputs ($DATA/normal/): hap/<hap>.npz (k, n: uint32 per normal bin, 0 = not found; ok: found),
chm13.parquet (per bin: CHM13 chromosome and position of its first base, -1 = not lifted),
people.npz (people: names; k, n: float32 (people, bins) summed over each person's haplotypes whose bin has a mean
fibre depth >= NORMAL_MIN_DEPTH; haps: uint8 number of such haplotypes).
Usage: python 03_normal.py
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import pool_config as C

OUT = C.DATA / "normal"
G = {}
KNEI = 16                                   # blocks looked at left of a CHM13 position (overlapping chains are rare)


class Chain:
    """Ungapped blocks of a haplotype's chain to CHM13. t = haplotype (always +), q = CHM13."""

    def __init__(self, hap):
        d = pd.read_csv(C.DX / "genomes" / hap / "to_chm13.chain.gz", sep=r"\s+", header=None, names=list(range(13)),
                        comment="#", dtype=str, engine="c")
        h = (d[0] == "chain").to_numpy()
        cid = np.cumsum(h) - 1
        H = d[h].reset_index(drop=True)
        tn, qn = H[2].to_numpy(), H[7].to_numpy()
        self.tnames, ti = np.unique(tn, return_inverse=True)
        self.qnames, qi = np.unique(qn, return_inverse=True)
        score, qsize = H[1].astype(np.int64).to_numpy(), H[8].astype(np.int64).to_numpy()
        tst, qst, qrev = H[5].astype(np.int64).to_numpy(), H[10].astype(np.int64).to_numpy(), (H[9] == "-").to_numpy()
        assert (H[4] == "+").all()
        b = d[~h]
        c = cid[~h]
        size = b[0].astype(np.int64).to_numpy()
        dt, dq = b[1].fillna("0").astype(np.int64).to_numpy(), b[2].fillna("0").astype(np.int64).to_numpy()
        first = np.r_[True, c[1:] != c[:-1]]
        ct, cq = np.cumsum(size + dt) - (size + dt), np.cumsum(size + dq) - (size + dq)
        base_t = np.maximum.accumulate(np.where(first, ct, 0))
        base_q = np.maximum.accumulate(np.where(first, cq, 0))
        ts = tst[c] + ct - base_t
        qs = qst[c] + cq - base_q                       # on the q strand of the chain
        rev = qrev[c]
        qf = np.where(rev, qsize[c] - qs - size, qs)    # forward CHM13 start of the block
        self.size, self.rev, self.score, self.cid = size, rev, score[c], c
        # by haplotype position (single coverage on the haplotype side)
        o = np.lexsort((ts, ti[c]))
        self.t_key, self.t_o = ti[c][o].astype(np.int64) << 40 | ts[o], o
        self.ts, self.qf, self.ti, self.qi = ts, qf, ti[c], qi[c]
        o = np.lexsort((qf, qi[c]))
        self.q_key, self.q_o = qi[c][o].astype(np.int64) << 40 | qf[o], o

    def to_chm13(self, contig, pos):
        """haplotype contig (genbank / chain name) and positions -> (chm13 name index, position, block) ; -1 = none."""
        hit = np.flatnonzero(self.tnames == contig)
        out = np.full(len(pos), -1, np.int64)
        if not len(hit):
            return out, out.copy(), out.copy()
        j = np.searchsorted(self.t_key, hit[0].astype(np.int64) << 40 | pos, side="right") - 1
        b = self.t_o[np.clip(j, 0, None)]
        ok = (j >= 0) & (self.ti[b] == hit[0]) & (pos >= self.ts[b]) & (pos < self.ts[b] + self.size[b])
        off = pos - self.ts[b]
        q = np.where(self.rev[b], self.qf[b] + self.size[b] - 1 - off, self.qf[b] + off)
        return np.where(ok, self.qi[b], -1), np.where(ok, q, -1), np.where(ok, b, -1)

    def from_chm13(self, qname_idx, pos):
        """CHM13 (name index into self.qnames, position) -> (haplotype name index, position, strand, chain); -1 = none.
        Among the blocks covering a position, the one of the best-scoring chain."""
        n = len(pos)
        best = np.full(n, -1, np.int64)
        bsc = np.full(n, -1, np.int64)
        j0 = np.searchsorted(self.q_key, qname_idx.astype(np.int64) << 40 | pos, side="right") - 1
        for d in range(KNEI):
            j = j0 - d
            b = self.q_o[np.clip(j, 0, None)]
            ok = (j >= 0) & (qname_idx >= 0) & (self.qi[b] == qname_idx) & (pos >= self.qf[b]) & \
                (pos < self.qf[b] + self.size[b]) & (self.score[b] > bsc)
            best[ok], bsc[ok] = b[ok], self.score[b][ok]
        b = np.clip(best, 0, None)
        off = pos - self.qf[b]
        t = np.where(self.rev[b], self.ts[b] + self.size[b] - 1 - off, self.ts[b] + off)
        ok = best >= 0
        return np.where(ok, self.ti[b], -1), np.where(ok, t, -1), np.where(ok, np.where(self.rev[b], -1, 1), 0), \
            np.where(ok, self.cid[b], -1)


def lift(hap):
    """CHM13 coordinates of the first and last base of the normal bins of one haplotype (rows of G['nb'])."""
    nb = G["nb"]
    ix = np.flatnonzero((nb.hap == hap).to_numpy())
    ch = Chain(hap)
    q = {k: np.full(len(ix), -1, np.int64) for k in ("c1", "p1", "b1", "c2", "p2", "b2")}
    names = np.array([""] * len(ix), object)
    contig = nb.contig.to_numpy()[ix]
    st, en = nb.start.to_numpy(np.int64)[ix], nb.end.to_numpy(np.int64)[ix]
    for cg in np.unique(contig):
        m = contig == cg
        c1, p1, b1 = ch.to_chm13(cg.split("#")[-1], st[m])
        c2, p2, b2 = ch.to_chm13(cg.split("#")[-1], en[m] - 1)
        q["c1"][m], q["p1"][m], q["b1"][m], q["c2"][m], q["p2"][m], q["b2"][m] = c1, p1, b1, c2, p2, b2
    ok = (q["c1"] >= 0) & (q["c1"] == q["c2"]) & (ch.cid[np.clip(q["b1"], 0, None)] == ch.cid[np.clip(q["b2"], 0, None)]) & \
        (np.abs(np.abs(q["p2"] - q["p1"]) - (C.BIN - 1)) <= C.NORMAL_MAX_SHIFT)
    names[ok] = ch.qnames[q["c1"][ok]]
    return hap, ix, names, np.where(ok, np.minimum(q["p1"], q["p2"]), -1), np.where(ok, np.maximum(q["p1"], q["p2"]), -1)


def gather(hap):
    """k, n of every normal bin in haplotype `hap` (through CHM13)."""
    out = OUT / "hap" / f"{hap}.npz"
    if out.exists():
        return hap, -1.0, 0.0
    import pyBigWig
    t0 = time.time()
    chrom, lo, hi = G["chrom"], G["lo"], G["hi"]
    ch = Chain(hap)
    code = pd.Series(np.arange(len(ch.qnames)), index=ch.qnames)
    qi = pd.Series(chrom).map(code).fillna(-1).astype(np.int64).to_numpy()
    t1, s1, d1, c1 = ch.from_chm13(qi, lo)
    t2, s2, d2, c2 = ch.from_chm13(qi, hi)
    ok = (t1 >= 0) & (t1 == t2) & (d1 == d2) & (c1 == c2) & (np.abs(np.abs(s2 - s1) - (C.BIN - 1)) <= C.NORMAL_MAX_SHIFT)
    start = (np.minimum(s1, s2) + np.maximum(s1, s2) + 1) // 2 - C.BIN // 2
    N = len(lo)
    k, n = np.zeros(N, np.uint32), np.zeros(N, np.uint32)
    bw = {t: pyBigWig.open(str(C.DX / "tracks" / hap / f"{t}.bw")) for t in ("k", "n")}
    full = {c.split("#")[-1]: c for c in bw["k"].chroms()}
    reg = G["region_code"]
    ix = np.flatnonzero(ok)
    # runs of bins of one region on one contig whose windows are < 20 kb apart are read in one piece
    o = ix[np.lexsort((start[ix], t1[ix], reg[ix]))]
    cut = np.flatnonzero(np.r_[True, (reg[o][1:] != reg[o][:-1]) | (t1[o][1:] != t1[o][:-1]) |
                               (np.diff(start[o]) > 20_000), True])
    for a, e in zip(cut[:-1], cut[1:]):
        r = o[a:e]
        name = full.get(ch.tnames[t1[r[0]]])
        if name is None:
            ok[r] = False
            continue
        L = bw["k"].chroms(name)
        s0, e0 = max(int(start[r].min()), 0), min(int(start[r].max()) + C.BIN, L)
        if e0 <= s0:
            ok[r] = False
            continue
        inside = (start[r] >= s0) & (start[r] + C.BIN <= e0)
        ok[r[~inside]] = False
        r = r[inside]
        for t, dst in (("k", k), ("n", n)):
            v = np.nan_to_num(bw[t].values(name, s0, e0, numpy=True)).astype(np.int64)
            cs = np.r_[0, np.cumsum(v)]
            dst[r] = cs[start[r] - s0 + C.BIN] - cs[start[r] - s0]
    k[~ok], n[~ok] = 0, 0
    np.savez(str(out) + ".part.npz", k=k, n=n, ok=ok)
    os.replace(str(out) + ".part.npz", out)
    return hap, float(ok.mean()), time.time() - t0


def main():
    (OUT / "hap").mkdir(parents=True, exist_ok=True)
    nb = pd.read_parquet(C.BENCH / C.SUBSET_IN / "normal.parquet", columns=["region", "individual", "hap", "contig", "start", "end", "k", "n"])
    G["nb"] = nb
    haps = sorted(p.name for p in (C.DX / "tracks").iterdir() if p.is_dir() and p.name.split(".")[0] not in C.EXCLUDE_PEOPLE
                  and (C.DX / "genomes" / p.name / "to_chm13.chain.gz").exists())
    people = sorted({h.split(".")[0] for h in haps})
    print(f"{len(nb):,} normal bins of {nb.region.nunique():,} regions; pooling over {len(haps)} haplotypes of {len(people)} people",
          flush=True)
    assert set(nb.hap.unique()) <= set(haps)
    N = len(nb)
    chrom, lo, hi = np.array([""] * N, object), np.full(N, -1, np.int64), np.full(N, -1, np.int64)
    with Pool(C.WORKERS) as p:
        for hap, ix, names, a, b in p.imap_unordered(lift, sorted(nb.hap.unique())):
            chrom[ix], lo[ix], hi[ix] = names, a, b
    print(f"bins lifted to CHM13: {(lo >= 0).mean():.1%}", flush=True)
    pd.DataFrame(dict(chrom=chrom, pos=lo, end=hi)).to_parquet(OUT / "chm13.parquet", index=False)
    G["chrom"], G["lo"], G["hi"] = chrom, lo, hi
    G["region_code"] = pd.factorize(nb.region)[0]
    with Pool(C.WORKERS) as p:
        for r in p.imap_unordered(gather, haps):
            print(*r, flush=True)
    # ---- per person
    K, Nn = np.zeros((len(people), N), np.float32), np.zeros((len(people), N), np.float32)
    HP = np.zeros((len(people), N), np.uint8)
    own_k, own_n = np.zeros(N, np.int64), np.zeros(N, np.int64)
    for hap in haps:
        z = np.load(OUT / "hap" / f"{hap}.npz")
        good = z["ok"] & (z["n"] / C.BIN >= C.NORMAL_MIN_DEPTH)
        pi = people.index(hap.split(".")[0])
        K[pi] += np.where(good, z["k"], 0)
        Nn[pi] += np.where(good, z["n"], 0)
        HP[pi] += good
        m = (nb.hap == hap).to_numpy()
        own_k[m], own_n[m] = z["k"][m], z["n"][m]
    np.savez(OUT / "people.npz", people=np.array(people), k=K, n=Nn, haps=HP)
    same = (own_k == nb.k.to_numpy()) & (own_n == nb.n.to_numpy())
    print(f"own haplotype through the chain: counts equal to iter4's for {same.mean():.2%} of the bins "
          f"(lifted: {same[lo >= 0].mean():.2%})")
    npeople = (Nn > 0).sum(0)
    print("people per normal bin:", pd.Series(npeople).describe().round(1).to_dict())
    print("fibres per normal bin: own haplotype", round(float(np.median(nb.n / C.BIN)), 1), "pooled",
          round(float(np.median(Nn.sum(0) / C.BIN)), 1))


if __name__ == "__main__":
    main()
