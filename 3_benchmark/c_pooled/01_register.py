"""Step 1 (env mp_torch, CPU): put every paralog bin of every LCL haplotype on the coordinates of its locus
representative, so the same place of the same copy can be found in every genome.

Dataset 6.0.0 already links each duplicated region to a locus (synteny, step 14) and aligned every haplotype's regions
to the library of locus representatives (step 15: library/<hap>.paf.gz, minimap2 asm10 --eqx, query = region +- 2 kb,
target = representative +- 2 kb). Here, for every confident, unmasked paralog bin (kinds SD, PHR, PHR_SD) of the 25
LCLs, the centre of copy A's bin and the centre of copy B's aligned interval are projected through a same-locus
alignment onto the representative of their own locus.

Identity is asked for where the bin is, not over the whole alignment record: a long record with one large insertion
or deletion fails a whole-record rule although the bin's neighbourhood is aligned base for base (22% of the paralog
rows). Every same-locus record is used, with >= LOCAL_MIN_ID identity (matches / columns) within +- LOCAL_W bp of the
bin centre; where several records register a position, the longest.

Output: $DATA/register/<hap>.parquet: i (row of bins.v6.0.0.parquet), locA, repA, strandA, idA, locB, repB, strandB,
idB (locus ids as integers of "LC%06d"; rep = bp in the representative region's coordinates, -1 = not registered;
id = local identity).
Usage: python 01_register.py
"""
import gzip
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import pool_config as C

sys.path.insert(0, str(C.DX_SCRIPTS))
import fastaln as F  # noqa: E402

OUT = C.DATA / "register"
G = {}


def read_paf(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            cg = next((x[5:] for x in p[12:] if x.startswith("cg:Z:")), "")
            rows.append((p[0], int(p[2]), int(p[3]), p[4], p[5], int(p[7]), int(p[8]), int(p[10]), cg))
    return pd.DataFrame(rows, columns=["qname", "qs", "qe", "strand", "tname", "ts", "te", "alen", "cg"])


def project(recs, q, t_off):
    """Representative coordinate, strand and local identity of query sequence positions q (one region) through its
    same-locus records. A record registers a position if the alignment is >= LOCAL_MIN_ID identical (matches /
    columns, so indels count) within +- LOCAL_W bp of it; among those the longest record wins. -1 = not registered."""
    rep = np.full(len(q), -1, np.int64)
    st = np.zeros(len(q), np.int8)
    idy = np.zeros(len(q), np.float32)
    best = np.zeros(len(q), np.int64)
    for r in recs.itertuples():
        m = np.flatnonzero((q >= r.qs) & (q < r.qe) & (best < r.alen))
        if not len(m):
            continue
        u = q[m] - r.qs if r.strand == "+" else r.qe - 1 - q[m]
        runs = F.record_runs(r.cg)
        T, _, _ = F.at(runs, u)
        qmax = int(runs["Q"][-1]) - 1
        _, M1, C1 = F.at(runs, np.clip(u - C.LOCAL_W, 0, qmax))
        _, M2, C2 = F.at(runs, np.clip(u + C.LOCAL_W, 0, qmax))
        cols = C2 - C1
        loc = (M2 - M1) / np.maximum(cols, 1)
        ok = (cols >= C.LOCAL_MIN_COLS) & (loc >= C.LOCAL_MIN_ID)
        m, T, loc = m[ok], T[ok], loc[ok]
        rep[m] = r.ts + T - t_off[r.tname]
        st[m] = 1 if r.strand == "+" else -1
        idy[m] = loc
        best[m] = r.alen
    return rep, st, idy


def run(hid):
    out = OUT / f"{hid}.parquet"
    if out.exists():
        return hid, -1, -1
    t0 = time.time()
    b, reg, lib = G["b"], G["reg"], G["lib"]
    rows = b[b.hap_a == hid]
    rec = read_paf(C.DX / "library" / f"{hid}.paf.gz")
    r_h = reg[reg.hap == hid].set_index("region_id")
    locus = r_h.locus
    rec["rid"] = rec.qname.str.split("|").str[1]
    rec = rec[rec.rid.map(locus).values == rec.tname.map(lib.locus).values]
    q_off = (r_h.start - np.maximum(0, r_h.start - C.LIB_FLANK)).to_dict()
    t_off = lib.flank_left.to_dict()
    by_r = {k: g for k, g in rec.groupby("rid")}
    res = {}
    for side, col, pos in (("A", "a", rows.a_bin.to_numpy(np.int64) * C.BIN + C.BIN // 2),
                           ("B", "b", (rows.b_lo.to_numpy(np.int64) + rows.b_hi.to_numpy(np.int64)) // 2)):
        rep = np.full(len(rows), -1, np.int64)
        st = np.zeros(len(rows), np.int8)
        idy = np.zeros(len(rows), np.float32)
        rid = rows[col].to_numpy()
        order = np.argsort(rid, kind="stable")
        srt = rid[order]
        cut = np.flatnonzero(np.r_[True, srt[1:] != srt[:-1], True])
        for a, e in zip(cut[:-1], cut[1:]):
            k = srt[a]
            if k not in by_r:
                continue
            ix = order[a:e]
            rep[ix], st[ix], idy[ix] = project(by_r[k], pos[ix] + q_off[k], t_off)
        res[f"loc{side}"] = pd.Series(rid).map(locus).str[2:].astype(np.int64).to_numpy()
        res[f"rep{side}"], res[f"strand{side}"], res[f"id{side}"] = rep, st, idy
    d = pd.DataFrame(dict(i=rows.index.to_numpy(), **res))
    d.to_parquet(str(out) + ".part", index=False)
    (OUT / f"{hid}.parquet.part").rename(out)
    return hid, len(d), float(((d.repA >= 0) & (d.repB >= 0)).mean()), time.time() - t0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(C.BINS, columns=["individual", "hap_a", "a", "b", "a_bin", "b_lo", "b_hi", "kind", "confident",
                                         "masked"])
    b = b[b.kind.isin(C.PARALOG) & b.confident & ~b.masked & ~b.individual.isin(C.EXCLUDE_PEOPLE)]
    G["b"] = b[["hap_a", "a", "b", "a_bin", "b_lo", "b_hi"]]
    G["reg"] = pd.read_csv(C.DS / "regions.tsv", sep="\t", usecols=["hap", "region_id", "start", "locus"])
    G["lib"] = pd.read_csv(C.DX / "library" / "library.tsv", sep="\t").set_index("lib_id")
    haps = sorted(b.hap_a.unique())
    print(f"{len(b):,} confident unmasked paralog bins of {b.individual.nunique()} people, {len(haps)} haplotypes", flush=True)
    with Pool(C.WORKERS) as p:
        for r in p.imap_unordered(run, haps):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
