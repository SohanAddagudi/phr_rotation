"""Step 15: map every haplotype's regions to the representative library; cross-haplotype segment correspondences.

Per haplotype, every region +- LIB_FLANK is mapped to the library (step 14; minimap2 LIB_ALN = asm10 -c --eqx
-N 50 -p 0.5). The alignments serve twice:
  - allelic segment links (here): a hit to a library region of the SAME locus (synteny, step 14) with identity
    >= ALLELIC_MIN_ID projects the query's segments onto the representative's segments; each query segment is
    linked to the representative segment it overlaps most if that overlap is >= ALLELIC_MIN_FRAC of the shorter
    one. This makes the same place in every genome one node in the family graph (step 20), whatever the copy
    number or segment boundaries in each assembly.
  - leakage (step 21): every near-identical relation between this haplotype's sequence and any locus.
Outputs ($DATA/v2/library/): <hap>.paf.gz, <hap>.allelic.parquet (seg, rep_seg, overlap, identity)
Usage: python 15_libmap.py <individual> [threads]
"""
import importlib
import subprocess
import sys

import numpy as np
import pandas as pd
import py2bit

import dx2
import fastaln as F

dx2.use_hw()
import genomes as G  # noqa: E402

S12 = importlib.import_module("12_selfaln")


def project(rec, qb, tb, q_off, t_off):
    """Overlaps (query segment index, target segment index, bp) of one record. qb / tb: segment boundaries in
    region coordinates; q_off / t_off: region start within the mapped sequence (flank)."""
    R = F.record_runs(rec.cg)
    qbs = qb + q_off
    inner = qbs[(qbs > rec.qs) & (qbs < rec.qe)]
    u = (inner - rec.qs) if rec.strand == "+" else (rec.qe - inner)
    pts = np.unique(np.concatenate([[0, rec.qe - rec.qs], u]))
    T, _, _ = F.at(R, pts)
    mid = (pts[:-1] + pts[1:]) / 2
    qpos = (rec.qs + mid if rec.strand == "+" else rec.qe - mid) - q_off
    sq = np.searchsorted(qb, qpos, side="right") - 1
    t_lo, t_hi = rec.ts + T[:-1] - t_off, rec.ts + T[1:] - t_off
    out = []
    for k in range(len(sq)):
        if not 0 <= sq[k] < len(qb) - 1:
            continue
        lo, hi = max(t_lo[k], 0), min(t_hi[k], tb[-1])
        if hi <= lo:
            continue
        j0, j1 = np.searchsorted(tb, lo, side="right") - 1, np.searchsorted(tb, hi - 1, side="right") - 1
        for j in range(max(j0, 0), min(j1, len(tb) - 2) + 1):
            ov = min(hi, tb[j + 1]) - max(lo, tb[j])
            if ov > 0:
                out.append((int(sq[k]), int(j), int(ov)))
    return out


def run_hap(ind, hid, reg_h, loci, lib, segs, threads):
    libdir = dx2.DATA / "library"
    paf = libdir / f"{hid}.paf.gz"
    h = G.Hap(hid)
    sizes = h.sizes()
    q_off = {}
    if not paf.exists():
        tb = py2bit.open(str(h.twobit))
        fa = dx2.TMP / f"libmap_{hid}.fa"
        with open(fa, "w") as f:
            for r in reg_h.itertuples():
                s0, e0 = max(0, r.start - dx2.LIB_FLANK), min(sizes[r.contig], r.end + dx2.LIB_FLANK)
                f.write(f">{hid}|{r.region_id}\n{tb.sequence(r.contig, int(s0), int(e0)).upper()}\n")
        subprocess.run(f"minimap2 {' '.join(dx2.LIB_ALN)} -t {threads} {libdir / 'library.mmi'} {fa} "
                       f"2> {paf}.log | gzip -1 > {paf}.part && mv {paf}.part {paf}", shell=True, check=True)
        fa.unlink()
    for r in reg_h.itertuples():
        q_off[f"{hid}|{r.region_id}"] = r.start - max(0, r.start - dx2.LIB_FLANK)
    rec = S12.read_paf(paf)
    rec["identity"] = [F.identity(c) for c in rec.cg]
    locus = loci.set_index(loci.hap + "|" + loci.region_id).locus
    t_off = lib.set_index("lib_id").flank_left
    lib_locus = lib.set_index("lib_id").locus
    same = rec.qname.map(locus).values == rec.tname.map(lib_locus).values
    al = rec[same & (rec.identity >= dx2.ALLELIC_MIN_ID)]
    bounds = {k: np.r_[g.start.values, g.end.values[-1]] for k, g in segs.groupby(segs.hap + "|" + segs.region_id)}
    rows = []
    for r in al.itertuples():
        qb, tbn = bounds.get(r.qname), bounds.get(r.tname)
        if qb is None or tbn is None:
            continue
        for iq, jt, ov in project(r, qb, tbn, q_off[r.qname], t_off[r.tname]):
            rows.append((r.qname, iq, r.tname, jt, ov, r.identity))
    e = pd.DataFrame(rows, columns=["qreg", "iq", "treg", "jt", "overlap", "identity"])
    e = e.groupby(["qreg", "iq", "treg", "jt"]).agg(overlap=("overlap", "sum"), identity=("identity", "max")).reset_index()
    e = e.sort_values("overlap", ascending=False).drop_duplicates(["qreg", "iq"])
    lq = e.apply(lambda x: bounds[x.qreg][x.iq + 1] - bounds[x.qreg][x.iq], axis=1) if len(e) else pd.Series(dtype=int)
    lt = e.apply(lambda x: bounds[x.treg][x.jt + 1] - bounds[x.treg][x.jt], axis=1) if len(e) else pd.Series(dtype=int)
    e = e[e.overlap >= dx2.ALLELIC_MIN_FRAC * np.minimum(lq, lt)]
    e["seg"] = e.qreg + "|" + e.iq.astype(str)
    e["rep_seg"] = e.treg + "|" + e.jt.astype(str)
    e[["seg", "rep_seg", "overlap", "identity"]].to_parquet(libdir / f"{hid}.allelic.parquet", index=False)
    nseg = (segs.hap == hid).sum()
    print(f"{hid}: {len(rec)} library hits ({int(same.sum())} same locus); {len(e)} of {nseg} segments linked to "
          f"their locus representative ({len(e) / max(nseg, 1):.1%})", flush=True)


def run(ind, threads):
    libdir = dx2.DATA / "library"
    if all((libdir / f"{h}.allelic.parquet").exists() for h in dx2.haps(ind)):
        print(ind, "exists")
        return
    reg = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t")
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    lib = pd.read_csv(libdir / "library.tsv", sep="\t")
    rep_haps = set(lib.hap)
    segs = pd.concat([pd.read_parquet(dx2.DATA / "regions" / p / "segments.parquet", columns=["hap", "region_id", "k",
                                                                                              "start", "end"])
                      for p in dx2.PEOPLE if any(h in rep_haps for h in dx2.haps(p)) or p == ind], ignore_index=True)
    segs = segs.sort_values(["hap", "region_id", "k"])
    for hid in dx2.haps(ind):
        run_hap(ind, hid, reg[reg.hap == hid], loci, lib, segs, threads)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else dx2.THREADS)
