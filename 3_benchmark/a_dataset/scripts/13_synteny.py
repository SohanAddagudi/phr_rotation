"""Step 13: synteny anchors of every region (P1: link the same locus across people by its unique flanks).

Copies of a family are 95-99% identical, so a copy's own sequence cannot say which locus it is. Its flanks can:
  - left / right flank: the nearest stretch of >= FLANK_MIN_ALN bp outside every region of the haplotype on each side
    (up to FLANK bp of it, the part closest to the region, searched within 500 kb);
  - each flank is mapped to CHM13 (minimap2 asm20); a flank anchors if its best hit is unique (MAPQ >= 30),
    >= FLANK_MIN_ALN bp aligned at >= FLANK_MIN_ID;
  - anchor point = the CHM13 position of the flank end that faces the region.
Locus interval on CHM13:
  both     both flanks anchor on one CHM13 chromosome, same strand, in the right order, <= SPAN_MAX_FACTOR x length +
           SPAN_MAX_ADD apart: the interval between the anchors (an insertion absent from CHM13 gives a short interval at
           its insertion point, so person-specific duplications get a locus too);
  one      one flank anchors: anchor point extended by the region length on the side the strand implies;
  sequence no flank anchors: fall back to the region's own best CHM13 hit (flagged).
For the check against the v1 locus definition, every region's own sequence is mapped too (best primary hit,
>= min(5 kb, half the region) at >= 95%; up to 50 secondary hits kept, as v1 used them for its families).
Output: $DATA/v2/synteny/<ind>.tsv (one row per region)
Usage: python 13_synteny.py <individual> [threads]
"""
import gzip
import subprocess
import sys

import numpy as np
import pandas as pd
import py2bit

import dx2

dx2.use_hw()
import genomes as G  # noqa: E402

IDX = dx2.TMP / "chm13_index" / "hs1.mmi"            # minimap2 asm20 index of CHM13 (v1 / homologous_worse)
SEARCH = 500_000


def free_pieces(reg_h, sizes):
    """Per contig: sorted non-region intervals."""
    out = {}
    for c, g in reg_h.groupby("contig"):
        iv = g.sort_values("start")[["start", "end"]].values
        pieces, cur = [], 0
        for s, e in iv:
            if s > cur:
                pieces.append((cur, s))
            cur = max(cur, e)
        if cur < sizes[c]:
            pieces.append((cur, sizes[c]))
        out[c] = np.array(pieces, np.int64)
    return out


def flanks(reg_h, sizes):
    fp = free_pieces(reg_h, sizes)
    rows = []
    for r in reg_h.itertuples():
        p = fp[r.contig]
        # left: free pieces ending at or before the region start, nearest first
        left = p[(p[:, 1] <= r.start) & (p[:, 1] >= r.start - SEARCH) & (p[:, 1] - p[:, 0] >= dx2.FLANK_MIN_ALN)]
        if len(left):
            s, e = left[-1]
            rows.append((r.region_id, "L", r.contig, max(s, e - dx2.FLANK), e, int(r.start - e)))
        right = p[(p[:, 0] >= r.end) & (p[:, 0] <= r.end + SEARCH) & (p[:, 1] - p[:, 0] >= dx2.FLANK_MIN_ALN)]
        if len(right):
            s, e = right[0]
            rows.append((r.region_id, "R", r.contig, s, min(e, s + dx2.FLANK), int(s - r.end)))
    return pd.DataFrame(rows, columns=["region_id", "side", "contig", "start", "end", "gap"])


def best_hits(paf, min_len, min_id, min_mapq, half_ok=False):
    """Best primary hit per query name (largest aligned length) passing the filters (half_ok: the length
    requirement is min(min_len, half the query))."""
    rows = []
    with gzip.open(paf, "rt") as f:
        for line in f:
            p = line.split("\t")
            tp = next((x[5] for x in p[12:] if x.startswith("tp:A:")), "P")
            if tp != "P":
                continue
            alen, nm, mq = int(p[10]), int(p[9]), int(p[11])
            rows.append((p[0], int(p[1]), int(p[2]), int(p[3]), p[4], p[5], int(p[7]), int(p[8]), nm, alen, mq))
    d = pd.DataFrame(rows, columns=["q", "qlen", "qs", "qe", "strand", "chrom", "ts", "te", "nmatch", "alen", "mapq"])
    d["identity"] = d.nmatch / d.alen
    ml = np.minimum(min_len, d.qlen // 2) if half_ok else min_len
    d = d[(d.alen >= ml) & (d.identity >= min_id) & (d.mapq >= min_mapq)]
    return d.sort_values("alen", ascending=False).drop_duplicates("q").set_index("q")


def mapq(fa, out, threads, extra=""):
    if not out.exists():
        subprocess.run(f"minimap2 -x asm20 -c {extra} -t {threads} {IDX} {fa} 2> {out}.log | gzip -1 > {out}.part "
                       f"&& mv {out}.part {out}", shell=True, check=True)


def run_hap(ind, hid, reg_h, threads):
    h = G.Hap(hid)
    tb = py2bit.open(str(h.twobit))
    sizes = h.sizes()
    fl = flanks(reg_h, sizes)
    work = dx2.DATA / "synteny" / "work"
    work.mkdir(parents=True, exist_ok=True)
    fa_f, fa_r = work / f"{hid}.flanks.fa", work / f"{hid}.regions.fa"
    with open(fa_f, "w") as f:
        for r in fl.itertuples():
            f.write(f">{r.region_id}|{r.side}\n{tb.sequence(r.contig, int(r.start), int(r.end)).upper()}\n")
    with open(fa_r, "w") as f:
        for r in reg_h.itertuples():
            f.write(f">{r.region_id}\n{tb.sequence(r.contig, int(r.start), int(r.end)).upper()}\n")
    pf, pr = work / f"{hid}.flanks.paf.gz", work / f"{hid}.regions.paf.gz"
    mapq(fa_f, pf, threads)
    mapq(fa_r, pr, threads, "-N 50")             # secondary hits kept: the v1 family definition (before/after) uses them
    fh = best_hits(pf, dx2.FLANK_MIN_ALN, dx2.FLANK_MIN_ID, dx2.FLANK_MIN_MAPQ)
    rh = best_hits(pr, 5_000, 0.95, 0, half_ok=True)
    rows = []
    for r in reg_h.itertuples():
        L = int(r.end - r.start)
        anchors = {}
        for side in ("L", "R"):
            k = f"{r.region_id}|{side}"
            if k in fh.index:
                x = fh.loc[k]
                # flank end facing the region: L flank -> its query end, R flank -> its query start
                facing_end = (side == "L") == (x.strand == "+")
                anchors[side] = (x.chrom, int(x.te if facing_end else x.ts), x.strand)
        status, chrom, lo, hi, strand = "none", "", -1, -1, ""
        if "L" in anchors and "R" in anchors:
            (cl, pl, sl), (cr, pr_, sr) = anchors["L"], anchors["R"]
            order_ok = (pr_ >= pl - dx2.ANCHOR_TOL) if sl == "+" else (pr_ <= pl + dx2.ANCHOR_TOL)
            if cl == cr and sl == sr and order_ok and abs(pr_ - pl) <= dx2.SPAN_MAX_FACTOR * L + dx2.SPAN_MAX_ADD:
                status, chrom, lo, hi, strand = "both", cl, min(pl, pr_), max(pl, pr_), sl
            else:
                status = "conflict"
        if status in ("none", "conflict") and len(anchors) >= 1:
            side, (c, p, s) = next(iter(anchors.items()))
            if status == "conflict":
                side, (c, p, s) = ("L", anchors["L"])
            ext_right = (side == "L") == (s == "+")
            status = "one" if status == "none" else "conflict_one"
            chrom, lo, hi, strand = c, (p if ext_right else p - L), (p + L if ext_right else p), s
        sh = rh.loc[r.region_id] if r.region_id in rh.index else None
        if status in ("none",) and sh is not None:
            status, chrom, lo, hi, strand = "sequence", sh.chrom, int(sh.ts), int(sh.te), sh.strand
        rows.append(dict(individual=ind, hap=hid, region_id=r.region_id, cls=r.cls, length=L, status=status,
                         chrom=chrom, lo=lo, hi=hi, strand=strand,
                         seq_chrom=sh.chrom if sh is not None else "", seq_lo=int(sh.ts) if sh is not None else -1,
                         seq_hi=int(sh.te) if sh is not None else -1,
                         seq_identity=float(sh.identity) if sh is not None else np.nan))
    for p in (fa_f, fa_r):
        p.unlink()
    d = pd.DataFrame(rows)
    print(hid, d.status.value_counts().to_dict(), flush=True)
    return d


def run(ind, threads):
    out = dx2.DATA / "synteny" / f"{ind}.tsv"
    if out.exists():
        print(ind, "exists")
        return
    reg = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t")
    pd.concat([run_hap(ind, hid, reg[reg.hap == hid], threads) for hid in dx2.haps(ind)],
              ignore_index=True).to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else dx2.THREADS)
