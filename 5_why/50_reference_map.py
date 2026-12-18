"""Step 50 (env dx2: minimap2, samtools; CPU, ~1 h with 54 threads): where is every copy in the genome AlphaGenome was
trained on?

AlphaGenome was trained on one human genome, the reference GRCh38 (hg38), and one mouse genome. The benchmark gives
it each person's own assembled sequence. This step places every 128 bp bin that the analysis uses on hg38 and says
whether the reference holds that sequence at that place, only somewhere else, or not at all.

Copies placed (one row = one 128 bp bin of one haplotype):
    the sample of step 40 (PHR, SD and unique bins), and
    both copies of every row of the pooled units (the benchmark's copy differences).
For each copy:
  1. expected place: 1 kb windows every 20 kb within 600 kb of the copy are aligned to hg38 (asm5, no secondary
     alignments); windows with a unique alignment (MAPQ >= 30, >= 800 bp) are anchors (isolated anchors that no
     neighbour agrees with are dropped). A copy is "at the same place" on hg38 if it lies between the hg38
     positions of its nearest anchor on either side (10 kb slack); with an anchor on one side only (a chromosome
     end) from that anchor outwards, up to twice the copy's distance from it plus 100 kb. So the place is fixed by
     unique sequence next to the copy, never by the copy itself.
  2. the copy: the bin and 1,024 bp on each side (2,176 bp) aligned to hg38 with secondary alignments kept
     (asm20, -N 100 -p 0.3, base-level CIGAR). A hit "covers the bin" if >= 100 of the bin's 128 bp are aligned.
     in place   a covering hit inside that interval (of several about equally good ones, the nearest to the
                position interpolated from the anchors)
     elsewhere  no such hit, but a covering hit somewhere else on hg38
     absent     no covering hit
     no anchor        no unique anchor within reach: the place cannot be fixed (left out)
     flanks disagree  the anchors on the two sides lie on different hg38 chromosomes or much further apart than in the
                      person: the haplotype is rearranged against hg38 around the copy (kept as a class of its own)
     Per copy: differing bases (mismatches + inserted + deleted + unaligned) in the bin and within 512 bp of it
     against the in-place hit and against the best hit anywhere, and the number of hg38 places that hold the bin's
     1.2 kb at >= 95% / >= 99% identity.
hg38 here is chr1 - chr22, chrX, chrY of the UCSC assembly: alternate, random and unplaced contigs are left out
(they are not in the model's training intervals, and alternate contigs would make unique sequence look repeated).

  python 50_reference_map.py copies            the table of copies
  python 50_reference_map.py anchors [threads] anchors
  python 50_reference_map.py map [threads]     the copies themselves
  python 50_reference_map.py place             expected place + class per copy
Outputs ($DATA/refgenome/): copies.parquet, anchors.parquet, hits.parquet, copies_ref.parquet (the result)
"""
import os
import re
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

OUT = C.DATA / "refgenome"
HG38_ALL = C.P.HG38_FA                    # UCSC hg38, every contig
HG38 = OUT / "hg38.primary.fa"
PRIMARY = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
FLANK = 1024                              # the aligned window: the bin and 1,024 bp on each side
WIN = 128 + 2 * FLANK
W4 = 512                                  # "local" = within 512 bp of the bin (the dataset's div_w4 window)
GRID, REACH, ALEN = 20_000, 600_000, 1_000
COVER = 100
CIG = re.compile(r"(\d+)([=XIDMNSH])")


def seq_api():
    from lib import subset as dev
    return dev


def copies():
    OUT.mkdir(parents=True, exist_ok=True)
    S = pd.read_parquet(C.DATA / "latent" / "region_copies.parquet", columns=["hap", "contig", "start"])
    S["src_sample"] = True
    ur = pd.read_parquet(C.DATA / "unit_rows.parquet", columns=["irow"])
    b = pd.read_parquet(C.SUB6 / "bins.parquet", columns=["hap_a", "hap_b", "a_contig", "a_start", "b_contig", "b_start"])
    b = b.iloc[ur.irow.to_numpy()]
    U = pd.concat([pd.DataFrame(dict(hap=b[f"hap_{s}"].astype(str).to_numpy(), contig=b[f"{s}_contig"].astype(str).to_numpy(),
                                     start=b[f"{s}_start"].to_numpy())) for s in "ab"], ignore_index=True)
    U["src_unit"] = True
    A = pd.concat([S, U], ignore_index=True)
    A = A.groupby(["hap", "contig", "start"], as_index=False).agg(src_sample=("src_sample", "max"), src_unit=("src_unit", "max"))
    A[["src_sample", "src_unit"]] = A[["src_sample", "src_unit"]].fillna(False).astype(bool)
    A.insert(0, "copy", np.arange(len(A)))
    A.to_parquet(OUT / "copies.parquet", index=False)
    I.log(f"copies: {len(A):,} ({int(A.src_sample.sum()):,} of the sample, {int(A.src_unit.sum()):,} of the pooled units); "
          f"haplotypes {A.hap.nunique()}, contigs {A.groupby('hap').contig.nunique().sum()}")


def primary_fasta():
    if not HG38.exists():
        subprocess.run(f"samtools faidx {HG38_ALL} {' '.join(PRIMARY)} > {HG38}.tmp && mv {HG38}.tmp {HG38} && samtools faidx {HG38}",
                       shell=True, check=True)
    return HG38


def anchors(threads=54):
    dev = seq_api()
    A = pd.read_parquet(OUT / "copies.parquet")
    fa, n = OUT / "anchor_windows.fa", 0
    with open(fa, "w") as fh:
        for (hap, contig), q in A.groupby(["hap", "contig"], sort=False):
            g = np.unique(q.start.to_numpy() // GRID)
            grid = np.unique((g[:, None] + np.arange(-REACH // GRID, REACH // GRID + 1)[None]).ravel())
            size = dev._twobit(hap).chroms(contig)
            grid = grid[(grid >= 0) & (grid * GRID + ALEN <= size)]
            for p in grid * GRID:
                s = dev.sequence(hap, contig, int(p), int(p) + ALEN)
                if s.count("N") == 0:
                    fh.write(f">{hap}|{contig}|{p}\n{s}\n")
                    n += 1
    I.log(f"anchor windows: {n:,}")
    paf = OUT / "anchors.paf"
    subprocess.run(f"minimap2 -x asm5 --secondary=no -t {threads} {primary_fasta()} {fa} 2> {OUT}/anchors.minimap2.log | cut -f 1-12 > {paf}",
                   shell=True, check=True)
    P = pd.read_csv(paf, sep="\t", header=None, names=["q", "qlen", "qs", "qe", "strand", "t", "tlen", "ts", "te", "nm", "al", "mapq"])
    I.log(f"anchor alignments: {len(P):,}; MAPQ >= 30 and >= 800 bp: {int(((P.mapq >= 30) & (P.qe - P.qs >= 800)).sum()):,}")
    P = P[(P.mapq >= 30) & (P.qe - P.qs >= 800)].drop_duplicates("q", keep=False)
    k = P.q.str.split("|", expand=True)
    sgn = np.where(P.strand == "+", 1, -1)
    # hg38 position of the window's first base, extrapolated to the window start
    t0 = np.where(sgn > 0, P.ts - P.qs, P.te + P.qs)
    R = pd.DataFrame(dict(hap=k[0].to_numpy(), contig=k[1].to_numpy(), q=k[2].astype(np.int64).to_numpy(), t_chrom=P.t.to_numpy(), t=t0, sgn=sgn))
    R.to_parquet(OUT / "anchors.parquet", index=False)
    os.remove(fa)
    I.log(f"anchors kept: {len(R):,} of {n:,} windows ({len(R) / n:.1%})")


def walk(cg, q0, t0, lo, hi):
    """Counts inside the query interval [lo, hi) of one alignment (coordinates of the aligned strand).
    Returns eq, x, ins, del, target position of the first and of the last aligned base of the interval (-1 if none)."""
    q, t = q0, t0
    eq = x = ins = dl = 0
    tf = tl = -1
    for m in CIG.finditer(cg):
        n, op = int(m.group(1)), m.group(2)
        if op in "=XM":
            a, b = max(q, lo), min(q + n, hi)
            if b > a:
                if op == "X":
                    x += b - a
                else:
                    eq += b - a
                if tf < 0:
                    tf = t + (a - q)
                tl = t + (b - 1 - q)
            q += n
            t += n
        elif op == "I":
            a, b = max(q, lo), min(q + n, hi)
            ins += max(b - a, 0)
            q += n
        elif op in "DN":
            if lo < q < hi:
                dl += n
            t += n
        if q >= hi:
            break
    return eq, x, ins, dl, tf, tl


def parse(lines):
    out = []
    for ln in lines:
        f = ln.rstrip("\n").split("\t")
        qlen, qs, qe, strand, ts = int(f[1]), int(f[2]), int(f[3]), f[4], int(f[7])
        cg = tp = None
        for tag in f[12:]:
            if tag.startswith("cg:Z:"):
                cg = tag[5:]
            elif tag.startswith("tp:A:"):
                tp = tag[5:]
        q0 = qs if strand == "+" else qlen - qe
        iv = lambda a, b: (a, b) if strand == "+" else (qlen - b, qlen - a)  # noqa: E731
        be, bx, bi, bd, tf, tl = walk(cg, q0, ts, *iv(FLANK, FLANK + 128))
        we, wx, wi, wd, _, _ = walk(cg, q0, ts, *iv(FLANK - W4, FLANK + 128 + W4))
        out.append((int(f[0]), f[5], strand, int(f[11]), tp == "P", int(f[9]), int(f[10]), qe - qs, be, bx, bi, bd, tf, tl, we, wx, wi, wd,
                    qs, qe, ts, int(f[8])))
    return out


HCOLS = ["copy", "t_chrom", "strand", "mapq", "primary", "nmatch", "alen", "qspan", "bin_eq", "bin_x", "bin_ins", "bin_del", "t_lo", "t_hi",
         "w_eq", "w_x", "w_ins", "w_del", "qs", "qe", "t_first", "t_last"]


def map_copies(threads=54):
    dev = seq_api()
    A = pd.read_parquet(OUT / "copies.parquet")
    fa = OUT / "copy_windows.fa"
    with open(fa, "w") as fh:
        for r in A.itertuples():
            fh.write(f">{r.copy}\n{dev.sequence(r.hap, r.contig, int(r.start) - FLANK, int(r.start) + 128 + FLANK)}\n")
    I.log(f"windows written: {len(A):,}")
    paf = OUT / "copies.paf"
    subprocess.run(f"minimap2 -cx asm20 --eqx --secondary=yes -N 100 -p 0.3 -t {threads} {primary_fasta()} {fa} 2> {OUT}/copies.minimap2.log > {paf}",
                   shell=True, check=True)
    I.log("aligned; reading the alignments")
    rows, buf, jobs = [], [], []
    with Pool(min(threads, 48)) as pool, open(paf) as fh:
        for ln in fh:
            buf.append(ln)
            if len(buf) == 20_000:
                jobs.append(pool.apply_async(parse, (buf,)))
                buf = []
        if buf:
            jobs.append(pool.apply_async(parse, (buf,)))
        for j in jobs:
            rows += j.get()
    H = pd.DataFrame(rows, columns=HCOLS)
    H.to_parquet(OUT / "hits.parquet", index=False)
    os.remove(fa)
    os.remove(paf)
    I.log(f"hits: {len(H):,} for {H['copy'].nunique():,} of {len(A):,} copies")


def clean_anchors(R):
    """Drop isolated anchors: an anchor is kept if a neighbouring anchor of its contig lies on the same hg38 chromosome
    on nearly the same diagonal (within 1 Mb)."""
    R = R.sort_values(["hap", "contig", "q"]).reset_index(drop=True)
    diag = (R.t - R.sgn * R.q).to_numpy(float)
    key = (R.hap + "|" + R.contig + "|" + R.t_chrom).to_numpy()
    ok = np.zeros(len(R), bool)
    for sh in (1, -1):
        same = key == np.roll(key, sh)
        near = np.abs(diag - np.roll(diag, sh)) <= 1_000_000
        # an inversion flips the diagonal: also accept a neighbour whose position is close
        close = np.abs(R.t.to_numpy(float) - np.roll(R.t.to_numpy(float), sh)) <= 1_000_000
        v = same & (near | close)
        v[0 if sh == 1 else -1] = False
        ok |= v
    return R[ok].reset_index(drop=True)


def expected(A, R):
    """Where on hg38 a copy has to be to count as "at the same place": the interval between the hg38 positions of the
    nearest unique anchors on either side of it (10 kb slack). With an anchor on one side only (a chromosome end, or
    no unique sequence within reach on the other side): from that anchor outwards, up to twice the copy's distance
    from the anchor plus 100 kb. Also the interpolated position (for the offset that is reported)."""
    n = len(A)
    chrom = np.full(n, "", object)
    lo, hi, pos, dist = (np.full(n, np.nan) for _ in range(4))
    sides = np.zeros(n, int)
    Rg = {k: v for k, v in R.groupby(["hap", "contig"], sort=False)}
    for key, q in A.groupby(["hap", "contig"], sort=False):
        if key not in Rg:
            continue
        r = Rg[key]
        aq, at, asg, ac = r.q.to_numpy(), r.t.to_numpy(float), r.sgn.to_numpy(), r.t_chrom.to_numpy(object)
        ix, st = q.index.to_numpy(), q.start.to_numpy()
        j = np.searchsorted(aq, st, side="right")
        L, Rr = np.clip(j - 1, 0, len(aq) - 1), np.clip(j, 0, len(aq) - 1)
        hasL = (j >= 1) & (st - aq[L] <= REACH + GRID)
        hasR = (j < len(aq)) & (aq[Rr] - st <= REACH + GRID)
        dL, dR = np.where(hasL, st - aq[L], np.inf), np.where(hasR, aq[Rr] - st, np.inf)
        span_q, span_t = aq[Rr] - aq[L], np.abs(at[Rr] - at[L])
        both = hasL & hasR & (ac[L] == ac[Rr]) & (span_t <= 2 * span_q + 1_000_000)
        one = hasL ^ hasR                                                      # anchors on both sides that disagree: the place is not fixed
        useL = dL <= dR                                                        # the nearer anchor, when only one is used
        an = np.where(useL, L, Rr)
        d1 = np.minimum(dL, dR)
        out = np.where(useL, 1, -1) * asg[an]                                  # direction on hg38 away from the anchor towards the copy
        reach1 = 2 * d1 + 100_000
        c = np.where(both, ac[L], np.where(one, ac[an], ""))
        lo_b, hi_b = np.minimum(at[L], at[Rr]) - 10_000, np.maximum(at[L], at[Rr]) + 10_000
        lo_1 = np.where(out > 0, at[an] - 10_000, at[an] - reach1)
        hi_1 = np.where(out > 0, at[an] + reach1, at[an] + 10_000)
        chrom[ix] = c
        lo[ix], hi[ix] = np.where(both, lo_b, np.where(one, lo_1, np.nan)), np.where(both, hi_b, np.where(one, hi_1, np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(span_q > 0, (st - aq[L]) / np.maximum(span_q, 1), 0.0)
            p_b = at[L] + frac * (at[Rr] - at[L])
        p_1 = at[an] + asg[an] * (st - aq[an])
        pos[ix] = np.where(both, p_b, np.where(one, p_1, np.nan))
        dist[ix] = np.where(both | one, d1, np.nan)
        sides[ix] = np.where(both, 2, np.where(one, 1, np.where(hasL & hasR, -1, 0)))
    return chrom, lo, hi, pos, dist, sides


def place():
    A = pd.read_parquet(OUT / "copies.parquet")
    R = pd.read_parquet(OUT / "anchors.parquet")
    H = pd.read_parquet(OUT / "hits.parquet")
    n0 = len(R)
    R = clean_anchors(R)
    I.log(f"anchors: {len(R):,} of {n0:,} kept (isolated ones dropped)")
    A["exp_chrom"], A["acc_lo"], A["acc_hi"], A["exp_pos"], A["anchor_dist"], A["anchor_sides"] = expected(A, R)
    H = H.merge(A[["copy", "exp_chrom", "exp_pos", "acc_lo", "acc_hi"]], on="copy")
    H["cover"] = (H.bin_eq + H.bin_x) >= COVER
    wlen = 128 + 2 * W4
    H["w_ident"] = H.w_eq / wlen
    H["w_diff"] = H.w_x + H.w_ins + H.w_del + np.clip(wlen - H.w_eq - H.w_x - H.w_ins, 0, None)
    H["bin_diff"] = H.bin_x + H.bin_ins + H.bin_del + np.clip(128 - H.bin_eq - H.bin_x - H.bin_ins, 0, None)
    H["off"] = np.where(H.t_chrom == H.exp_chrom, (H.t_lo - H.exp_pos).abs(), np.inf)
    H["inplace"] = H.cover & (H.t_chrom == H.exp_chrom) & (H.t_lo >= H.acc_lo) & (H.t_lo <= H.acc_hi)
    H["c95"], H["c99"] = H.cover & (H.w_ident >= .95), H.cover & (H.w_ident >= .99)
    Hc = H[H.cover]
    A = A.merge(Hc.groupby("copy").agg(n_cover=("cover", "sum"), n_cov95=("c95", "sum"), n_cov99=("c99", "sum")).reset_index(), on="copy", how="left")
    best = Hc.sort_values(["copy", "w_eq"], ascending=[True, False]).drop_duplicates("copy")
    A = A.merge(best[["copy", "t_chrom", "t_lo", "w_ident", "w_diff", "bin_diff", "inplace"]].rename(
        columns=dict(t_chrom="best_chrom", t_lo="best_pos", w_ident="best_w_ident", w_diff="best_w_diff", bin_diff="best_bin_diff", inplace="best_is_inplace")),
        on="copy", how="left")
    # the in-place hit: where several hg38 copies inside the interval align about equally well (within 12 matched bases
    # of the best, ~1% of the 1,152 bp), the one nearest to the position interpolated from the anchors; so two tandem
    # copies of a person go to two hg38 copies if hg38 has two, and to the same one if hg38 has one
    ipH = Hc[Hc.inplace].copy()
    ipH["d"] = (ipH.t_lo - ipH.exp_pos).abs()
    ipH["n_inplace"] = ipH.groupby("copy").d.transform("size")
    ipH = ipH[ipH.w_eq >= ipH.groupby("copy").w_eq.transform("max") - 12]
    ip = ipH.sort_values(["copy", "d"]).drop_duplicates("copy")
    A = A.merge(ip[["copy", "t_chrom", "t_lo", "t_hi", "strand", "w_ident", "w_diff", "bin_diff", "off", "mapq", "primary", "qs", "qe", "t_first", "t_last", "n_inplace"]].rename(
        columns=dict(t_chrom="ref_chrom", t_lo="ref_lo", t_hi="ref_hi", strand="ref_strand", w_ident="ref_w_ident", w_diff="ref_w_diff",
                     bin_diff="ref_bin_diff", off="ref_off", mapq="ref_mapq", primary="ref_primary", qs="ref_qs", qe="ref_qe",
                     t_first="ref_t_first", t_last="ref_t_last")), on="copy", how="left")
    # nearest covering hit on the expected chromosome, in the interval or not (for "elsewhere": is a copy close by?)
    near = Hc[np.isfinite(Hc.off)].groupby("copy").off.min().rename("near_off").reset_index()
    A = A.merge(near, on="copy", how="left")
    for c in ("n_cover", "n_cov95", "n_cov99"):
        A[c] = A[c].fillna(0).astype(int)
    A["status"] = np.where(A.exp_chrom == "", np.where(A.anchor_sides == -1, "flanks disagree", "no anchor"),
                           np.where(A.ref_chrom.notna(), "in place", np.where(A.n_cover > 0, "elsewhere", "absent")))
    A.to_parquet(OUT / "copies_ref.parquet", index=False)
    I.log("status of all copies: " + str(A.status.value_counts().to_dict()))
    I.log("sample copies: " + str(A[A.src_sample].status.value_counts().to_dict()))


if __name__ == "__main__":
    mode = sys.argv[1]
    th = int(sys.argv[2]) if len(sys.argv) > 2 else 54
    {"copies": copies, "anchors": lambda: anchors(th), "map": lambda: map_copies(th), "place": place}[mode]()
