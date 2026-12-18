"""Step 23: leakage check against genome-wide training data (P1), per linking setting.

Held-out family sequence of fold k: every library position (locus representatives, step 14) within WIN/2 of a segment
whose family is in fold k (the sequence of fold k's test windows), from every genome (segments projected onto their
representative, step 22 --bits).
  genomes   The library is aligned to all of hg38 and CHM13 (minimap2 LIB_ALN, up to 50 hits). Along each alignment,
            every 2 kb genome window (128 bp steps) with >= LEAK_MIN_ALN bases aligned to fold-k held-out sequence at
            >= LEAK_MIN_ID identity is a fold-k exclusion interval. A genome-wide training window that overlaps
            fold-k exclusion intervals by >= LEAK_MIN_ALN must be dropped when fold k is held out. Applied to the
            Enformer (Basenji2) human train windows and all Borzoi human windows (fold0-7: every fold trains some
            replicate) (hg38). Unique allelic test loci are not added here: these external models never train on our
            Fiber-seq targets, and adding the ~2,000 loci per fold would drop ~10% more 196 kb windows. Step 42 applies
            the family rule plus the allelic loci to every haplotype assembly, whose table (step 44) does carry them.
  allelic   The unique allelic loci (step 16; CHM13 sequence +- 1 kb) are aligned to the library the same way. A locus
            whose sequence matches fold-k held-out family sequence is kept out of fold k's training
            (al_leak_folds bitmask); a locus that is itself in fold k and matches training family sequence of
            another fold is a leaking test locus (al_test_leak).
Outputs ($DATA/v2/leakage/<setting>/): genome_<g>_fold<k>.bed, model_windows.tsv (window, model, folds to drop),
al_loci.tsv; results/23_genomewide_<setting>.tsv
Usage: python 23_genomewide.py --map          (alignments, once)
       python 23_genomewide.py <setting> [...]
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
S22 = importlib.import_module("22_leakage")
HALF = dx2.WIN // 2
STEP = dx2.BIN
GW = dx2.DATA / "leakage" / "genomewide"


def fasta_of_2bit(tb_path, fa):
    if not fa.exists():
        subprocess.run(["twoBitToFa", str(tb_path), str(fa)], check=True)


def map_all(threads=32):
    GW.mkdir(parents=True, exist_ok=True)
    lib = dx2.DATA / "library" / "library.fa"
    # hg38: as run, hg38.2bit (UCSC, 455 sequences) was converted to TMP/hg38.fa here; that FASTA is what is kept
    # (dx2.HG38_FA), so it is indexed directly
    targets = {"hg38": dx2.HG38_FA, "chm13": dx2.CHM13_2BIT}
    for g, tb in targets.items():
        out = GW / f"library_to_{g}.paf.gz"
        if out.exists():
            continue
        fa, idx = dx2.TMP / f"{g}.fa", dx2.TMP / f"{g}.asm10.mmi"
        if tb.suffix == ".2bit":
            fasta_of_2bit(tb, fa)
        else:
            fa = tb
        if not idx.exists():
            subprocess.run(f"minimap2 -x asm10 -t {threads} -d {idx} {fa} 2> {idx}.log", shell=True, check=True)
        subprocess.run(f"minimap2 {' '.join(dx2.LIB_ALN)} -t {threads} {idx} {lib} 2> {out}.log | gzip -1 > {out}.part "
                       f"&& mv {out}.part {out}", shell=True, check=True)
    # unique allelic loci (CHM13 coordinates +- WIN/2) against the library
    fa = al_fasta()
    out = GW / "al_to_library.paf.gz"
    if not out.exists():
        subprocess.run(f"minimap2 {' '.join(dx2.LIB_ALN)} -t {threads} {dx2.DATA / 'library' / 'library.mmi'} {fa} "
                       f"2> {out}.log | gzip -1 > {out}.part && mv {out}.part {out}", shell=True, check=True)


def al_fasta():
    """Unique allelic loci, CHM13 sequence +- WIN/2 (kept: also aligned to every haplotype by step 41)."""
    fa = GW / "al_loci.fa"
    if not fa.exists():
        al = pd.read_csv(dx2.DATA / "allelic" / "loci_unique.tsv", sep="\t")
        tb = py2bit.open(str(dx2.CHM13_2BIT))
        with open(f"{fa}.part", "w") as f:
            for r in al.itertuples():
                f.write(f">{r.al_locus}\n{tb.sequence(r.chrom, int(r.start) - HALF, int(r.end) + HALF).upper()}\n")
        subprocess.run(["mv", f"{fa}.part", str(fa)], check=True)
    return fa


def al_bits(setting):
    """Per unique allelic locus (query of al_loci.fa): bit k over its whole sequence if the locus is in fold k."""
    al = pd.read_csv(dx2.DATA / "families" / setting / "al_loci.tsv", sep="\t")
    return {r.al_locus: np.full(int(r.end) - int(r.start) + 2 * HALF, 1 << int(r.fold), np.uint8)
            for r in al.itertuples() if r.fold >= 0}


def read_hits(path):
    """PAF records usable for leakage: >= LEAK_MIN_ALN aligned, record identity >= LIB_MIN_ID."""
    rec = S12.read_paf(path)
    rec = rec[rec.alen >= dx2.LEAK_MIN_ALN].copy()
    rec["identity"] = [F.identity(c) for c in rec.cg]
    return rec[rec.identity >= dx2.LIB_MIN_ID]


def target_windows(rec, bits):
    """Fold-k exclusion intervals along the TARGET of alignments whose QUERY positions carry fold bits (query name ->
    uint8 per position): every 2 kb target window with >= LEAK_MIN_ALN bases on fold-k bits at >= LEAK_MIN_ID."""
    iv = {k: [] for k in range(dx2.N_FOLDS)}
    for r in rec.itertuples():
        b = bits.get(r.qname)
        if b is None:
            continue
        q, t, m = F.expand(r.cg, r.qs, r.qe, r.ts, r.strand)
        tb = b[np.clip(q, 0, len(b) - 1)]
        if not tb.any():
            continue
        pos = t - r.ts
        span = r.te - r.ts
        for k in range(dx2.N_FOLDS):
            st = hit_windows(pos, m, tb, k, span)
            if len(st):
                iv[k].append(pd.DataFrame({"chrom": r.tname, "start": r.ts + st, "end": r.ts + st + dx2.WIN}))
    return iv


def held_out_bits(setting):
    """Per library entry: uint8 per position, bit k set if within WIN/2 of a fold-k (unmasked) segment of any genome
    (library intervals of step 22 --bits: representatives' segments and every genome's projected segments)."""
    lib = pd.read_csv(dx2.DATA / "library" / "library.tsv", sep="\t")
    iv = pd.read_parquet(dx2.DATA / "families" / setting / "lib_intervals.parquet")
    return S22.interval_bits(iv, lib, held_out=True)


def hit_windows(q, m, tb, k, span):
    """2 kb windows (start offsets along the other sequence, STEP apart) with >= LEAK_MIN_ALN bases on fold-k
    held-out sequence at >= LEAK_MIN_ID. q: positions (0..span) on the sequence being scanned."""
    on = ((tb >> k) & 1).astype(bool)
    if on.sum() < dx2.LEAK_MIN_ALN:
        return np.zeros(0, np.int64)
    A = np.r_[0, np.cumsum(np.bincount(q[on], minlength=span)[:span])]
    M = np.r_[0, np.cumsum(np.bincount(q[on & m], minlength=span)[:span])]
    st = np.arange(0, max(span - dx2.WIN, 0) + 1, STEP)
    en = np.minimum(st + dx2.WIN, span)
    na, nm = A[en] - A[st], M[en] - M[st]
    return st[(na >= dx2.LEAK_MIN_ALN) & (nm >= dx2.LEAK_MIN_ID * na)]


def merge_iv(iv):
    if not len(iv):
        return iv
    iv = iv.sort_values(["chrom", "start"])
    out = []
    for c, g in iv.groupby("chrom", sort=False):
        cs, ce = None, None
        for s, e in zip(g.start.values, g.end.values):
            if cs is None or s > ce:
                if cs is not None:
                    out.append((c, cs, ce))
                cs, ce = s, e
            else:
                ce = max(ce, e)
        out.append((c, cs, ce))
    return pd.DataFrame(out, columns=["chrom", "start", "end"])


def run(setting):
    out = dx2.DATA / "leakage" / setting
    out.mkdir(parents=True, exist_ok=True)
    bits = held_out_bits(setting)
    rows = []
    excl = {}
    for g in ("hg38", "chm13"):
        iv = target_windows(read_hits(GW / f"library_to_{g}.paf.gz"), bits)
        for k in range(dx2.N_FOLDS):
            d = merge_iv(pd.concat(iv[k], ignore_index=True)) if iv[k] else pd.DataFrame(columns=["chrom", "start", "end"])
            d.to_csv(out / f"genome_{g}_fold{k}.bed", sep="\t", header=False, index=False)
            excl[(g, k)] = d
            rows.append(dict(target=f"{g}_genome", fold=k, n=len(d), excluded_mb=float((d.end - d.start).sum() / 1e6),
                             frac=np.nan))
    # model training windows (hg38)
    mw = []
    for model, f in (("enformer", dx2.MODEL_SPLITS / "enformer_basenji2_sequences_human.bed"),
                     ("borzoi", dx2.MODEL_SPLITS / "borzoi_sequences_human.bed.gz")):
        w = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chrom", "start", "end", "split"])
        # Enformer: its train split. Borzoi: windows carry cross-validation folds (fold0-7) and every fold trains some
        # replicate model, so all windows are checked (the split column is kept to narrow this to one replicate)
        if model == "enformer":
            w = w[w.split.astype(str) == "train"]
        w = w.reset_index(drop=True)
        drop = np.zeros(len(w), np.int64)
        for k in range(dx2.N_FOLDS):
            d = excl[("hg38", k)]
            for c, g in w.groupby("chrom"):
                x = d[d.chrom == c]
                if x.empty:
                    continue
                xs, xe = x.start.values, x.end.values            # merged: sorted and disjoint
                for i, (s, e) in zip(g.index, zip(g.start.values, g.end.values)):
                    j0, j1 = np.searchsorted(xe, s, side="right"), np.searchsorted(xs, e, side="left")
                    ov = (np.minimum(xe[j0:j1], e) - np.maximum(xs[j0:j1], s)).clip(min=0).sum()
                    if ov >= dx2.LEAK_MIN_ALN:
                        drop[i] |= 1 << k
        mw.append(w.assign(model=model, drop_folds=drop))
        for k in range(dx2.N_FOLDS):
            rows.append(dict(target=f"{model}_train_windows", fold=k, n=int(((drop >> k) & 1).sum()),
                             excluded_mb=np.nan, frac=float(((drop >> k) & 1).mean())))
    pd.concat(mw, ignore_index=True).to_csv(out / "model_windows.tsv", sep="\t", index=False)
    # unique allelic loci
    al = pd.read_csv(dx2.DATA / "families" / setting / "al_loci.tsv", sep="\t")
    rec = read_hits(GW / "al_to_library.paf.gz")
    leak_folds = {}
    for r in rec.itertuples():
        q, t, m = F.expand(r.cg, r.qs, r.qe, r.ts, r.strand)
        tb = bits[r.tname][np.clip(t, 0, len(bits[r.tname]) - 1)]
        if not tb.any():
            continue
        pos = q - r.qs
        span = r.qe - r.qs
        for k in range(dx2.N_FOLDS):
            if len(hit_windows(pos, m, tb, k, span)):
                leak_folds[r.qname] = leak_folds.get(r.qname, 0) | (1 << k)
    al["al_leak_folds"] = al.al_locus.map(leak_folds).fillna(0).astype(int)
    al["al_test_leak"] = [bool(lf & ~(1 << f)) if f >= 0 else False for lf, f in zip(al.al_leak_folds, al.fold)]
    al.to_csv(out / "al_loci.tsv", sep="\t", index=False)
    for k in range(dx2.N_FOLDS):
        rows.append(dict(target="al_unique_loci_excluded_from_training", fold=k,
                         n=int(((al.al_leak_folds.to_numpy(np.int64) >> k) & 1).sum()), excluded_mb=np.nan,
                         frac=float(((al.al_leak_folds.to_numpy(np.int64) >> k) & 1).mean())))
    rows.append(dict(target="al_unique_loci_test_leak", fold=-1, n=int(al.al_test_leak.sum()), excluded_mb=np.nan,
                     frac=float(al.al_test_leak.mean())))
    T = pd.DataFrame(rows)
    T.to_csv(dx2.RES / f"23_genomewide_{setting}.tsv", sep="\t", index=False)
    print(T.to_string(index=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--map":
        map_all()
    else:
        for s in sys.argv[1:]:
            run(s)
