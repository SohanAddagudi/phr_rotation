"""Step 51 (release 5.0.0): Kinnex long-read RNA of one person, per 128 bp bin, with read pseudo-replicates.

Source: the Stergachis lab HPRCv2 Kinnex aligned CRAM / BAM files (homologous_worse inventory, kinnex_files.tsv).
Checked here (2026-10-18), against the inventory's note: every file holds alignments to the person's DIPLOID assembly
(the contigs of both haplotypes, matched by accession; some files relabel every contig as #1 or #2), and a person's
"hap1" and "hap2" files hold the same reads (identical read names in a test region). So alleles are resolved as for
Fiber-seq (reads matching both haplotypes equally get low MAPQ), and one file per person is used: the smaller.
The file is downloaded (aria2, 16 connections; env dx_dl) with its index, read locally, then deleted. Contigs are
mapped to the assembly's names by accession; CRAMs are decoded with the diploid assembly renamed to the file's names.
Per haplotype, over every region the bins use (step 17's regions: duplicated regions and allelic loci) and the
normal test regions on it (step 47): primary reads (flag 0x904 excluded); a read covers its aligned blocks (introns
and deletions excluded). Sums per bin: aligned bp of all reads (n), aligned bp of MAPQ >= 20 reads (n_q20), at full
depth and per read split x quarter (N_SPLITS splits; a read's quarter in split s = blake2b(name|s) mod 4; halves =
quarters {0, 1} vs {2, 3}, as FIRE). Copy B of each pair over its exact aligned interval (closed form, as pairtruth).
Library size: primary mapped reads of the file (samtools view -c -F 0x904).
Target (dataset_utils.mod_value): A_rna = log1p(1e6 x n / (128 x reads)), mean read depth per million reads; a bin
is RNA-confident when n_q20 / n >= MAPQ_MIN in both copies (as FIRE).
Outputs ($DATA/v2/modalities/rna/): <hap>.npz (region "<region_id>|full" (2 x bins), "|q" (20 x 4 x 2 x bins)),
pairs_<ind>.npz (copy B per pair), normal_<hap>.npz, <ind>.info.tsv (file, size, ETag, contigs matched, reads).
Usage: python 51_kinnex.py <individual> [threads]
"""
import hashlib
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import requests

import dx2
from v2io import pairs_all, regions_all

dx2.use_hw("03_truth")
import genomes as G  # noqa: E402
import pairtruth as PT  # noqa: E402

T40 = importlib.import_module("40_tracks")
OUT = dx2.DATA / "modalities" / "rna"
BUCKET = "https://s3.kopah.uw.edu/stergachis/"
KINNEX = dx2.INVENTORY / "kinnex_files.tsv"
ARIA2 = Path.home() / "miniforge3" / "envs" / "dx_dl" / "bin" / "aria2c"
B = dx2.BIN


def accession(contig):
    return contig.split("#")[-1]


def fetch(ind, tmp):
    """Download the person's smaller Kinnex file and its index; returns (local path, file row, ETag)."""
    k = pd.read_csv(KINNEX, sep="\t")
    k = k[k.individual == ind].sort_values("size")
    if k.empty:
        raise RuntimeError(f"{ind}: no Kinnex file")
    row = k.iloc[0]
    ext = row.key.rsplit(".", 1)[1]
    loc = tmp / f"kinnex.{ext}"
    idx = Path(f"{loc}.{'crai' if ext == 'cram' else 'bai'}")
    for src, dst in ((row.key, loc), (f"{row.key}.{'crai' if ext == 'cram' else 'bai'}", idx)):
        if not dst.exists():
            T40.run_cmd([str(ARIA2), "-x", "16", "-s", "16", "-k", "1M", "-q", "--file-allocation=none", "-d",
                         str(tmp), "-o", dst.name + ".part", BUCKET + src])
            subprocess.run(["mv", str(tmp / (dst.name + ".part")), str(dst)], check=True)
    if loc.stat().st_size != int(row["size"]):
        raise RuntimeError(f"{ind}: downloaded {loc.stat().st_size} bytes, listing says {row['size']}")
    etag = requests.head(BUCKET + row.key, timeout=60).headers.get("ETag", "").strip('"')
    return loc, row, etag


def contig_map(ind, path):
    """{file contig: assembly contig} by accession over both haplotypes; every assembly contig must be found."""
    with pysam.AlignmentFile(str(path), "rc" if str(path).endswith(".cram") else "rb", check_sq=False) as f:
        names = list(f.references)
    acc = {accession(n): n for n in names}
    out = {}
    for hid in dx2.haps(ind):
        for c in G.Hap(hid).sizes():
            if accession(c) in acc:
                out[acc[accession(c)]] = c
    mine = sum(len(G.Hap(h).sizes()) for h in dx2.haps(ind))
    if len(out) < 0.98 * mine:
        raise RuntimeError(f"{ind}: {len(out)} of {mine} assembly contigs found in the Kinnex file")
    return out


def reference(ind, cmap, tmp):
    """Diploid assembly renamed to the file's contig names (for CRAM decoding)."""
    ref = tmp / "ref.fa"
    if not Path(f"{ref}.fai").exists():
        back = {v: k for k, v in cmap.items()}
        with open(f"{ref}.part", "w") as f:
            for hid in dx2.haps(ind):
                fa = subprocess.run(["twoBitToFa", str(G.Hap(hid).twobit), "stdout"], capture_output=True, text=True,
                                    check=True).stdout
                for line in fa.splitlines():
                    if line.startswith(">"):
                        line = ">" + back.get(line[1:].split()[0], line[1:].split()[0])
                    f.write(line + "\n")
        subprocess.run(["mv", f"{ref}.part", str(ref)], check=True)
        subprocess.run(["samtools", "faidx", str(ref)], check=True)
    return ref


def quarters(names):
    """(N_SPLITS, reads) quarter of each read per split: blake2b(name|s) mod 4 (deterministic, order-free)."""
    q = np.zeros((dx2.N_SPLITS, len(names)), np.int64)
    for j, n in enumerate(names):
        for s in range(dx2.N_SPLITS):
            q[s, j] = hashlib.blake2b(f"{n}|{s}".encode(), digest_size=2).digest()[0] % 4
    return q


def read_blocks(aln, contig, start, end):
    """Primary reads overlapping [start, end): blocks (start, end, read) in region coordinates, MAPQ >= 20 flags, names."""
    names, q20, bs, be, bi = [], [], [], [], []
    if contig is not None:
        for a in aln.fetch(contig, start, end):
            if a.is_secondary or a.is_supplementary or a.is_unmapped:
                continue
            k = len(names)
            names.append(a.query_name)
            q20.append(a.mapping_quality >= 20)
            for s, e in a.get_blocks():
                bs.append(s - start); be.append(e - start); bi.append(k)
    return (np.array(bs, np.int64), np.array(be, np.int64), np.array(bi, np.int64), np.array(q20, bool),
            quarters(names))


def bin_sums(L, ev):
    """(full (2, nb), q (N_SPLITS, 4, 2, nb)): aligned bp per bin of all reads and of MAPQ >= 20 reads."""
    starts, ends, owner, q20, quart = ev
    nb = -(-L // B)
    full, q = np.zeros((2, nb)), np.zeros((dx2.N_SPLITS, 4, 2, nb))
    s, e = np.clip(starts, 0, L), np.clip(ends, 0, L)
    keep = e > s
    s, e, o = s[keep], e[keep], owner[keep]
    if not len(s):
        return full, q
    b0, b1 = s // B, (e - 1) // B
    n = b1 - b0 + 1
    rep = np.repeat(np.arange(len(s)), n)
    bins = b0[rep] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    bp = (np.minimum(e[rep], (bins + 1) * B) - np.maximum(s[rep], bins * B)).astype(np.float64)
    ow = o[rep]
    for k, m in enumerate((np.ones(len(bins), bool), q20[ow])):
        full[k] = np.bincount(bins[m], weights=bp[m], minlength=nb)[:nb]
        for sp in range(dx2.N_SPLITS):
            qq = quart[sp, ow[m]]
            q[sp, :, k] = np.bincount(qq * nb + bins[m], weights=bp[m], minlength=4 * nb)[:4 * nb].reshape(4, nb)
    return full, q


def interval_sums(ev, lo, hi):
    """Copy B: (full (2, n), q (N_SPLITS, 4, 2, n)) aligned bp over [lo, hi) per row (closed form, as pairtruth)."""
    starts, ends, owner, q20, quart = ev
    n = len(lo)
    full, q = np.zeros((2, n)), np.zeros((dx2.N_SPLITS, 4, 2, n))
    if not len(starts):
        return full, q
    for k, m in enumerate((np.ones(len(starts), bool), q20[owner])):
        if m.any():
            full[k] = PT._interval_sums(starts[m], ends[m], lo, hi)
        for sp in range(dx2.N_SPLITS):
            qq = quart[sp, owner]
            for qu in range(4):
                mm = m & (qq == qu)
                if mm.any():
                    q[sp, qu, k] = PT._interval_sums(starts[mm], ends[mm], lo, hi)
    return full, q


def pack(d):
    return {**{f"{k}|full": np.rint(v[0]).astype(np.int64) for k, v in d.items()},
            **{f"{k}|q": np.clip(np.rint(v[1]), 0, 65535).astype(np.uint16) for k, v in d.items()}}


def run(ind, threads):
    info_f = OUT / f"{ind}.info.tsv"
    if info_f.exists():
        print(ind, "exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dx2.TMP / "rna" / ind
    tmp.mkdir(parents=True, exist_ok=True)
    loc, row, etag = fetch(ind, tmp)
    cmap = contig_map(ind, loc)
    back = {v: k for k, v in cmap.items()}
    ref = reference(ind, cmap, tmp) if str(loc).endswith(".cram") else None
    reads = int(subprocess.run(["samtools", "view", "-c", "-F", "0x904", "-@", str(threads),
                                *(["-T", str(ref)] if ref else []), str(loc)], capture_output=True, text=True,
                               check=True).stdout)
    aln = pysam.AlignmentFile(str(loc), "rc" if ref else "rb", reference_filename=str(ref) if ref else None)
    reg = regions_all(ind)
    sample = pd.read_csv(dx2.NORMAL / "test_sample.tsv", sep="\t")
    events = {}
    for hid in dx2.haps(ind):
        regs, nrm = {}, {}
        for r in reg[reg.hap == hid].itertuples():
            ev = read_blocks(aln, back.get(r.contig), int(r.start), int(r.end))
            events[(hid, r.region_id)] = ev
            regs[r.region_id] = bin_sums(int(r.end - r.start), ev)
        for r in sample[sample.hap == hid].itertuples():
            nrm[r.region] = bin_sums(int(r.end - r.start),
                                     read_blocks(aln, back.get(r.contig), int(r.start), int(r.end)))
        np.savez(OUT / f"{T40.safe(hid)}.npz", **pack(regs))
        np.savez(OUT / f"normal_{T40.safe(hid)}.npz", **pack(nrm))
        print(ind, hid, len(regs), "regions,", len(nrm), "normal regions", flush=True)
    pairs, bm = pairs_all(ind)
    bmg = {k: g for k, g in bm.groupby("pair_uid")}
    pout = {}
    for p in pairs.itertuples():
        m = bmg[p.pair_uid]
        pout[p.pair_uid] = interval_sums(events[(p.hap_b, p.b)], m.b_lo.values, m.b_hi.values)
    np.savez(OUT / f"pairs_{ind}.npz", **{f"{k}|full": v[0].astype(np.float32) for k, v in pout.items()},
             **{f"{k}|q": np.clip(np.rint(v[1]), 0, 65535).astype(np.uint16) for k, v in pout.items()})
    aln.close()
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    info = pd.DataFrame([dict(individual=ind, file=row.key, size=int(row["size"]), etag=etag, contigs_matched=len(cmap),
                              reads=reads)])
    info.to_csv(info_f, sep="\t", index=False)
    print(info.to_string(index=False), f"\n{len(pout)} pairs", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
