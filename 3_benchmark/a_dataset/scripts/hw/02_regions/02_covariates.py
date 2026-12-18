"""Stage 2, step 2: per-haplotype covariate tracks at 100 bp (prior benchmark's definitions).

For every contig assigned to chr1-22/X (any length) of one haplotype:
  gc_bp, acgt_bp  GC and A/C/G/T base counts per bin (N = 100 - acgt_bp)
  repeat, sat     fraction covered by RepeatMasker (any class; class 'Satellite')
  gene, tss       fraction in gene bodies; 1 if a gene TSS falls in the bin
  sd95, sd_any    fraction covered by SD alignments with fracMatch >= 0.95 / any
  sd_maxid        highest fracMatch of the SDs covering the bin (0 if none)
  sd_count        number of SD alignments covering the bin (paralog copy-number proxy), capped 255
  map_k100/36     fraction uniquely mappable (genmap masks of step 1); written once they exist
Stored as uint8 (fractions x 100) or float16 in $DATA/covariates/<hap>/{base,sd,map}.npz.
Usage: python 02_covariates.py <hap> [<hap> ...]   (or --all)
"""
import sys

import numpy as np
import pandas as pd
import py2bit
import pyBigWig

import config as C
import genomes as G

B = C.COV_BIN


def bins_of(L):
    return -(-L // B)


def coverage(L, starts, ends):
    """Per-bin covered fraction (union of intervals), as uint8 percent."""
    d = np.zeros(L + 1, dtype=np.int32)
    np.add.at(d, np.clip(starts, 0, L), 1)
    np.add.at(d, np.clip(ends, 0, L), -1)
    m = np.cumsum(d[:-1]) > 0
    nb = bins_of(L)
    m = np.pad(m, (0, nb * B - L))
    return (m.reshape(nb, B).sum(1)).astype(np.uint8)       # bp covered (0-100)


def depth_max(L, starts, ends, cap=255):
    """Per-bin maximum number of overlapping intervals."""
    d = np.zeros(L + 1, dtype=np.int32)
    np.add.at(d, np.clip(starts, 0, L), 1)
    np.add.at(d, np.clip(ends, 0, L), -1)
    c = np.cumsum(d[:-1])
    nb = bins_of(L)
    c = np.pad(c, (0, nb * B - L))
    return np.minimum(c.reshape(nb, B).max(1), cap).astype(np.uint8)


def max_by_bin(L, starts, ends, vals):
    out = np.zeros(bins_of(L), dtype=np.float16)
    o = np.argsort(vals)
    for s, e, v in zip(starts[o], ends[o], vals[o]):        # ascending: last write = max
        out[s // B:-(-e // B)] = v
    return out


def base_tracks(h, contigs):
    tb = py2bit.open(str(h.twobit))
    rm = h.rmsk_intervals()
    rm = rm[rm.contig.isin(contigs)]
    gn = h.genes()
    gn = gn[gn.contig.isin(contigs)]
    out = {}
    for c in contigs:
        L = h.sizes()[c]
        nb = bins_of(L)
        seq = np.frombuffer(tb.sequence(c).upper().encode(), dtype=np.uint8)
        seq = np.pad(seq, (0, nb * B - L), constant_values=ord("N")).reshape(nb, B)
        gc = ((seq == ord("G")) | (seq == ord("C"))).sum(1).astype(np.uint8)
        acgt = (seq != ord("N")).sum(1).astype(np.uint8)
        r = rm[rm.contig == c]
        sat = r[r.rep_class.str.contains("Satellite", na=False)]
        g = gn[gn.contig == c]
        tss = np.zeros(nb, dtype=np.uint8)
        pos = np.where(g.strand.values == "+", g.start.values, g.end.values - 1)
        tss[np.clip(pos, 0, L - 1) // B] = 1
        out[c] = dict(gc_bp=gc, acgt_bp=acgt,
                      repeat=coverage(L, r.start.values, r.end.values),
                      sat=coverage(L, sat.start.values, sat.end.values),
                      gene=coverage(L, g.start.values, g.end.values), tss=tss)
    return out


def sd_tracks(h, contigs):
    sd = h.segdups()
    # each SD row covers both of its copies
    a = pd.DataFrame({"c": sd.chr1, "s": sd.s1, "e": sd.e1, "id": sd.frac_match})
    b = pd.DataFrame({"c": sd.chr2, "s": sd.s2, "e": sd.e2, "id": sd.frac_match})
    iv = pd.concat([a, b], ignore_index=True)
    out = {}
    for c in contigs:
        L = h.sizes()[c]
        x = iv[iv.c == c]
        x95 = x[x.id >= C.SD_MIN_ID]
        out[c] = dict(sd95=coverage(L, x95.s.values, x95.e.values),
                      sd_any=coverage(L, x.s.values, x.e.values),
                      sd_maxid=max_by_bin(L, x.s.values, x.e.values, x.id.values.astype(np.float32)),
                      sd_count=depth_max(L, x.s.values, x.e.values))
    return out


def map_tracks(h, contigs):
    out = {}
    bbs = {k: pyBigWig.open(str(C.MAP / h.id / f"k{k}.unique.bb")) for k in C.MAP_K}
    for c in contigs:
        L = h.sizes()[c]
        out[c] = {}
        for k, bb in bbs.items():
            ents = bb.entries(c, 0, L) or [] if c in bb.chroms() else []
            s = np.array([e[0] for e in ents], dtype=np.int64)
            e = np.array([e[1] for e in ents], dtype=np.int64)
            out[c][f"map_k{k}"] = coverage(L, s, e)
    return out


def save(path, tracks):
    flat = {f"{c}|{k}": v for c, d in tracks.items() for k, v in d.items()}
    np.savez(path, **flat)


def load(hid, group):
    """{contig: {track: array}} for one haplotype and track group."""
    z = np.load(C.COV / hid / f"{group}.npz")
    out = {}
    for key in z.files:
        c, k = key.split("|")
        out.setdefault(c, {})[k] = z[key]
    return out


def run(hid):
    h = G.Hap(hid)
    d = C.COV / hid
    d.mkdir(parents=True, exist_ok=True)
    contigs = [c for c, ch in h.contig_chrom().items() if ch in G.CHROMS and c in h.sizes()]
    for group, fn in (("base", base_tracks), ("sd", sd_tracks), ("map", map_tracks)):
        f = d / f"{group}.npz"
        if f.exists():
            continue
        if group == "map" and not all((C.MAP / hid / f"k{k}.unique.bb").exists() for k in C.MAP_K):
            print(f"{hid}: mappability masks not ready; map.npz skipped", flush=True)
            continue
        save(f, fn(h, contigs))
        print(f"{hid}: {group} done ({len(contigs)} contigs)", flush=True)


if __name__ == "__main__":
    ids = G.haplotypes() if sys.argv[1:] == ["--all"] else sys.argv[1:]
    for hid in ids:
        run(hid)
