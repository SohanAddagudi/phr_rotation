"""Step 6 (env dx2: pyBigWig; CPU, ~10 min): where every benchmark row lies on CHM13, the immunoglobulin flag, and
the CHM13 RefSeq exon table.

Cell lines of this benchmark are B cells: each line expresses the immunoglobulin segments its clone rearranged. That
is somatic: reproducible within a line, not in the germline sequence a model reads. The IG loci (CHM13, from their
flanking RefSeq genes): IGH chr14 >= 99.80 Mb; IGK chr2 88.85-90.42 Mb; IGL chr22 22.43-23.36 Mb.
Every pair row (copy A bin and copy B region, their midpoints) and every normal bin is lifted to CHM13 through its
haplotype's chain (03_normal.Chain); a bin the chain does not cover (structurally variable sequence, most of the IG
loci) takes the place of the nearest lifted bin on the same contig within 1 Mb.
Outputs (paths.LOCUS): locus_pairs.parquet (per pair row: chromA, posA, chromB, posB, ig), locus_normal.parquet
(per normal bin: chrom, pos, ig), chm13_refseq_exons.tsv.gz (one row per exon of every RefSeq transcript: chrom,
start, end, strand, gene, tx_start, tx_end; from the UCSC hs1 ncbiRefSeq track).
Usage: python 06_locus.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import pool_config as C

P = C.P
from lib import subset as dev  # noqa: E402

spec = importlib.util.spec_from_file_location("normal6", Path(__file__).resolve().parent / "03_normal.py")
N6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N6)
IG = {"IGH": ("chr14", 99_800_000, 10 ** 10), "IGK": ("chr2", 88_850_000, 90_420_000), "IGL": ("chr22", 22_430_000, 23_360_000)}
NEAR = 1_000_000
OUT = P.LOCUS
REFSEQ = P.PUBLIC / "annotation" / "ncbiRefSeq.bb"
CH = {}


def chain(hap):
    if hap not in CH:
        CH[hap] = N6.Chain(hap)
    return CH[hap]


def lift(hap, contig, mid):
    """CHM13 (chrom, pos) of positions on haplotype contigs; '' / -1 = not placed."""
    chrom, pos = np.array([""] * len(mid), object), np.full(len(mid), -1, np.int64)
    for h, ix in pd.Series(hap).groupby(hap).indices.items():
        ch = chain(h)
        ctg = contig[ix]
        for cg in np.unique(ctg):
            s = ix[ctg == cg]
            c1, p1, _ = ch.to_chm13(cg.split("#")[-1], mid[s])
            ok = c1 >= 0
            chrom[s[ok]], pos[s[ok]] = ch.qnames[c1[ok]], p1[ok]
    direct = float(np.mean(chrom != ""))
    for cg, ix in pd.Series(contig).groupby(contig).indices.items():   # nearest lifted bin of the same contig
        ok = chrom[ix] != ""
        if ok.all() or not ok.any():
            continue
        src, tgt = ix[ok][np.argsort(mid[ix[ok]])], ix[~ok]
        j = np.clip(np.searchsorted(mid[src], mid[tgt]), 1, len(src) - 1) if len(src) > 1 else np.zeros(len(tgt), int)
        lo, hi = src[np.clip(j - 1, 0, None)], src[j]
        near = np.where(np.abs(mid[lo] - mid[tgt]) <= np.abs(mid[hi] - mid[tgt]), lo, hi)
        use = np.abs(mid[near] - mid[tgt]) <= NEAR
        chrom[tgt[use]], pos[tgt[use]] = chrom[near[use]], pos[near[use]]
    return chrom, pos, direct


def ig_of(chrom, pos):
    out = np.array([""] * len(pos), object)
    for nm, (c, s, e) in IG.items():
        out[(chrom == c) & (pos >= s) & (pos < e)] = nm
    return out


def exons():
    """One row per exon of every RefSeq transcript of CHM13 (bigGenePred: block sizes and starts, name2 = gene)."""
    import pyBigWig
    bb = pyBigWig.open(str(REFSEQ))
    rows = []
    for chrom, size in bb.chroms().items():
        for ts, te, rest in bb.entries(chrom, 0, size) or []:
            f = rest.split("\t")
            sizes, starts = [int(x) for x in f[7].rstrip(",").split(",")], [int(x) for x in f[8].rstrip(",").split(",")]
            rows += [(chrom, ts + s, ts + s + z, f[2], f[9], ts, te) for s, z in zip(starts, sizes)]
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "strand", "gene", "tx_start", "tx_end"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exons().to_csv(OUT / "chm13_refseq_exons.tsv.gz", sep="\t", index=False)
    b, nb = dev.load_bins_all(C.SUBSET_OUT), dev.load_normal_all(C.SUBSET_OUT)
    Z = pd.DataFrame({"row": np.arange(len(b))})
    for side, hc, cc, sc, ec in (("A", "hap_a", "a_contig", "a_start", "a_end"), ("B", "hap_b", "b_contig", "b_start", "b_end")):
        mid = (b[sc].to_numpy(np.int64) + b[ec].to_numpy(np.int64)) // 2
        Z[f"chrom{side}"], Z[f"pos{side}"], direct = lift(b[hc].to_numpy(), b[cc].astype(str).to_numpy(), mid)
        print(f"pair rows, copy {side}: {direct:.3f} lifted by the chain, {np.mean(Z[f'chrom{side}'] != ''):.3f} placed", flush=True)
    igA, igB = ig_of(Z.chromA.to_numpy(), Z.posA.to_numpy()), ig_of(Z.chromB.to_numpy(), Z.posB.to_numpy())
    Z["ig"] = np.where(igA != "", igA, igB)
    Z.to_parquet(OUT / "locus_pairs.parquet")
    mid = (nb.start.to_numpy(np.int64) + nb.end.to_numpy(np.int64)) // 2
    cn, pn, direct = lift(nb.hap.to_numpy(), nb.contig.astype(str).to_numpy(), mid)
    Zn = pd.DataFrame({"chrom": cn, "pos": pn, "ig": ig_of(cn, pn)})
    Zn.to_parquet(OUT / "locus_normal.parquet")
    print(f"normal bins: {direct:.3f} lifted by the chain, {np.mean(cn != ''):.3f} placed")
    free = (Z.ig == "").to_numpy()
    print(f"IG rows: pair rows {(~free).sum():,} of {len(b):,} ({pd.Series(Z.ig[~free]).value_counts().to_dict()}), "
          f"families {b.family_a[~free].nunique():,}; normal bins {(Zn.ig != '').sum():,} of {len(nb):,}")


if __name__ == "__main__":
    main()
