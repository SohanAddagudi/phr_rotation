"""Genome registry: one entry per haplotype ('CHM13', 'HG002.1', 'HG01123.2', ...).

Resolves file paths and contig naming for every source, so stages never hard-code names:
  - CHM13: hs1 contigs 'chr1'...; PHR table prefix 'CHM13#0#'.
  - HG002: 2bit contigs 'HG002#1#chr1' (prior derived_genomes copy); HPRCv2 FIRE and hg002v1.1 SD
    calls use 'chr1_PATERNAL' / 'chr1_MATERNAL'.
  - HPRC release 2: contigs 'HG01123#1#CM089081.1'; chromosome names from the HPRC chromAlias.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

import hw_paths as C

GDIR = C.GENOMES
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]          # chrY, chrM excluded throughout
ACRO = {"chr13", "chr14", "chr15", "chr21", "chr22"}
HG002_TAG = {1: "PATERNAL", 2: "MATERNAL"}


def selection():
    return pd.read_csv(C.INVENTORY / "genome_selection.tsv", sep="\t")


def haplotypes(tiers=("R", "N1", "N2", "N3")):
    """Ordered haplotype ids of included genomes in the given tiers."""
    s = selection()
    s = s[s.include & s.tier.isin(tiers)].sort_values("order")
    out = []
    for _, r in s.iterrows():
        if r.individual == "CHM13":
            out.append("CHM13")
        elif r.tier == "B":
            out.append(r.genome)
        else:
            out += [f"{r.individual}.1", f"{r.individual}.2"]
    return out


class Hap:
    def __init__(self, hid):
        self.id = hid
        if hid == "CHM13":
            self.individual, self.hap = "CHM13", 0
        else:
            self.individual, h = hid.rsplit(".", 1)
            self.hap = int(h)
        self.dir = GDIR / hid
        self.is_chm13 = hid == "CHM13"
        self.is_hg002 = self.individual == "HG002"

    def __repr__(self):
        return f"Hap({self.id})"

    # ---------------------------------------------------------------- files
    @property
    def twobit(self):
        return C.PUB / "genome/hs1.2bit" if self.is_chm13 else self.dir / "genome.2bit"

    @property
    def mappability_dir(self):
        return C.DATA / "mappability" / self.id

    @lru_cache(maxsize=None)
    def sizes(self):
        f = C.PUB / "genome/hs1.chrom.sizes.txt" if self.is_chm13 else self.dir / "chrom.sizes"
        if not f.exists():
            f = self.dir / "genome.fa.gz.fai"
        return pd.read_csv(f, sep="\t", header=None, index_col=0, usecols=[0, 1])[1].to_dict()

    # ---------------------------------------------------------------- naming
    @lru_cache(maxsize=None)
    def contig_chrom(self):
        """contig -> chromosome (chr1..chrX, chrY, chrM) for contigs assigned to one.

        HPRC: from the chromAlias 'ucsc' column; 'chrN' is a chromosome-level sequence and
        'chrN_<acc>_random' a placed-on-chrN piece (both count); 'chrUn_*' is dropped.
        """
        if self.is_chm13:
            return {c: c for c in self.sizes()}
        if self.is_hg002:
            return {c: c.split("#")[-1] for c in self.sizes()}
        a = pd.read_csv(self.dir / "chromAlias.txt", sep="\t", header=None, skiprows=1,
                        names=["contig", "ucsc", "genbank"])
        out = {}
        for c, u in zip(a.contig, a.ucsc.astype(str)):
            base = u.split("_")[0]
            if base.startswith("chr") and base != "chrUn":
                out[c] = base
        return out

    @lru_cache(maxsize=None)
    def whole_chrom_contigs(self):
        """Contigs that are complete chromosome-level sequences (alias exactly 'chrN')."""
        if self.is_chm13 or self.is_hg002:
            return set(self.sizes())
        a = pd.read_csv(self.dir / "chromAlias.txt", sep="\t", header=None, skiprows=1,
                        names=["contig", "ucsc", "genbank"])
        return set(a.contig[a.ucsc.astype(str).str.fullmatch(r"chr[0-9XYM]+")])

    def usable_contigs(self, min_len=5_000_000):
        """Contigs assigned to chr1-22/X and at least min_len long (region placement)."""
        cc, sz = self.contig_chrom(), self.sizes()
        return [c for c in sz if cc.get(c) in CHROMS and sz[c] >= min_len]

    @lru_cache(maxsize=None)
    def chrom_contig(self):
        """chromosome -> contig, for chromosomes represented by a single assigned contig."""
        cc = self.contig_chrom()
        inv = {}
        for c, ch in cc.items():
            inv.setdefault(ch, []).append(c)
        return {ch: v[0] for ch, v in inv.items() if len(v) == 1}

    def phr_prefix(self):
        """Contig prefix used for this haplotype in the PHR table."""
        if self.is_chm13:
            return "CHM13#0#"
        return f"{self.individual}#{self.hap}#"

    def phr_contig_to_local(self, contig):
        return contig.split("#", 2)[2] if self.is_chm13 else contig

    def fire_contig(self, contig):
        """Our contig name -> the name used in FIRE CRAM/bigWig and HG002 SD calls."""
        if self.is_hg002:
            return f"{contig.split('#')[-1]}_{HG002_TAG[self.hap]}"
        return contig

    def local_from_hg002_tag(self, name):
        ch, tag = name.rsplit("_", 1)
        return f"HG002#{1 if tag == 'PATERNAL' else 2}#{ch}"

    # ---------------------------------------------------------------- annotations
    def segdups(self):
        """SD alignment pairs on this haplotype: chr1,s1,e1,chr2,s2,e2,strand,frac_match,aln_len.

        Only pairs with both copies on this haplotype (HG002's joint file also has inter-
        haplotype rows, which are allelic, not paralogous, and are dropped here).
        """
        cols = ["chr1", "s1", "e1", "chr2", "s2", "e2", "strand", "frac_match", "aln_len"]
        if self.is_chm13:
            import pyBigWig
            bb = pyBigWig.open(str(C.PUB / "annotation/sedefSegDups.bb"))
            rows = []
            for ch, L in self.sizes().items():
                for s, e, rest in bb.entries(ch, 0, L) or []:
                    f = rest.split("\t")
                    # bigBed rest fields: name, score, strand1, thickStart, thickEnd, color, chr2,
                    # start2, end2, score2(?), strand2, max_len, aln_len, ... fracMatch at index 20
                    rows.append((ch, s, e, f[6], int(f[7]), int(f[8]), f[10], float(f[20]), int(f[12])))
            return pd.DataFrame(rows, columns=cols)
        # SEDEF/Eichler layout (HPRC files have a '#chr1 ...' header, hg002v1.1 has none):
        # 0 chr1, 1 start1, 2 end1, 9 chr2, 10 start2, 11 end2, 13 strand2, 15 aln_len, 23 fracMatch
        f = (GDIR / "HG002.shared/segdups.bed") if self.is_hg002 else self.dir / "segdups.bed"
        # contig names contain '#', so the header line is skipped explicitly, not with comment=
        with open(f) as fh:
            skip = 1 if fh.readline().startswith("#chr") else 0
        d = pd.read_csv(f, sep="\t", header=None, skiprows=skip, usecols=[0, 1, 2, 9, 10, 11, 13, 15, 23],
                        low_memory=False)
        out = pd.DataFrame({"chr1": d[0], "s1": d[1].astype(int), "e1": d[2].astype(int),
                            "chr2": d[9], "s2": d[10].astype(int), "e2": d[11].astype(int),
                            "strand": d[13], "frac_match": d[23].astype(float),
                            "aln_len": d[15].astype(int)})
        if self.is_hg002:
            tag = HG002_TAG[self.hap]
            keep = out.chr1.str.endswith("_" + tag) & out.chr2.str.endswith("_" + tag)
            out = out[keep].copy()
            out["chr1"] = out.chr1.map(self.local_from_hg002_tag)
            out["chr2"] = out.chr2.map(self.local_from_hg002_tag)
        return out.reset_index(drop=True)

    def rmsk_intervals(self):
        """RepeatMasker intervals on our contig names: contig, start, end, rep_class."""
        if self.is_hg002 or self.is_chm13:
            import pyBigWig
            f = C.PUB / "annotation/chm13v2.0_rmsk.bb" if self.is_chm13 else self.dir / "rmsk.bb"
            bb = pyBigWig.open(str(f))
            rows = []
            for ch in self.sizes():
                src = self.fire_contig(ch) if self.is_hg002 else ch
                if src not in bb.chroms():
                    continue
                for s, e, rest in bb.entries(src, 0, bb.chroms()[src]) or []:
                    name = rest.split("\t", 1)[0]
                    rows.append((ch, s, e, name.split("#")[1].split("/")[0] if "#" in name else ""))
            return pd.DataFrame(rows, columns=["contig", "start", "end", "rep_class"])
        return pd.read_csv(self.dir / "rmsk.bed", sep="\t", header=None, usecols=[0, 1, 2, 6],
                           names=["contig", "start", "end", "rep_class"])

    def genes(self):
        """Genes (all biotypes) on our contig names: contig, start, end, strand.

        CHM13: RefSeq curated transcripts (prior benchmark); HG002: JHU Liftoff v0.6 genes;
        HPRC: CAT v1.3 genes (seqids are bare GenBank accessions).
        """
        if self.is_chm13:
            import pyBigWig
            bb = pyBigWig.open(str(self.genes_path()))
            rows = [(ch, s, e, rest.split("\t")[2]) for ch, L in bb.chroms().items()
                    for s, e, rest in (bb.entries(ch, 0, L) or [])]
            return pd.DataFrame(rows, columns=["contig", "start", "end", "strand"])
        g = pd.read_csv(self.genes_path(), sep="\t", header=None, comment="#", usecols=[0, 2, 3, 4, 6],
                        names=["seqid", "type", "start", "end", "strand"], low_memory=False)
        g = g[g.type == "gene"]
        if self.is_hg002:
            tag = HG002_TAG[self.hap]
            g = g[g.seqid.str.endswith("_" + tag)]
            contig = g.seqid.map(self.local_from_hg002_tag)
        else:
            contig = f"{self.individual}#{self.hap}#" + g.seqid.astype(str)
        return pd.DataFrame({"contig": contig.values, "start": g.start.values - 1, "end": g.end.values,
                             "strand": g.strand.values})

    def genes_path(self):
        if self.is_chm13:
            return C.PUB / "annotation/ncbiRefSeqCurated.bb"
        return self.dir / "genes.gff3.gz"


def all_haps(tiers=("R", "N1", "N2", "N3")):
    return [Hap(h) for h in haplotypes(tiers)]


def individuals_of(haps):
    seen = []
    for h in haps:
        if h.individual not in seen:
            seen.append(h.individual)
    return seen


def path_exists(p):
    return Path(p).exists()
