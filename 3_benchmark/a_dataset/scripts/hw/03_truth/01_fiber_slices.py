"""Stage 3, step 1: per-fiber Fiber-seq data of one individual's regions.

Slices the person's per-fiber FIRE CRAM (diploid-assembly alignment; CHM13: CHM13_DSA) to every
region of both haplotypes (all classes), reads over HTTPS with the downloaded index (multi-region
iterator, each read once), decoded with the person's diploid reference (hap1 + hap2 FASTA).
Then `ft extract --all` gives per fiber: reference coordinates of MSPs with FIRE qualities,
nucleosomes and 5mC calls with ML scores.
Outputs ($DATA/fiberseq/<ind>/): regions.bed (CRAM contig names), slice.bam(.bai),
extract.tsv.gz, slice_info.tsv (source, ETag, read count, md5). Resumable.
Usage: python 01_fiber_slices.py <individual> [threads]
"""
import hashlib
import subprocess
import sys

import pandas as pd
import requests

import config as C
import genomes as G


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run(ind, threads=8):
    out = C.FIBER / ind
    out.mkdir(parents=True, exist_ok=True)
    if (out / "slice_info.tsv").exists():
        print(f"{ind}: exists", flush=True)
        return
    reg = pd.read_csv(C.REGIONS / ind / "regions.tsv", sep="\t")
    cram, crai, _ = C.fire_source(ind)
    # reference for CRAM decoding
    if ind == "CHM13":
        ref = C.TMP / "chm13_hs1.fa"
        if not ref.exists():
            subprocess.run(["twoBitToFa", str(C.PUB / "genome/hs1.2bit"), str(ref)], check=True)
            subprocess.run(["samtools", "faidx", str(ref)], check=True)
    elif ind == "HG002":
        ref = out / "dsa.fa"
        if not (out / "dsa.fa.fai").exists():
            with open(ref, "w") as f:   # hg002v1.1 renamed to the CRAM's chrN_PATERNAL / chrN_MATERNAL
                for hap in (1, 2):
                    h = G.Hap(f"HG002.{hap}")
                    fa = subprocess.run(["twoBitToFa", str(h.twobit), "stdout"], check=True,
                                        capture_output=True, text=True).stdout
                    for line in fa.splitlines():
                        f.write((">" + h.fire_contig(line[1:]) if line.startswith(">") else line) + "\n")
            subprocess.run(["samtools", "faidx", str(ref)], check=True)
    else:
        ref = out / "dsa.fa.gz"
        if not (out / "dsa.fa.gz.fai").exists():
            with open(ref, "wb") as f:
                for hap in (1, 2):
                    f.write(open(C.GENOMES / f"{ind}.{hap}" / "genome.fa.gz", "rb").read())
            subprocess.run(["samtools", "faidx", str(ref)], check=True)
    # regions in CRAM contig names
    rows = []
    for hid, g in reg.groupby("hap"):
        h = G.Hap(hid)
        for r in g.itertuples():
            rows.append((h.fire_contig(r.contig), int(r.start), int(r.end), f"{hid}|{r.region_id}"))
    bed = pd.DataFrame(rows).sort_values([0, 1])
    bed.to_csv(out / "regions.bed", sep="\t", header=False, index=False)
    bam = out / "slice.bam"
    src = [cram, crai] if cram.startswith("http") else [cram]
    flag = ["-X"] if cram.startswith("http") else []
    subprocess.run(["samtools", "view", "-@", str(threads), "-T", str(ref), *flag, "-M", "-L", str(out / "regions.bed"),
                    "-F", "0x900", "-b", "-o", str(bam) + ".part", *src], check=True, cwd=C.TMP)
    subprocess.run(["mv", str(bam) + ".part", str(bam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)
    n = int(subprocess.run(["samtools", "view", "-c", str(bam)], capture_output=True, text=True, check=True).stdout)
    subprocess.run(["ft", "extract", "-t", str(threads), "--all", str(out / "extract.tsv.gz"), str(bam)], check=True)
    etag = requests.head(cram, timeout=60).headers.get("ETag", "").strip('"') if cram.startswith("http") else ""
    pd.DataFrame([dict(individual=ind, cram=cram, etag=etag, n_reads=n, slice_md5=md5(bam),
                       n_regions=len(bed))]).to_csv(out / "slice_info.tsv", sep="\t", index=False)
    if ref.suffix in (".fa",) and ind == "HG002":
        pass                                     # keep: needed if the slice is re-made
    print(f"{ind}: {n} fibers in {len(bed)} regions", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
