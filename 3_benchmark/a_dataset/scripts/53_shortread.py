"""Step 53 (release 5.0.0): matched short-read ATAC-seq and RNA-seq of HG03516 and HG002, on each person's own
diploid assembly, per 128 bp bin and per replicate (env dx_shortread, envs/dx_shortread.yml).

Data (SHORTREAD below; homologous_worse inventory): HG03516 ATAC and RNA (PRJNA1130678, 2 libraries each), HG002
OMNI-ATAC of GIAB EpiQC lab 1 (PRJNA200694, 3 replicates of several runs) and RNA-seq of pure HG002 (SRP293279,
0S_100Ctrl 1-3). Replicates are libraries (runs of one library are pooled): real replicates, so the replicate ceiling
is replicate 1 vs replicate 2 (no fiber split).
  download  ENA FASTQ (aria2, env dx_dl; md5-checked) or, when missing, the run from NCBI SRA on S3 (size and
            vdb-validate checked; fasterq-dump), since ENA was slow and corrupted multi-connection transfers
  index     the person's diploid assembly (both haplotypes, the assemblies' contig names, from the 2bit files):
            bowtie2 index (ATAC) and STAR index without annotation (RNA; --genomeSAsparseD 2)
  align     ATAC: fastp (adapters) -> bowtie2 --very-sensitive -X 2000, proper pairs, primary, duplicates removed
            (samtools fixmate / markdup -r). RNA: fastp -> STAR (two-pass off, unannotated splice discovery), primary.
            Both haplotypes are in one index, so a read that matches two copies or two haplotypes equally gets a low
            MAPQ (bowtie2) or MAPQ < 255 (STAR): MAPQ >= 20 marks copy- and haplotype-specific reads.
  count     per haplotype region of the bins (step 17's regions), normal test region and pair copy B (exact aligned
            interval), per replicate, two sums: all primary reads and MAPQ >= 20 reads. ATAC: Tn5 insertion sites
            (read 5' end, +4 forward / -5 reverse). RNA: aligned bp (blocks; introns excluded). Library size: mapped
            primary reads (ATAC: deduplicated) per replicate.
Targets (dataset_utils): ATAC A_atac = log1p(1e6 x insertions / library), RNA A_srna = log1p(1e6 x bp / (128 x
library)); confident where MAPQ >= 20 sums / all >= MAPQ_MIN. Allelic pairs keep both targets (alleles are resolved
by the diploid index, as for Kinnex), but only bins with MAPQ >= 20 reads are informative.
Outputs ($DATA/v2/shortread/<ind>/: fastq, index, bam, temporary); ($DATA/v2/modalities/{atac,srna}/): <hap>.npz
(region "<region_id>|reps" (replicates x 2 x bins)), pairs_<ind>.npz ("<pair_uid>|reps"), normal_<hap>.npz,
<ind>.info.tsv (replicate, runs, library size, ETag-free ENA md5s checked).
Release 6.0.0: also HG00621, HG00741, HG01952, HG01978 (PRJNA1130678, 2 libraries each). As run for 6.0.0, HG002 and
HG03516 were counted from the replicate BAMs the 22-person build (releases 2.0.0-5.0.0) had made with this script
(linked read-only; download, index and align skipped for them). That build is not kept, so here every person goes
through all four stages (the BAMs depend only on the reads and the person's assembly).
Usage: python 53_shortread.py <download|index|align|count> <individual> [threads]
"""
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

B = dx2.BIN
ARIA2 = Path.home() / "miniforge3" / "envs" / "dx_dl" / "bin" / "aria2c"   # envs/dx_dl.yml
SHORTREAD = {   # individual -> modality -> replicate -> runs
    "HG03516": {"atac": {"rep1": ["SRR29673611"], "rep2": ["SRR29673610"]},
                "srna": {"rep1": ["SRR29673603"], "rep2": ["SRR29673602"]}},
    "HG002": {"atac": {"rep1": ["SRR13051143", "SRR13051270", "SRR13051272"],
                       "rep2": ["SRR13051108", "SRR13051119", "SRR13051267"],
                       "rep3": ["SRR13051075", "SRR13051086", "SRR13051097"]},
              "srna": {"rep1": ["SRR13086642"], "rep2": ["SRR13086641"], "rep3": ["SRR13086640"]}},
}
# release 6.0.0: the 4 ONT Fiber-seq LCLs of PRJNA1130678 (replicates as in the ENA run titles)
SHORTREAD.update({
    "HG00621": {"atac": {"rep1": ["SRR29673619"], "rep2": ["SRR29673618"]},
                "srna": {"rep1": ["SRR29673621"], "rep2": ["SRR29673620"]}},
    "HG00741": {"atac": {"rep1": ["SRR29673617"], "rep2": ["SRR29673616"]},
                "srna": {"rep1": ["SRR29673609"], "rep2": ["SRR29673608"]}},
    "HG01952": {"atac": {"rep1": ["SRR29673615"], "rep2": ["SRR29673614"]},
                "srna": {"rep1": ["SRR29673607"], "rep2": ["SRR29673606"]}},
    "HG01978": {"atac": {"rep1": ["SRR29673613"], "rep2": ["SRR29673612"]},
                "srna": {"rep1": ["SRR29673605"], "rep2": ["SRR29673604"]}},
})


def base(ind):
    return dx2.DATA / "shortread" / ind


def sh(cmd, **kw):
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash", **kw)


def download(ind, threads):
    d = base(ind) / "fastq"
    d.mkdir(parents=True, exist_ok=True)
    for mod, reps in SHORTREAD[ind].items():
        for runs in reps.values():
            for run in runs:
                meta = requests.get("https://www.ebi.ac.uk/ena/portal/api/filereport", timeout=120, params=dict(
                    accession=run, result="read_run", fields="fastq_ftp,fastq_md5", format="tsv")).text.splitlines()[1]
                urls, md5s = meta.split("\t")[1].split(";"), meta.split("\t")[2].split(";")
                files = [(d / Path(u).name, m) for u, m in zip(urls, md5s)]
                if all(f.exists() and subprocess.run(["md5sum", str(f)], capture_output=True,
                                                     text=True).stdout.split()[0] == m for f, m in files):
                    print(ind, mod, run, "present (ENA, md5 checked)", flush=True)
                    continue
                sra_download(run, d, threads)
                print(ind, mod, run, "downloaded (NCBI SRA on S3)", flush=True)


def sra_download(run, d, threads):
    """A run from NCBI's SRA bucket on AWS S3 (ENA's HTTPS gave ~1 GB/h and corrupt multi-connection transfers;
    2026-10-19): aria2 16 connections, size checked against the server's, vdb-validate, then fasterq-dump into
    <run>_1.fastq.gz / <run>_2.fastq.gz (ENA's names), replacing any partial ENA files of the run."""
    url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}"
    sra = d / f"{run}.sra"
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    for attempt in range(3):
        sh(f"rm -f {sra} {sra}.aria2; {ARIA2} -x 16 -s 16 -k 1M -q --file-allocation=none --max-tries=10 "
           f"-d {d} -o {sra.name} {url}")
        if sra.stat().st_size == size and subprocess.run(["vdb-validate", str(sra)], capture_output=True).returncode == 0:
            break
        print(f"{run}: size {sra.stat().st_size} / {size} or vdb-validate failed, attempt {attempt + 1}", flush=True)
    else:
        raise RuntimeError(f"{run}: SRA download failed 3 times")
    sh(f"rm -f {d}/{run}_1.fastq.gz* {d}/{run}_2.fastq.gz*; fasterq-dump --split-files --threads {min(threads, 16)} "
       f"-t {dx2.TMP} -O {d} {sra} && pigz -p {min(threads, 16)} {d}/{run}_1.fastq {d}/{run}_2.fastq && rm {sra}")


def index(ind, threads):
    d = base(ind) / "index"
    d.mkdir(parents=True, exist_ok=True)
    fa = d / "diploid.fa"
    if not (d / "diploid.fa.fai").exists():
        with open(f"{fa}.part", "w") as f:
            for hid in dx2.haps(ind):
                f.write(subprocess.run(["twoBitToFa", str(G.Hap(hid).twobit), "stdout"], capture_output=True,
                                       text=True, check=True).stdout)
        sh(f"mv {fa}.part {fa} && samtools faidx {fa}")
    if not (d / "bowtie2.done").exists():
        sh(f"bowtie2-build --threads {threads} --large-index {fa} {d}/bt2 > {d}/bowtie2-build.log 2>&1 && touch {d}/bowtie2.done")
    if not (d / "star.done").exists():
        (d / "star").mkdir(exist_ok=True)
        sh(f"STAR --runMode genomeGenerate --runThreadN {threads} --genomeDir {d}/star --genomeFastaFiles {fa} "
           f"--genomeSAsparseD 2 --genomeSAindexNbases 14 --limitGenomeGenerateRAM 180000000000 "
           f"--outFileNamePrefix {d}/star_ > {d}/star-build.log 2>&1 && touch {d}/star.done")
    print(ind, "indexes built", flush=True)


def fastqs(ind, run):
    d = base(ind) / "fastq"
    return sorted(d.glob(f"{run}_1.fastq.gz")), sorted(d.glob(f"{run}_2.fastq.gz"))


def align(ind, threads):
    d, ix = base(ind) / "bam", base(ind) / "index"
    d.mkdir(parents=True, exist_ok=True)
    for mod, reps in SHORTREAD[ind].items():
        for rep, runs in reps.items():
            out = d / f"{mod}_{rep}.bam"
            if (d / f"{mod}_{rep}.bam.bai").exists():
                continue
            parts = []
            for run in runs:
                (r1,), (r2,) = fastqs(ind, run)
                t1, t2 = d / f"{run}_1.trim.fq.gz", d / f"{run}_2.trim.fq.gz"
                sh(f"fastp -w {min(threads, 16)} -i {r1} -I {r2} -o {t1} -O {t2} --detect_adapter_for_pe "
                   f"-j {d}/{run}.fastp.json -h /dev/null 2> {d}/{run}.fastp.log")
                p = d / f"{run}.bam"
                if mod == "atac":
                    sh(f"bowtie2 --very-sensitive -X 2000 -p {threads} -x {ix}/bt2 -1 {t1} -2 {t2} 2> {d}/{run}.bt2.log "
                       f"| samtools view -b -f 2 -F 0x904 - | samtools sort -n -@ 8 - | samtools fixmate -m - - "
                       f"| samtools sort -@ 8 -o {p} -")
                else:
                    sh(f"STAR --runThreadN {threads} --genomeDir {ix}/star --readFilesIn {t1} {t2} "
                       f"--readFilesCommand zcat --outSAMtype BAM Unsorted --outFileNamePrefix {d}/{run}_ "
                       f"--outSAMprimaryFlag OneBestScore > {d}/{run}.star.out 2>&1 && "
                       f"samtools view -b -F 0x904 {d}/{run}_Aligned.out.bam | samtools sort -@ 8 -o {p} - && "
                       f"rm {d}/{run}_Aligned.out.bam")
                sh(f"rm -f {t1} {t2}")
                parts.append(str(p))
            merged = d / f"{mod}_{rep}.merged.bam"
            sh(f"samtools merge -f -@ 8 {merged} {' '.join(parts)} && rm {' '.join(parts)}")
            if mod == "atac":
                sh(f"samtools markdup -r -@ 8 {merged} {out} 2> {d}/{mod}_{rep}.markdup.log && rm {merged}")
            else:
                sh(f"mv {merged} {out}")
            sh(f"samtools index -@ 8 {out}")
            print(ind, mod, rep, "aligned", flush=True)


def events(bam, contig, start, end, mod):
    """Primary reads overlapping [start, end): (starts, ends, q20) of intervals (RNA: aligned blocks; ATAC: 1 bp
    insertion sites), region coordinates."""
    s, e, q = [], [], []
    if contig not in bam.references:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
    for a in bam.fetch(contig, start, end):
        if a.is_secondary or a.is_supplementary or a.is_unmapped:
            continue
        hi = a.mapping_quality >= 20
        if mod == "atac":
            x = a.reference_end - 5 if a.is_reverse else a.reference_start + 4
            if start <= x < end:
                s.append(x - start); e.append(x - start + 1); q.append(hi)
        else:
            for bs, be in a.get_blocks():
                s.append(bs - start); e.append(be - start); q.append(hi)
    return np.array(s, np.int64), np.array(e, np.int64), np.array(q, bool)


def per_bin(L, s, e, q):
    nb = -(-L // B)
    out = np.zeros((2, nb))
    s, e = np.clip(s, 0, L), np.clip(e, 0, L)
    k = e > s
    s, e, q = s[k], e[k], q[k]
    if not len(s):
        return out
    b0, b1 = s // B, (e - 1) // B
    n = b1 - b0 + 1
    rep = np.repeat(np.arange(len(s)), n)
    bins = b0[rep] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    bp = (np.minimum(e[rep], (bins + 1) * B) - np.maximum(s[rep], bins * B)).astype(np.float64)
    out[0] = np.bincount(bins, weights=bp, minlength=nb)[:nb]
    out[1] = np.bincount(bins[q[rep]], weights=bp[q[rep]], minlength=nb)[:nb]
    return out


def count(ind, threads):
    reg = regions_all(ind)
    sample = pd.read_csv(dx2.NORMAL / "test_sample.tsv", sep="\t")
    pairs, bm = pairs_all(ind)
    bmg = {k: g for k, g in bm.groupby("pair_uid")}
    regi = reg.set_index(["hap", "region_id"])
    for mod, reps in SHORTREAD[ind].items():
        od = dx2.DATA / "modalities" / mod
        od.mkdir(parents=True, exist_ok=True)
        bams = {rep: pysam.AlignmentFile(str(base(ind) / "bam" / f"{mod}_{rep}.bam")) for rep in reps}
        lib = {rep: int(sum(s.mapped for s in b.get_index_statistics())) for rep, b in bams.items()}
        for hid in dx2.haps(ind):
            arrays, narr = {}, {}
            for r in reg[reg.hap == hid].itertuples():
                L = int(r.end - r.start)
                arrays[f"{r.region_id}|reps"] = np.stack([per_bin(L, *events(b, r.contig, int(r.start), int(r.end), mod))
                                                          for b in bams.values()]).astype(np.float32)
            for r in sample[sample.hap == hid].itertuples():
                L = int(r.end - r.start)
                narr[f"{r.region}|reps"] = np.stack([per_bin(L, *events(b, r.contig, int(r.start), int(r.end), mod))
                                                     for b in bams.values()]).astype(np.float32)
            np.savez(od / f"{hid.replace('#', '_')}.npz", **arrays)
            np.savez(od / f"normal_{hid.replace('#', '_')}.npz", **narr)
        pout = {}
        for (hap_b, b_), pg in pairs.groupby(["hap_b", "b"]):
            r = regi.loc[(hap_b, b_)]
            ev = [events(bb, r.contig, int(r.start), int(r.end), mod) for bb in bams.values()]
            for p in pg.itertuples():
                m = bmg[p.pair_uid]
                lo, hi = m.b_lo.values, m.b_hi.values
                reps_ = []
                for s, e, q in ev:
                    o = np.zeros((2, len(lo)))
                    if len(s):
                        o[0] = PT._interval_sums(s, e, lo, hi)
                        if q.any():
                            o[1] = PT._interval_sums(s[q], e[q], lo, hi)
                    reps_.append(o)
                pout[f"{p.pair_uid}|reps"] = np.stack(reps_).astype(np.float32)
        np.savez(od / f"pairs_{ind}.npz", **pout)
        pd.DataFrame([dict(individual=ind, modality=mod, replicate=rep, runs=",".join(reps[rep]), library=lib[rep])
                      for rep in reps]).to_csv(od / f"{ind}.info.tsv", sep="\t", index=False)
        print(ind, mod, "counted:", lib, flush=True)


if __name__ == "__main__":
    step, ind = sys.argv[1], sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    dict(download=download, index=index, align=align, count=count)[step](ind, threads)
