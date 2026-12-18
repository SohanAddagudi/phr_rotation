"""Stage 1, step 3: download the verified, region-independent data.

Per included genome haplotype (genome_selection.tsv, tiers R and N): assembly FASTA (+fai, gzi,
md5-verified), 2bit, chrom.sizes, SD calls, RepeatMasker, chromAlias, chains to CHM13 and
GRCh38, T2T-chromosome table, genes. Global: hg38 blacklist and Umap, FIRE union peaks, CRAM
indexes. Per-fiber CRAM slices are fetched in stage 3, once regions exist.

Resumable: a file is skipped if it exists with the recorded size (and md5 where one is
published). Every file is logged with source, size and md5 in downloads.tsv (hw_paths.INVENTORY).
Destinations: assemblies in hw_paths.GENOMES; everything else in hw_paths.HW_DATA (reference/, fiberseq/,
methylation/), from where 10_setup.py links the CRAM indexes and the CHM13 CRAM into the build.
HG002: genome.2bit, chrom.sizes, chromAlias.txt and source.tsv of hg002v1.1 were made by an earlier project from the
HPRC PanSN FASTA (md5 in source.tsv) and linked here; they are kept in hw_paths.GENOMES/HG002.{1,2}, so only HG002's
annotation files and chains are fetched (the linking step, link_hg002, was removed with the earlier project's data).
Usage: python 03_acquire.py [--genomes G1,G2] [--dry-run] [--jobs 8]
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hw_paths as C  # noqa: E402

RES = C.INVENTORY
T = C.HPRC_TABLE_DIR
GDIR = C.GENOMES
REF = C.HW_DATA / "reference"
LOG = RES / "downloads.tsv"
MIN_FREE_TB = 5.0


def https(u):
    return u.replace("s3://human-pangenomics", C.HPRC_S3_HTTPS)


def md5sum(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def logged_md5():
    """{path: (size, md5)} from earlier runs, so unchanged files are not re-hashed."""
    if not LOG.exists():
        return {}
    d = pd.read_csv(LOG, sep="\t", dtype=str).dropna(subset=["md5"])
    return {p: (int(s), m) for p, s, m in zip(d.path, d["size"], d.md5)}


KNOWN = {}


def fetch(url, dest, expect_md5=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, timeout=60, allow_redirects=True)
    head.raise_for_status()
    size = int(head.headers.get("Content-Length", -1))
    etag = head.headers.get("ETag", "").strip('"')
    if dest.exists() and dest.stat().st_size == size:
        status = "exists"
    else:
        part = dest.with_suffix(dest.suffix + ".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                shutil.copyfileobj(r.raw, f, length=1 << 22)
        if part.stat().st_size != size:
            raise IOError(f"size mismatch {url}: {part.stat().st_size} != {size}")
        part.rename(dest)
        status = "downloaded"
    known = KNOWN.get(str(dest))
    m = known[1] if status == "exists" and known and known[0] == size else md5sum(dest)
    if expect_md5 and m != expect_md5:
        dest.unlink()
        raise IOError(f"md5 mismatch {url}: {m} != {expect_md5}")
    return dict(url=url, path=str(dest), size=size, etag=etag, md5=m,
                md5_expected=expect_md5 or "", status=status)


def hap_files(ind, hap):
    """(url, dest, md5 or None) for one HPRC haplotype."""
    asm = pd.read_csv(T / "assemblies_release2_v1.0.index.csv")
    a = asm[(asm.sample_id == ind) & (asm.haplotype == hap)].iloc[0]
    g = GDIR / f"{ind}.{hap}"
    exp = requests.get(https(a.assembly_md5), timeout=60).text.split()[0]
    out = [(https(a.assembly), g / "genome.fa.gz", exp),
           (https(a.assembly_fai), g / "genome.fa.gz.fai", None),
           (https(a.assembly_gzi), g / "genome.fa.gz.gzi", None)]
    for table, name in (("segdups_hprc_r2_v1.1.index.csv", "segdups.bed"),
                        ("repeat_masker_bed_hprc_r2_v1.0.index.csv", "rmsk.bed"),
                        ("chrom_alias_hprc_r2_v1.0.index.csv", "chromAlias.txt"),
                        ("chains_to_chm13_mc_hprc_r2_v1.0.index.csv", "to_chm13.chain.gz"),
                        ("chains_to_grch38_mc_hprc_r2_v1.0.index.csv", "to_grch38.chain.gz"),
                        ("t2t_sequences_hprc_r2_v1.0.index.csv", "t2t_chromosomes.tsv"),
                        ("cat_genes_hprc_r2_v1.3.index.csv", "genes.gff3.gz")):
        t = pd.read_csv(T / table)
        t = t[(t.sample_id == ind) & (t.haplotype == hap)]
        if len(t) != 1:
            raise ValueError(f"{ind}.{hap}: {len(t)} rows in {table}")
        out.append((https(t.location.iloc[0]), g / name, None))
    return out, a.assembly_name


def hg002_files():
    base = f"{C.HPRC_S3_HTTPS}/T2T/HG002/assemblies/annotation"
    out_dl = [(f"{base}/segdups/hg002v1.1.SDs.013025.bed", GDIR / "HG002.shared/segdups.bed", None),
              (f"{base}/repeatmasker/hg002v1.1.paternal.bb", GDIR / "HG002.1/rmsk.bb", None),
              (f"{base}/repeatmasker/hg002v1.1.maternal.bb", GDIR / "HG002.2/rmsk.bb", None),
              (f"{base}/JHULiftoff/v0.6/hg002.v1.1.loff.v0.6.pat.gff.gz", GDIR / "HG002.1/genes.gff3.gz", None),
              (f"{base}/JHULiftoff/v0.6/hg002.v1.1.loff.v0.6.mat.gff.gz", GDIR / "HG002.2/genes.gff3.gz", None)]
    for table, name in (("chains_to_chm13_mc_hprc_r2_v1.0.index.csv", "to_chm13.chain.gz"),
                        ("chains_to_grch38_mc_hprc_r2_v1.0.index.csv", "to_grch38.chain.gz")):
        t = pd.read_csv(T / table)
        for hap in (1, 2):
            out_dl.append((https(t[(t.sample_id == "HG002") & (t.haplotype == hap)].location.iloc[0]),
                           GDIR / f"HG002.{hap}" / name, None))
    return out_dl


def global_files():
    k = C.FIRE_BUCKET
    return [
        ("https://github.com/Boyle-Lab/Blacklist/raw/master/lists/hg38-blacklist.v2.bed.gz", REF / "hg38-blacklist.v2.bed.gz", None),
        ("https://bismap.hoffmanlab.org/raw/hg38/k36.umap.bed.gz", REF / "hg38.k36.umap.bed.gz", None),
        ("https://bismap.hoffmanlab.org/raw/hg38/k100.umap.bed.gz", REF / "hg38.k100.umap.bed.gz", None),
        (f"{k}/public/HPRCv2/FIRE-peaks/peaks-asm.bed.gz", REF / "fire_peaks/peaks-asm.bed.gz", None),
        (f"{k}/public/HPRCv2/FIRE-peaks/peaks-asm.bed.gz.tbi", REF / "fire_peaks/peaks-asm.bed.gz.tbi", None),
        (f"{k}/public/HPRCv2/FIRE-peaks/union-peaks-README.md", REF / "fire_peaks/union-peaks-README.md", None),
        # CHM13_DSA = CHM13 fibers aligned to T2T-CHM13v2.0 (the 'CHM13' folder is aligned to hg38: not usable)
        (f"{k}/public/FIRE/broadly-consented/CHM13_DSA/CHM13_DSA-fire-v0.1-filtered.cram", C.HW_DATA / "fiberseq/CHM13/CHM13_DSA-fire-v0.1-filtered.cram", None),
        (f"{k}/public/FIRE/broadly-consented/CHM13_DSA/CHM13_DSA-fire-v0.1-filtered.cram.crai", C.HW_DATA / "fiberseq/CHM13/CHM13_DSA-fire-v0.1-filtered.cram.crai", None),
        (f"{k}/public/FIRE/broadly-consented/CHM13_DSA/trackHub-v0.1/bb/unreliable-coverage-regions.bb", C.HW_DATA / "fiberseq/CHM13/unreliable-coverage-regions.bb", None),
        (f"{C.HPRC_S3_HTTPS}/T2T/CHM13/assemblies/annotation/regulation/chm13v2.0_CHM13_CpG_ont_guppy3.6.0_nanopolish0.13.2.bw", C.HW_DATA / "methylation/CHM13/ont_CpG.bw", None),
        (f"{C.HPRC_S3_HTTPS}/T2T/HG002/assemblies/annotation/methylation/HG002v1.1.ONT_Guppy6.3.8_5mC.winnowmap_modkit_5mC_CpG_v1.0.bw", C.HW_DATA / "methylation/HG002/ont_5mC.bw", None),
    ]


def crai_files(selection):
    fs = pd.read_csv(RES / "fire_samples.tsv", sep="\t")
    out = []
    for _, g in selection.iterrows():
        if g.tier not in ("R", "N1", "N2", "N3") or g.individual == "CHM13":
            continue
        sample = "HG002" if g.individual == "HG002" else g.platform.split("(")[1].rstrip(")")
        s = fs[fs["sample"] == sample].iloc[0]
        out.append((f"{C.FIRE_BUCKET}/public/HPRCv2/FIRE-bams/{s.dsa_cram}.crai",
                    C.HW_DATA / f"fiberseq/{g.individual}/{s.dsa_cram}.crai", None))
    return out


def post_genome(g):
    """2bit + chrom.sizes from the FASTA (idempotent)."""
    fa, tb = g / "genome.fa.gz", g / "genome.2bit"
    if not tb.exists():
        subprocess.run(["faToTwoBit", str(fa), str(tb)], check=True)
    cs = g / "chrom.sizes"
    if not cs.exists():
        fai = pd.read_csv(g / "genome.fa.gz.fai", sep="\t", header=None, usecols=[0, 1])
        fai.to_csv(cs, sep="\t", header=False, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    free_tb = shutil.disk_usage(C.DATA).free / 1e12
    print(f"free space on data root: {free_tb:.1f} TB", flush=True)
    if free_tb < MIN_FREE_TB:
        sys.exit(f"less than {MIN_FREE_TB} TB free: stop and propose deletions first")

    sel = pd.read_csv(RES / "genome_selection.tsv", sep="\t")
    sel = sel[sel.include & sel.tier.isin(["R", "N1", "N2", "N3"])]
    if a.genomes:
        sel = sel[sel.genome.isin(a.genomes.split(","))]

    jobs, names = list(global_files()) + crai_files(sel), {}
    local_rows = []
    for _, g in sel.iterrows():
        if g.individual == "CHM13":
            continue
        if g.individual == "HG002":
            jobs += hg002_files()
            continue
        for hap in (1, 2):
            fl, name = hap_files(g.individual, hap)
            names[f"{g.individual}.{hap}"] = name
            jobs += fl
    est = 0
    print(f"{len(jobs)} files to check", flush=True)
    if a.dry_run:
        for u, d, _ in jobs:
            print(u, "->", d)
        return

    KNOWN.update(logged_md5())
    rows, errors = local_rows, []
    with ThreadPoolExecutor(a.jobs) as ex:
        fut = {ex.submit(fetch, u, d, m): u for u, d, m in jobs}
        for f in as_completed(fut):
            try:
                r = f.result()
                rows.append(r)
                est += r["size"]
                print(r["status"], r["path"], flush=True)
            except Exception as e:  # noqa: BLE001
                errors.append(dict(url=fut[f], error=str(e)))
                print("ERROR", fut[f], e, flush=True)
    for gname in names:
        post_genome(GDIR / gname)
    for gname, an in names.items():
        (GDIR / gname / "assembly_name.txt").write_text(an + "\n")
    log = pd.DataFrame(rows)
    if LOG.exists():
        log = pd.concat([pd.read_csv(LOG, sep="\t"), log]).drop_duplicates("path", keep="last")
    log.sort_values("path").to_csv(LOG, sep="\t", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(RES / "download_errors.tsv", sep="\t", index=False)
        sys.exit(f"{len(errors)} downloads failed; see {RES / 'download_errors.tsv'}")
    print(f"done: {len(rows)} files, {est / 1e9:.1f} GB checked", flush=True)


if __name__ == "__main__":
    main()
