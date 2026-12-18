"""Stage 1, step 1: inventory of genotype-matched Fiber-seq (FIRE) data.

For every sample folder in the Stergachis lab HPRCv2 FIRE release, record its track files, its
per-fiber CRAM, and whether the contigs of its FIRE bigWig match the person's own HPRC release-2
assembly (both haplotypes), contig by contig, name and length. Reads only listings, bigWig headers
(remote) and .fai files; downloads nothing large.

Output (hw_paths.INVENTORY): fire_samples.tsv, fire_files.tsv
"""
import io
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pyBigWig
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hw_paths as C  # noqa: E402

BUCKET = "https://s3.kopah.uw.edu/stergachis"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
OUT = C.INVENTORY


def s3_list(prefix, delimiter="/", base=BUCKET):
    """List keys and common prefixes under prefix (handles pagination)."""
    keys, prefixes, token = [], [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        r = requests.get(base, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        ns = NS if root.tag.startswith("{") else {}
        q = (lambda t: f"s3:{t}") if ns else (lambda t: t)
        for c in root.findall(q("Contents"), ns):
            keys.append({
                "key": c.find(q("Key"), ns).text,
                "size": int(c.find(q("Size"), ns).text),
                "etag": c.find(q("ETag"), ns).text.strip('"'),
                "last_modified": c.find(q("LastModified"), ns).text,
            })
        for p in root.findall(q("CommonPrefixes"), ns):
            prefixes.append(p.find(q("Prefix"), ns).text)
        trunc = root.find(q("IsTruncated"), ns)
        if trunc is not None and trunc.text == "true":
            token = root.find(q("NextContinuationToken"), ns).text
        else:
            return keys, prefixes


def fai_lengths(s3_uri):
    url = s3_uri.replace("s3://human-pangenomics", C.HPRC_S3_HTTPS)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), sep="\t", header=None, usecols=[0, 1])
    return dict(zip(df[0], df[1]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    asm = pd.read_csv(C.HPRC_TABLE_DIR / "assemblies_release2_v1.0.index.csv")
    _, folders = s3_list("public/HPRCv2/FIRE-tracks/")
    bam_keys, _ = s3_list("public/HPRCv2/FIRE-bams/", delimiter=None)
    bams = {k["key"].split("/")[-1]: k for k in bam_keys}

    files, rows = [], []
    for f in sorted(folders):
        name = f.rstrip("/").split("/")[-1]
        m = re.match(r"^(?P<ind>[A-Z]+\d+)(?:_(?P<ps>PS\d+|PM\d+)_(?P<plat>PacBio|ONT))?$", name)
        ind, ps, plat = m["ind"], m["ps"], m["plat"]
        keys, _ = s3_list(f, delimiter=None)
        for k in keys:
            files.append({"sample": name, **k})
        bw = [k for k in keys if k["key"].endswith("all.percent.accessible.bw")]
        row = {"sample": name, "individual": ind, "ps_id": ps, "platform": plat or "PacBio(HG002 deep)",
               "n_track_files": len(keys),
               "percent_accessible_bw": bw[0]["key"] if bw else None}
        # per-fiber CRAMs for this sample folder
        dsa = [b for b in bams if b.startswith(name + ".dsa.cram") and b.endswith(".cram")]
        row["dsa_cram"] = dsa[0] if dsa else None
        row["dsa_cram_gb"] = round(bams[dsa[0]]["size"] / 1e9, 1) if dsa else None
        row["dsa_crai"] = (dsa[0] + ".crai") in bams if dsa else False
        if bw:
            b = pyBigWig.open(f"{BUCKET}/{bw[0]['key']}")
            chroms = b.chroms()
            b.close()
            row["bw_n_contigs"] = len(chroms)
            row["bw_contig_example"] = next(iter(chroms))
            for hap in (1, 2):
                a = asm[(asm.sample_id == ind) & (asm.haplotype == hap)]
                if a.empty:
                    row[f"hap{hap}_assembly"] = None
                    row[f"hap{hap}_match"] = "no_r2_assembly"
                    continue
                a = a.iloc[0]
                fai = fai_lengths(a.assembly_fai)
                bwh = {k: v for k, v in chroms.items() if k in fai}
                same_len = sum(fai[k] == v for k, v in bwh.items())
                row[f"hap{hap}_assembly"] = a.assembly_name
                row[f"hap{hap}_n_fai"] = len(fai)
                row[f"hap{hap}_n_shared"] = len(bwh)
                row[f"hap{hap}_n_same_len"] = same_len
                row[f"hap{hap}_match"] = ("exact" if len(bwh) == len(fai) == same_len
                                          else "partial" if same_len else "none")
        print(name, {k: row.get(k) for k in ("hap1_match", "hap2_match", "dsa_cram_gb")}, flush=True)
        rows.append(row)
    pd.DataFrame(files).to_csv(OUT / "fire_files.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(OUT / "fire_samples.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
