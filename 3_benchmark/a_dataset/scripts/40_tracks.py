"""Step 40: per-base Fiber-seq counts of one person's haplotypes, genome-wide (phase D: binomial targets, base resolution).

Every contig of each haplotype assigned to chr1-22/X (dx2.chrom_contigs: any length, so every region and allelic locus
is covered) is read from the person's FIRE CRAM (the source of step 17: diploid-assembly alignment over HTTPS by region
with the downloaded index; CHM13: local CRAM), primary alignments only, then `ft extract -s --all` per fiber. Fibers
are kept exactly as in step 17 (homologous_worse stage 3): >= FIRE_MIN_MSP MSPs with mean MSP length >=
FIRE_MIN_AVE_MSP; a fiber covers its annotated span (first to last MSP / nucleosome). Per base:
  n      fibers covering the base
  k      of those, fibers whose FIRE element (MSP with a nonzero FIRE quality) covers the base   (k <= n)
  n_q20  fibers covering the base from reads with MAPQ >= 20
  mc     CpG 5mC calls at the base that are methylated (ML >= CPG_MIN_ML; ft extract keeps ML >= 125)
  mn     all CpG 5mC calls at the base
Summed over a 128 bp bin, k and n are step 17's FIRE bp and covered bp (step 43 checks this on every bin), so
FIRE % = 100 k / n and depth = n / 128 of the existing targets.
Each contig is counted in its own process (TRACK_WORKERS at a time); the parts are then written per haplotype as one
bigWig per dense track (k, n, n_q20: integer values covering every base, zeros included) and one table of CpG calls
(cpg.parquet: contig, pos, mc, mn for bases with calls; any other base has 0), read back and checked against the
parts (per-tile sums), and the parts are deleted.
2 kb tile sums (TILE, from position 0 of each contig) are kept for the genome-wide table (step 44).
Outputs ($DATA/v2/tracks/): <hap>/{k,n,n_q20}.bw, <hap>/cpg.parquet, <hap>/tiles.parquet, <ind>.info.tsv
Usage: python 40_tracks.py <individual>
"""
import importlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyBigWig
import requests

import dx2

dx2.use_hw("03_truth")
import config as C3  # noqa: E402  (homologous_worse stage 3: FIRE filters, CRAM sources)
import genomes as G  # noqa: E402

S2 = importlib.import_module("02_fiber_truth")          # ints(): comma lists -> int arrays (same parser as step 17)
WORK = dx2.TRACKS
TRACKS = ["k", "n", "n_q20", "mc", "mn"]
DENSE = ["k", "n", "n_q20"]
COLS = ["fiber", "sam_flag", "msp_lengths", "fire", "ref_msp_starts", "ref_msp_lengths", "ref_nuc_starts",
        "ref_nuc_lengths", "ref_5mC", "5mC_qual"]


def safe(contig):
    return contig.replace("#", "_").replace("/", "_")


def reference(ind):
    """CRAM decoding reference, as step 17a (homologous_worse stage 3 step 1) builds it."""
    if ind == "CHM13":
        return dx2.TMP / "chm13_hs1.fa"
    if ind == "HG002":
        return dx2.DATA / "fiberseq" / ind / "dsa.fa"
    return dx2.DATA / "fiberseq" / ind / "dsa.fa.gz"


def run_cmd(cmd, tries=3, **kw):
    for t in range(tries):
        r = subprocess.run(cmd, **kw)
        if r.returncode == 0:
            return
        time.sleep(30 * (t + 1))
    raise RuntimeError(f"failed {tries}x: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}")


def count_fibers(stream, mapq, L):
    """Per-base difference arrays (n, k, n_q20) and CpG call counts (mc, mn) from an `ft extract --all` stream."""
    d = {t: np.zeros(L + 1, np.int32) for t in DENSE}               # int32 keeps a 250 Mb contig at ~5 GB
    mc, mn = np.zeros(L, np.int32), np.zeros(L, np.int32)
    n_kept = n_seen = 0
    for ch in pd.read_csv(stream, sep="\t", usecols=COLS, dtype=str, chunksize=20_000):
        ch = ch.rename(columns={"ref_5mC": "ref_cpg", "5mC_qual": "cpg_qual"})
        cs, ce, q20, fs, fe, cp, cm = [], [], [], [], [], [], []
        for r in ch.itertuples(index=False):
            n_seen += 1
            if int(r.sam_flag) & 0x900:
                continue
            ml = S2.ints(r.msp_lengths)
            if len(ml) < C3.FIRE_MIN_MSP or ml.mean() < C3.FIRE_MIN_AVE_MSP:
                continue
            ms, mlr, fq = S2.ints(r.ref_msp_starts), S2.ints(r.ref_msp_lengths), S2.ints(r.fire)
            ns, nl = S2.ints(r.ref_nuc_starts), S2.ints(r.ref_nuc_lengths)
            s = np.concatenate([ms, ns])
            e = np.concatenate([ms + mlr, ns + nl])
            ok = s >= 0
            if not ok.any():
                continue
            n_kept += 1
            cs.append(s[ok].min())
            ce.append(e[ok].max())
            q20.append(mapq.get(r.fiber, 0) >= 20)
            f_ok = (ms >= 0) & (fq > 0)
            fs.append(ms[f_ok])
            fe.append((ms + mlr)[f_ok])
            p, q = S2.ints(r.ref_cpg), S2.ints(r.cpg_qual)
            keep = p >= 0
            cp.append(p[keep])
            cm.append(q[keep] >= C3.CPG_MIN_ML)
        if not cs:
            continue
        cs, ce, q20 = np.clip(cs, 0, L), np.clip(ce, 0, L), np.array(q20, bool)
        np.add.at(d["n"], cs, 1)
        np.add.at(d["n"], ce, -1)
        np.add.at(d["n_q20"], cs[q20], 1)
        np.add.at(d["n_q20"], ce[q20], -1)
        fs, fe = np.clip(np.concatenate(fs), 0, L), np.clip(np.concatenate(fe), 0, L)
        np.add.at(d["k"], fs, 1)
        np.add.at(d["k"], fe, -1)
        cp, cm = np.concatenate(cp), np.concatenate(cm)
        inr = cp < L
        np.add.at(mn, cp[inr], 1)
        np.add.at(mc, cp[inr & cm], 1)
    v = {t: np.cumsum(d[t][:L], dtype=np.int32) for t in DENSE}
    v["mc"], v["mn"] = mc, mn
    return v, n_seen, n_kept


def rle(x):
    """Runs of equal values: starts, ends, values (int32 positions, contigs < 2^31)."""
    if not len(x):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    idx = np.flatnonzero(np.diff(x)) + 1
    st = np.r_[0, idx]
    return st, np.r_[idx, len(x)], x[st]


def count_contig(job):
    ind, hid, contig, fc, L, cram, crai, ref = job
    part = WORK / hid / "parts" / f"{safe(contig)}.npz"
    if part.exists():
        z = np.load(part)
        return dict(hap=hid, contig=contig, length=L, reads=int(z["reads"]), fibers_seen=int(z["seen"]),
                    fibers_kept=int(z["kept"]))
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = dx2.TMP / "tracks"
    tmp.mkdir(parents=True, exist_ok=True)
    bam = tmp / f"{hid}.{safe(contig)}.bam"
    src = [cram, crai] if cram.startswith("http") else [cram]
    flag = ["-X"] if cram.startswith("http") else []
    run_cmd(["samtools", "view", "-@", "2", "-T", str(ref), *flag, "-F", "0x900", "-b", "-o", f"{bam}.part",
             *src, fc], cwd=dx2.TMP)
    subprocess.run(["mv", f"{bam}.part", str(bam)], check=True)
    mq = subprocess.run(f"samtools view {bam} | cut -f1,5", shell=True, check=True, capture_output=True, text=True,
                        executable="/bin/bash").stdout
    mapq = {}
    for line in mq.splitlines():
        name, q = line.split("\t")
        mapq[name] = int(q)
    p = subprocess.Popen([str(dx2.FT_BIN), "extract", "-s", "-t", "2", "--all", "-", str(bam)],
                         stdout=subprocess.PIPE, text=True)
    v, seen, kept = count_fibers(p.stdout, mapq, L)
    if p.wait() != 0:
        raise RuntimeError(f"ft extract failed: {hid} {contig}")
    if seen > len(mapq):
        raise RuntimeError(f"{hid} {contig}: {seen} extracted fibers vs {len(mapq)} reads")
    bam.unlink()
    out = dict(reads=len(mapq), seen=seen, kept=kept)
    for t in DENSE:
        st, en, val = rle(v[t])
        out.update({f"{t}_st": st.astype(np.int32), f"{t}_en": en.astype(np.int32), f"{t}_v": val.astype(np.int32)})
    pos = np.flatnonzero(v["mn"] > 0)
    out.update(cpg_pos=pos.astype(np.int32), mc=v["mc"][pos].astype(np.int32), mn=v["mn"][pos].astype(np.int32))
    ts = np.arange(0, L, dx2.TILE)
    tiles = {t: np.add.reduceat(v[t], ts, dtype=np.int64) for t in TRACKS}
    tiles["cov_bp"] = np.add.reduceat((v["n"] > 0).astype(np.int64), ts)
    out.update({f"tile_{t}": x for t, x in tiles.items()})
    np.savez(f"{part}.part.npz", **out)
    subprocess.run(["mv", f"{part}.part.npz", str(part)], check=True)
    return dict(hap=hid, contig=contig, length=L, reads=len(mapq), fibers_seen=seen, fibers_kept=kept)


def write_hap(hid, contigs):
    """Parts of one haplotype -> bigWigs, CpG table, tile table; read back and compare; delete the parts."""
    od = dx2.TRACKS / hid
    od.mkdir(parents=True, exist_ok=True)
    h = G.Hap(hid)
    cc = h.contig_chrom()
    parts = {c: np.load(WORK / hid / "parts" / f"{safe(c)}.npz") for c, _ in contigs}
    header = [(c, int(L)) for c, L in contigs]
    for t in DENSE:
        bw = pyBigWig.open(str(od / f"{t}.bw.part"), "w")
        bw.addHeader(header, maxZooms=10)
        for c, L in contigs:
            z = parts[c]
            st, en, val = z[f"{t}_st"], z[f"{t}_en"], z[f"{t}_v"]
            for i in range(0, len(st), 1_000_000):
                j = slice(i, i + 1_000_000)
                bw.addEntries(np.array([c] * len(st[j])), st[j].astype(np.int64), ends=en[j].astype(np.int64),
                              values=val[j].astype(np.float64))
        bw.close()
        subprocess.run(["mv", str(od / f"{t}.bw.part"), str(od / f"{t}.bw")], check=True)
    cpg = pd.concat([pd.DataFrame({"contig": c, "pos": parts[c]["cpg_pos"], "mc": parts[c]["mc"].astype(np.uint16),
                                   "mn": parts[c]["mn"].astype(np.uint16)}) for c, _ in contigs], ignore_index=True)
    if len(cpg) and max(int(parts[c]["mn"].max(initial=0)) for c, _ in contigs) > 65535:
        raise RuntimeError(f"{hid}: CpG call count above uint16")
    cpg["contig"] = cpg.contig.astype("category")
    cpg.to_parquet(od / "cpg.parquet.part", index=False, row_group_size=1_000_000, compression="zstd")
    subprocess.run(["mv", str(od / "cpg.parquet.part"), str(od / "cpg.parquet")], check=True)
    # read back: every contig's per-tile sums from the written files equal the parts' tile sums
    for t in DENSE:
        bw = pyBigWig.open(str(od / f"{t}.bw"))
        for c, L in contigs:
            x = np.nan_to_num(bw.values(c, 0, int(L), numpy=True)).astype(np.int64)
            if not np.array_equal(np.add.reduceat(x, np.arange(0, L, dx2.TILE)), parts[c][f"tile_{t}"]):
                raise RuntimeError(f"{hid} {c} {t}: bigWig read-back differs from counts")
        bw.close()
    back = pd.read_parquet(od / "cpg.parquet")
    for c, L in contigs:
        g = back[back.contig == c]
        tile = g.pos.to_numpy(np.int64) // dx2.TILE
        nt = len(np.arange(0, L, dx2.TILE))
        for t in ("mc", "mn"):
            if not np.array_equal(np.bincount(tile, weights=g[t].to_numpy(np.int64), minlength=nt).astype(np.int64),
                                  parts[c][f"tile_{t}"]):
                raise RuntimeError(f"{hid} {c} {t}: CpG table read-back differs from counts")
    tiles = []
    for c, L in contigs:
        z = parts[c]
        ts = np.arange(0, L, dx2.TILE)
        tiles.append(pd.DataFrame({"hap": hid, "contig": c, "chrom": cc.get(c, ""), "start": ts,
                                   "end": np.minimum(ts + dx2.TILE, L), **{t: z[f"tile_{t}"] for t in TRACKS},
                                   "cov_bp": z["tile_cov_bp"]}))
    pd.concat(tiles, ignore_index=True).to_parquet(WORK / hid / "tiles.parquet", index=False)
    for z in parts.values():
        z.close()                                                   # NFS: an open file cannot be removed cleanly
    for c, _ in contigs:
        (WORK / hid / "parts" / f"{safe(c)}.npz").unlink()
    (WORK / hid / "parts").rmdir()


def run(ind):
    info_f = WORK / f"{ind}.info.tsv"
    if info_f.exists():
        print(ind, "exists", flush=True)
        return
    cram, crai, _ = C3.fire_source(ind)
    ref = reference(ind)
    etag = requests.head(cram, timeout=60).headers.get("ETag", "").strip('"') if cram.startswith("http") else ""
    sl = pd.read_csv(dx2.DATA / "fiberseq" / ind / "slice_info.tsv", sep="\t").iloc[0]
    if sl.cram != cram or str(sl.etag if pd.notna(sl.etag) else "") != etag:
        raise RuntimeError(f"{ind}: CRAM {cram} ({etag}) is not the one step 17 used ({sl.cram}, {sl.etag})")
    jobs, by_hap = [], {}
    for hid in dx2.haps(ind):
        h = G.Hap(hid)
        sizes = h.sizes()
        cs = [(c, int(sizes[c])) for c in dx2.chrom_contigs(h)]
        by_hap[hid] = cs
        jobs += [(ind, hid, c, h.fire_contig(c), L, cram, crai, str(ref)) for c, L in cs]
    jobs.sort(key=lambda j: -j[4])                                  # longest first
    with ProcessPoolExecutor(dx2.TRACK_WORKERS) as ex:
        rows = list(ex.map(count_contig, jobs))
    for hid, cs in by_hap.items():
        pd_ = WORK / hid / "parts"
        if pd_.exists() and any(pd_.glob("*.npz")):
            write_hap(hid, cs)
        elif pd_.exists():
            pd_.rmdir()
    info = pd.DataFrame(rows).assign(individual=ind, cram=cram, etag=etag)
    info.to_csv(info_f, sep="\t", index=False)
    print(info.groupby("hap")[["length", "reads", "fibers_seen", "fibers_kept"]].sum().to_string(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
