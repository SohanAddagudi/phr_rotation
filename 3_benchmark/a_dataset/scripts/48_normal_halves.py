"""Step 48 (release 4.0.0): fiber pseudo-replicates (split halves) of the normal test regions of one person.

Release 3.0.0 built the normal regions from the phase D per-base tracks (step 40), which sum over fibers, so normal bins
had no split halves (the bins tables get theirs from step 17's per-fiber truth). This step re-reads the person's FIRE
CRAM (the one steps 17 and 40 used; checked by URL and ETag) over each region of the fixed normal test sample
(genomewide/normal/test_sample.tsv), primary alignments only, `ft extract --all`, keeps fibers exactly as steps 17 and
40 (>= FIRE_MIN_MSP MSPs, mean MSP length >= FIRE_MIN_AVE_MSP; a fiber covers its first to last MSP / nucleosome), and
sums per 128 bp bin as step 17 (homologous_worse stage 3 02_fiber_truth.region_sums, unchanged): covered bp, FIRE bp,
methylated CpG calls, CpG calls, at full depth and per fiber split x quarter (N_SPLITS = 20 splits, every fiber assigned
to one of 4 quarters at random; halves = quarters {0, 1} vs {2, 3}). Fibers are sorted by name; each region has its own
generator (seed [SEED, region number in the test sample]), so a region's split does not depend on the others.
Check (the step fails otherwise): the full-depth sums equal the region's step 40 track sums (k, n, mc, mn) in every bin.
Outputs ($DATA/v2/genomewide/normal/halves/): <hap>.npz with, per region, "<region>|q" (N_SPLITS x 4 quarters x 4 sums
x 896 bins, uint16, clipped at 65535) and "<region>|full" (4 x 896, int64); <ind>.check.tsv (per region: fibers, reads,
bins, max |difference| to the tracks per sum, quarter sums clipped).
Usage: python 48_normal_halves.py <individual> [workers]
"""
import importlib
import importlib.util
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

import dx2

dx2.use_hw("03_truth")
import config as C3  # noqa: E402  (homologous_worse stage 3: FIRE filters, CRAM sources, N_SPLITS, CPG_MIN_ML)
import genomes as G  # noqa: E402

S2 = importlib.import_module("02_fiber_truth")          # ints(), region_sums(): step 17's parser and bin sums
T40 = importlib.import_module("40_tracks")              # reference(), run_cmd(), safe(): step 40's CRAM access
_spec = importlib.util.spec_from_file_location("dataset_utils", dx2.OUT / "dataset_utils.py")   # the released copy
du = importlib.util.module_from_spec(_spec)                                    # (its tracks link resolves)
_spec.loader.exec_module(du)
OUT = dx2.NORMAL / "halves"
COLS = ["fiber", "sam_flag", "msp_lengths", "fire", "ref_msp_starts", "ref_msp_lengths", "ref_nuc_starts",
        "ref_nuc_lengths", "ref_5mC", "5mC_qual"]
SUMS = ["n", "k", "mc", "mn"]                           # region_sums order: covered bp, FIRE bp, methylated, CpG calls


def parse(path):
    """`ft extract --all` table -> fibers as step 17's load_fibers (primary, FIRE filters, sorted by name), region
    coordinates added by the caller."""
    d = pd.read_csv(path, sep="\t", usecols=COLS, dtype=str).rename(
        columns={"5mC_qual": "cpg_qual", "ref_5mC": "ref_cpg"})
    d = d[(d.sam_flag.astype(int) & 0x900) == 0].sort_values("fiber").reset_index(drop=True)
    fib = []
    for r in d.itertuples(index=False):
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
        f_ok = (ms >= 0) & (fq > 0)
        cp, cq = S2.ints(r.ref_cpg), S2.ints(r.cpg_qual)
        keep = cp >= 0
        fib.append((int(s[ok].min()), int(e[ok].max()), ms[f_ok], (ms + mlr)[f_ok], cp[keep], cq[keep]))
    return fib, len(d)


def one_region(job):
    k, reg, ind, cram, crai, ref = job
    reg = SimpleNamespace(**reg)
    h = G.Hap(reg.hap)
    tmp = dx2.TMP / "normal_halves"
    tmp.mkdir(parents=True, exist_ok=True)
    stem = tmp / T40.safe(reg.region)
    bam, ext = f"{stem}.bam", f"{stem}.tsv"
    fc = f"{h.fire_contig(reg.contig)}:{int(reg.start) + 1}-{int(reg.end)}"
    src = [cram, crai] if cram.startswith("http") else [cram]
    flag = ["-X"] if cram.startswith("http") else []
    T40.run_cmd(["samtools", "view", "-T", str(ref), *flag, "-F", "0x900", "-b", "-o", bam, *src, fc], cwd=dx2.TMP)
    T40.run_cmd([str(dx2.FT_BIN), "extract", "-t", "2", "--all", ext, bam])
    fib, reads = parse(ext)
    subprocess.run(["rm", "-f", bam, ext], check=True)
    r0, L = int(reg.start), int(reg.end - reg.start)
    fibers = [(None, s - r0, e - r0, fs - r0, fe - r0, cp - r0, cq) for s, e, fs, fe, cp, cq in fib]
    assign = np.random.default_rng([dx2.SEED, k]).integers(0, 4, size=(dx2.N_SPLITS, len(fibers)))
    nb, full, q = S2.region_sums(L, fibers, assign)
    tr = du.Tracks()
    track = np.stack([x.reshape(-1, dx2.BIN).sum(1) for x in
                      tr.window(reg.hap, reg.contig, r0, int(reg.end), tracks=("n", "k", "mc", "mn"))])
    diff = np.abs(np.rint(full).astype(np.int64) - track.astype(np.int64)).max(1)
    row = dict(region=reg.region, hap=reg.hap, fibers=len(fibers), reads=reads, bins=nb,
               **{f"maxdiff_{s}": int(d) for s, d in zip(SUMS, diff)}, q_clipped=bool((q > 65535).any()))
    return reg.region, reg.hap, np.clip(np.rint(q), 0, 65535).astype(np.uint16), np.rint(full).astype(np.int64), row


def run(ind, workers):
    chk = OUT / f"{ind}.check.tsv"
    if chk.exists():
        print(ind, "exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(dx2.NORMAL / "test_sample.tsv", sep="\t")
    sample["k"] = np.arange(len(sample))
    mine = sample[sample.individual == ind]
    cram, crai, _ = C3.fire_source(ind)
    etag = requests.head(cram, timeout=60).headers.get("ETag", "").strip('"') if cram.startswith("http") else ""
    sl = pd.read_csv(dx2.DATA / "fiberseq" / ind / "slice_info.tsv", sep="\t").iloc[0]
    if sl.cram != cram or str(sl.etag if pd.notna(sl.etag) else "") != etag:
        raise RuntimeError(f"{ind}: CRAM {cram} ({etag}) is not the one steps 17 / 40 used ({sl.cram}, {sl.etag})")
    ref = T40.reference(ind)
    jobs = [(int(r["k"]), r, ind, cram, crai, ref) for r in mine.to_dict("records")]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(one_region, jobs))
    rows = pd.DataFrame([r[4] for r in res])
    bad = rows[(rows[[f"maxdiff_{s}" for s in SUMS]] > 0).any(axis=1) | rows.q_clipped]
    if len(bad):
        rows.to_csv(OUT / f"{ind}.check.failed.tsv", sep="\t", index=False)
        raise RuntimeError(f"{ind}: {len(bad)} regions differ from the step 40 tracks or clip:\n{bad.to_string()}")
    for hap in sorted(set(r[1] for r in res)):
        arrays = {}
        for region, hp, q, full, _ in res:
            if hp == hap:
                arrays[f"{region}|q"], arrays[f"{region}|full"] = q, full
        np.savez(OUT / f"{T40.safe(hap)}.npz.part.npz", **arrays)
        subprocess.run(["mv", str(OUT / f"{T40.safe(hap)}.npz.part.npz"), str(OUT / f"{T40.safe(hap)}.npz")], check=True)
    rows.to_csv(chk, sep="\t", index=False)
    print(rows.groupby("hap")[["fibers", "reads", "bins"]].sum().to_string(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
