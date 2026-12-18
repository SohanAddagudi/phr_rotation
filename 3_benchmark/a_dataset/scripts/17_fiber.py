"""Step 17: Fiber-seq truth of one person's duplicated regions and unique allelic loci.

  a  (env hw_fiber) homologous_worse stage 3 steps 1-2 unchanged: CRAM slice of every region (duplicated regions,
     step 11, plus unique allelic loci, step 16), `ft extract`, per-bin truth per haplotype (FIRE %, depth, CpG 5mC,
     20 fiber splits x 4 quarters).
  b  (env dx2) copy-B truth over the exact interval aligned to each copy-A bin, for every paralogous (step 12) and
     allelic (step 16) pair, with pairtruth.py (identical to homologous_worse step 4, memory-light), and per-bin
     read placement (fraction of fiber bases from MAPQ >= 20 / >= 1 reads, mean MAPQ; dupli_pred step 3 logic).
  (pairtruth.py was checked equal to homologous_worse step 4 on v1 data; that check was removed with v1.)
  The slice (a) is cut without decoding threads, one contig at a time in parallel (unthreaded_slice): with `-@`,
  `samtools view -M -L` (1.21) on the ONT CRAMs dropped ultra-long reads that start 40-130 kb before a region
  (found by the step 46 check, release 6.0.0; e.g. 37,144 vs 37,152 reads on one contig, the same BED). The PacBio
  slices of releases 2.0.0-5.0.0 matched phase D exactly, so they are unaffected.
Outputs ($DATA/v2): truthregions/<ind>/regions.tsv, fiberseq/<ind>/..., truth/<hap>/fiberseq.npz,
truth/pairs/<ind>.npz, bins/mapq/<hap>.npz
Usage: python 17_fiber.py a <individual> [threads] | b <individual>
"""
import importlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import dx2
from v2io import pairs_all, regions_all

dx2.use_hw("03_truth")
import config as C3  # noqa: E402  (homologous_worse stage 3 parameters; data root redirected to v2)
import genomes as G  # noqa: E402

TRUTHREG = dx2.DATA / "truthregions"
SLICE_JOBS = 8                     # contigs sliced at a time (one decoding thread each)


def unthreaded_slice(run):
    """subprocess.run for homologous_worse step 1: its one `samtools view -M -L regions.bed` call becomes one call per
    contig (same arguments but no -@, a BED of that contig's regions), merged into the requested BAM; every other
    call as is."""
    def wrapped(cmd, *a, **kw):
        if not (cmd[:2] == ["samtools", "view"] and "-M" in cmd and "-L" in cmd):
            return run(cmd, *a, **kw)
        bed = cmd[cmd.index("-L") + 1]
        o = cmd.index("-o") + 1
        out = cmd[o]
        b = pd.read_csv(bed, sep="\t", header=None)
        parts = []
        for k, (contig, g) in enumerate(b.groupby(0, sort=False)):
            pbed, pbam = f"{out}.{k}.bed", f"{out}.{k}.bam"
            g.to_csv(pbed, sep="\t", header=False, index=False)
            c = list(cmd)
            c[cmd.index("-L") + 1], c[o] = pbed, pbam
            j = c.index("-@")
            del c[j:j + 2]
            parts.append((c, pbed, pbam))
        with ThreadPoolExecutor(SLICE_JOBS) as ex:
            list(ex.map(lambda p: run(p[0], *a, **kw), parts))
        threads = cmd[cmd.index("-@") + 1]
        r = run(["samtools", "merge", "-f", "-@", threads, "-o", out, *[p[2] for p in parts]], *a, **kw)
        for _, pbed, pbam in parts:
            os.remove(pbed)
            os.remove(pbam)
        return r
    return wrapped


def step_a(ind, threads):
    TRUTHREG.joinpath(ind).mkdir(parents=True, exist_ok=True)
    regions_all(ind).to_csv(TRUTHREG / ind / "regions.tsv", sep="\t", index=False)
    C3.REGIONS = TRUTHREG
    S1 = importlib.import_module("01_fiber_slices")
    S1.subprocess.run = unthreaded_slice(subprocess.run)
    S2 = importlib.import_module("02_fiber_truth")
    S1.run(ind, threads)
    if not all((C3.TRUTH / h / "fiberseq.npz").exists() for h in dx2.haps(ind)):
        S2.run(ind)


def pair_truth(ind, pairs, bm, regions, extract, out_path):
    import pairtruth as PT
    S2 = importlib.import_module("02_fiber_truth")
    fib = S2.load_fibers(extract)
    rng = np.random.default_rng(C3.SEED)
    assign = rng.integers(0, 4, size=(C3.N_SPLITS, len(fib)))       # identical to homologous_worse steps 2 and 4
    by_contig = {}
    for i, f in enumerate(fib):
        by_contig.setdefault(f[0], []).append(i)
    idx = {c: np.array(v)[np.argsort([fib[i][1] for i in v])] for c, v in by_contig.items()}
    st = {c: np.array([fib[i][1] for i in v]) for c, v in idx.items()}
    maxlen = max(f[2] - f[1] for f in fib)
    bmg = {k: g for k, g in bm.groupby("pair_uid")}
    regions = regions.set_index(["hap", "region_id"])
    out = {}
    for (hap_b, b), pg in pairs.groupby(["hap_b", "b"]):
        h = G.Hap(hap_b)
        r = regions.loc[(hap_b, b)]
        c, r0, L = h.fire_contig(r.contig), int(r.start), int(r.end - r.start)
        sel = np.zeros(0, dtype=np.int64)
        if c in idx:
            lo, hi = np.searchsorted(st[c], r0 - maxlen), np.searchsorted(st[c], r0 + L)
            cand = idx[c][lo:hi]
            sel = cand[np.array([fib[i][2] > r0 for i in cand], dtype=bool)] if len(cand) else cand
        tracks = PT.region_tracks(fib, sel, assign, r0, L)
        a_sel = assign[:, sel]
        for p in pg.itertuples():
            m = bmg[p.pair_uid]
            blo, bhi = np.clip(m.b_lo.values, 0, L), np.clip(m.b_hi.values, 0, L)
            sums = PT.pair_sums(tracks, a_sel, blo, bhi, C3.N_SPLITS)
            out[f"{p.pair_uid}|full"] = sums[0].astype(np.float32)
            q = sums[1:].reshape(C3.N_SPLITS, 4, 4, len(m))
            out[f"{p.pair_uid}|q"] = np.clip(np.rint(q), 0, 65535).astype(np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    return out


def mapq(ind, regions):
    import pysam
    bam = pysam.AlignmentFile(str(dx2.DATA / "fiberseq" / ind / "slice.bam"))
    refs = set(bam.references)
    d = dx2.DATA / "bins" / "mapq"
    d.mkdir(parents=True, exist_ok=True)
    for hap, rg in regions.groupby("hap"):
        h = G.Hap(hap)
        out = {}
        for r in rg.itertuples():
            L = int(r.end - r.start)
            nb = -(-L // dx2.BIN)
            c = h.fire_contig(r.contig)
            cov = np.zeros((4, L + 1))
            if c in refs:
                for a in bam.fetch(c, int(r.start), int(r.end)):
                    if a.is_secondary or a.is_supplementary or a.is_unmapped:
                        continue
                    s, e = max(a.reference_start - r.start, 0), min(a.reference_end - r.start, L)
                    if e <= s:
                        continue
                    q = a.mapping_quality
                    for k, inc in enumerate((1.0, float(q >= 1), float(q >= 20), float(q))):
                        if inc:
                            cov[k, s] += inc
                            cov[k, e] -= inc
            per_bp = np.cumsum(cov[:, :L], axis=1)
            edges = np.arange(0, nb + 1) * dx2.BIN
            cs = np.concatenate([np.zeros((4, 1)), np.cumsum(per_bp, axis=1)], axis=1)
            sums = cs[:, np.minimum(edges[1:], L)] - cs[:, edges[:-1]]
            with np.errstate(invalid="ignore", divide="ignore"):
                tot = np.where(sums[0] > 0, sums[0], np.nan)
                out[r.region_id] = np.stack([sums[2] / tot, sums[1] / tot, sums[3] / tot]).astype(np.float32)
        np.savez(d / f"{hap}.npz", **out)


def step_b(ind):
    out = dx2.DATA / "truth" / "pairs" / f"{ind}.npz"
    reg = regions_all(ind)
    if not out.exists():
        pairs, bm = pairs_all(ind)
        pair_truth(ind, pairs, bm, reg, dx2.DATA / "fiberseq" / ind / "extract.tsv.gz", out)
        print(ind, "pair truth:", len(pairs), "pairs", flush=True)
    if not all((dx2.DATA / "bins" / "mapq" / f"{h}.npz").exists() for h in dx2.haps(ind)):
        mapq(ind, reg)
        print(ind, "mapq done", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "a":
        step_a(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif mode == "b":
        step_b(sys.argv[2])
