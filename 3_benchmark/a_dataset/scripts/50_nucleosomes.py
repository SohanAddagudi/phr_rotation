"""Step 50 (release 5.0.0): Fiber-seq nucleosome occupancy of one person, copy-resolved, with the FIRE fiber splits.

The FIRE truth (step 17) kept only covered bp, FIRE bp and CpG calls per bin. Nucleosomes come from the same fibers:
`ft extract --all` gives each fiber's nucleosome intervals. This step re-cuts step 17's slice (the person's FIRE CRAM,
checked by URL and ETag, regions.bed of step 17, multi-region iterator, primary alignments), keeps fibers exactly as
step 17 (homologous_worse stage 3 02_fiber_truth: FIRE filters, sorted by name) and reuses its split assignment
(generator SEED over all kept fibers: 20 splits x 4 quarters), so nucleosome halves share the FIRE halves' fibers.
Sums per bin, at full depth and per split x quarter:
  regions (copy A, step 17's per-region bins)  covered bp, nucleosome bp
  pairs   (copy B over the exact aligned interval of each bin-map row, as 17_fiber.pair_truth)  the same
  normal  test regions (step 48's per-region streaming and generator [SEED, region number])  the same
Checks (the step fails otherwise): the slice has step 17's read count; recomputed covered and FIRE bp equal step 17's
region truth and pair truth (full and every split x quarter) and step 48's normal sums, so fibers and splits are the
same. Target (dataset_utils): nucleosome occupancy = log1p(100 nucleosome bp / covered bp).
Outputs ($DATA/v2/modalities/nuc/): <hap>.npz (region "<region_id>|full" (2 x bins), "|q" (20 x 4 x 2 x bins)),
pairs_<ind>.npz (pair "<pair_uid>|full", "|q"), normal_<hap>.npz (normal region "|full", "|q"); <ind>.check.tsv.
Usage: python 50_nucleosomes.py <individual> [threads]
"""
import importlib
import subprocess
import sys

import numpy as np
import pandas as pd
import requests

import dx2
from v2io import pairs_all, regions_all

dx2.use_hw("03_truth")
import config as C3  # noqa: E402
import genomes as G  # noqa: E402

S2 = importlib.import_module("02_fiber_truth")
T40 = importlib.import_module("40_tracks")
H48 = importlib.import_module("48_normal_halves")
import pairtruth as PT  # noqa: E402

OUT = dx2.DATA / "modalities" / "nuc"
# People whose re-cut slice holds more reads than step 17's (its multi-region iterator missed long reads starting far
# upstream of a region; release 2.1.0 corrected the affected bins, corrections/bins_2.1.0.tsv). Their split assignment
# cannot match step 17's (it runs over all fibers), so their nucleosome halves use the re-cut's own split (seed SEED)
# and the check is on full-depth sums: FIRE covered / FIRE bp must equal step 17's except in at most MAX_DIFF_BINS of
# the bins (those the extra reads cover).
RESLICE_EXCEPTIONS = {"HG02717": "step 17's slice missed long reads starting 6-13 kb upstream of AL00688 (2.1.0)"}
MAX_DIFF_BINS = 0.001


def load_fibers_nuc(path):
    """step 17's load_fibers, unchanged in what it keeps and in order, plus each fiber's nucleosome intervals:
    returns fib (as load_fibers: contig, start, end, FIRE starts, FIRE ends, CpG pos, CpG ML) and nuc [(starts, ends)]."""
    cols = ["#ct", "st", "en", "fiber", "sam_flag", "msp_lengths", "fire", "ref_msp_starts", "ref_msp_lengths",
            "ref_nuc_starts", "ref_nuc_lengths", "ref_5mC", "5mC_qual"]
    d = pd.read_csv(path, sep="\t", usecols=cols, dtype=str).rename(
        columns={"#ct": "ct", "5mC_qual": "cpg_qual", "ref_5mC": "ref_cpg"})
    d = d[(d.sam_flag.astype(int) & 0x900) == 0].sort_values("fiber").reset_index(drop=True)
    fib, nuc = [], []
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
        fib.append((r.ct, int(s[ok].min()), int(e[ok].max()), ms[f_ok], (ms + mlr)[f_ok], cp[keep], cq[keep]))
        n_ok = ns >= 0
        nuc.append((ns[n_ok], (ns + nl)[n_ok]))
    return fib, nuc


def as_nuc(fib, nuc):
    """Fibers with their nucleosome intervals in the FIRE slot: step 17's sums then count nucleosome bp."""
    return [(f[0], f[1], f[2], n[0], n[1], f[5], f[6]) for f, n in zip(fib, nuc)]


def slice_extract(ind, threads):
    """Re-cut step 17's slice and extract it (temporary files)."""
    fs = dx2.DATA / "fiberseq" / ind
    sl = pd.read_csv(fs / "slice_info.tsv", sep="\t").iloc[0]
    cram, crai, _ = C3.fire_source(ind)
    etag = requests.head(cram, timeout=60).headers.get("ETag", "").strip('"') if cram.startswith("http") else ""
    if sl.cram != cram or str(sl.etag if pd.notna(sl.etag) else "") != etag:
        raise RuntimeError(f"{ind}: CRAM {cram} ({etag}) is not step 17's ({sl.cram}, {sl.etag})")
    tmp = dx2.TMP / "nuc" / ind
    tmp.mkdir(parents=True, exist_ok=True)
    bam, ext = tmp / "slice.bam", tmp / "extract.tsv.gz"
    if not ext.exists():
        src = [cram, crai] if cram.startswith("http") else [cram]
        flag = ["-X"] if cram.startswith("http") else []
        T40.run_cmd(["samtools", "view", "-@", str(threads), "-T", str(T40.reference(ind)), *flag, "-M", "-L",
                     str(fs / "regions.bed"), "-F", "0x900", "-b", "-o", str(bam), *src], cwd=dx2.TMP)
        n = int(subprocess.run(["samtools", "view", "-c", str(bam)], capture_output=True, text=True,
                               check=True).stdout)
        if n != int(sl.n_reads) and not (ind in RESLICE_EXCEPTIONS and n > int(sl.n_reads)):
            raise RuntimeError(f"{ind}: re-cut slice has {n} reads, step 17 had {sl.n_reads}")
        (tmp / "n_reads.txt").write_text(f"{n} {sl.n_reads}\n")
        T40.run_cmd([str(dx2.FT_BIN), "extract", "-t", str(threads), "--all", str(ext) + ".part.gz", str(bam)])
        subprocess.run(["mv", str(ext) + ".part.gz", str(ext)], check=True)
        bam.unlink()
    return ext, tmp


def index(fib):
    by_contig = {}
    for i, f in enumerate(fib):
        by_contig.setdefault(f[0], []).append(i)
    idx = {c: np.array(v)[np.argsort([fib[i][1] for i in v])] for c, v in by_contig.items()}
    st = {c: np.array([fib[i][1] for i in v]) for c, v in idx.items()}
    return idx, st, max(f[2] - f[1] for f in fib)


def select(fib, idx, st, maxlen, c, r0, L):
    if c not in idx:
        return np.zeros(0, dtype=np.int64)
    lo, hi = np.searchsorted(st[c], r0 - maxlen), np.searchsorted(st[c], r0 + L)
    cand = idx[c][lo:hi]
    return cand[np.array([fib[i][2] > r0 for i in cand], dtype=bool)] if len(cand) else cand


def run(ind, threads):
    chk = OUT / f"{ind}.check.tsv"
    if chk.exists():
        print(ind, "exists", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ext, tmp = slice_extract(ind, threads)
    fib, nuc = load_fibers_nuc(ext)
    fibn = as_nuc(fib, nuc)
    assign = np.random.default_rng(C3.SEED).integers(0, 4, size=(C3.N_SPLITS, len(fib)))
    exact = ind not in RESLICE_EXCEPTIONS
    diff_bins, all_bins = 0, 0
    idx, st, maxlen = index(fib)
    checks = []
    # copy A: step 17's per-region bins
    reg = regions_all(ind)
    for hid, g in reg.groupby("hap"):
        h = G.Hap(hid)
        truth = np.load(dx2.DATA / "truth" / hid / "fiberseq.npz")
        arrays = {}
        for r in g.itertuples():
            c, r0, L = h.fire_contig(r.contig), int(r.start), int(r.end - r.start)
            sel = select(fib, idx, st, maxlen, c, r0, L)
            fibers = [(None, fib[i][1] - r0, fib[i][2] - r0, fib[i][3] - r0, fib[i][4] - r0, fib[i][5] - r0, fib[i][6])
                      for i in sel]
            nbs = [(None, fibn[i][1] - r0, fibn[i][2] - r0, fibn[i][3] - r0, fibn[i][4] - r0, fibn[i][5] - r0,
                    fibn[i][6]) for i in sel]
            _, full_f, q_f = S2.region_sums(L, fibers, assign[:, sel])
            all_bins += full_f.shape[1]
            _, full_n, q_n = S2.region_sums(L, nbs, assign[:, sel])
            ref_q = truth[f"{r.region_id}|q"].astype(np.int64)
            got = np.clip(np.rint(q_f), 0, 65535).astype(np.int64)
            if exact:
                ok, ndiff = np.array_equal(got[:, :, :2], ref_q[:, :, :2]), 0
            else:
                ref_full = ref_q[0].sum(0)[:2]                         # full depth = sum of one split's quarters
                ndiff = int((np.rint(full_f[:2]).astype(np.int64) != ref_full).any(0).sum())
                diff_bins += ndiff
                ok = True
            checks.append(dict(part="region", key=f"{hid}|{r.region_id}", fibers=len(sel), equal=ok, diff_bins=ndiff))
            if not ok:
                raise RuntimeError(f"{ind} {hid} {r.region_id}: recomputed FIRE sums differ from step 17")
            arrays[f"{r.region_id}|full"] = np.rint(full_n[:2]).astype(np.int64)
            arrays[f"{r.region_id}|q"] = np.clip(np.rint(q_n[:, :, :2]), 0, 65535).astype(np.uint16)
        np.savez(OUT / f"{T40.safe(hid)}.npz", **arrays)
        print(ind, hid, len(g), "regions", flush=True)
    # copy B: exact aligned intervals, as 17_fiber.pair_truth
    pairs, bm = pairs_all(ind)
    ptruth = np.load(dx2.DATA / "truth" / "pairs" / f"{ind}.npz")
    bmg = {k: g for k, g in bm.groupby("pair_uid")}
    regi = reg.set_index(["hap", "region_id"])
    out = {}
    for (hap_b, b), pg in pairs.groupby(["hap_b", "b"]):
        h = G.Hap(hap_b)
        r = regi.loc[(hap_b, b)]
        c, r0, L = h.fire_contig(r.contig), int(r.start), int(r.end - r.start)
        sel = select(fib, idx, st, maxlen, c, r0, L)
        tr_f = PT.region_tracks(fib, sel, assign, r0, L)
        tr_n = PT.region_tracks(fibn, sel, assign, r0, L)
        a_sel = assign[:, sel]
        for p in pg.itertuples():
            m = bmg[p.pair_uid]
            blo, bhi = np.clip(m.b_lo.values, 0, L), np.clip(m.b_hi.values, 0, L)
            sf = PT.pair_sums(tr_f, a_sel, blo, bhi, C3.N_SPLITS)
            sn = PT.pair_sums(tr_n, a_sel, blo, bhi, C3.N_SPLITS)
            qf = np.clip(np.rint(sf[1:].reshape(C3.N_SPLITS, 4, 4, len(m))), 0, 65535).astype(np.int64)
            if exact:
                ok = (np.array_equal(qf[:, :, :2], ptruth[f"{p.pair_uid}|q"].astype(np.int64)[:, :, :2])
                      and np.allclose(sf[0][:2], ptruth[f"{p.pair_uid}|full"][:2], rtol=1e-5, atol=0.5))
            else:
                d = ~np.isclose(sf[0][:2], ptruth[f"{p.pair_uid}|full"][:2], rtol=1e-5, atol=0.5).all(0)
                diff_bins += int(d.sum())
                ok = True
            if not ok:
                raise RuntimeError(f"{ind} {p.pair_uid}: recomputed copy-B FIRE sums differ from step 17")
            out[f"{p.pair_uid}|full"] = sn[0][:2].astype(np.float32)
            out[f"{p.pair_uid}|q"] = np.clip(np.rint(sn[1:].reshape(C3.N_SPLITS, 4, 4, len(m))[:, :, :2]), 0,
                                             65535).astype(np.uint16)
    np.savez(OUT / f"pairs_{ind}.npz", **out)
    if not exact and diff_bins > MAX_DIFF_BINS * all_bins:
        raise RuntimeError(f"{ind}: {diff_bins} bins differ from step 17 at full depth (> {MAX_DIFF_BINS} of {all_bins})")
    checks.append(dict(part="pairs", key=ind, fibers=len(fib), equal=True, diff_bins=diff_bins))
    if not exact:
        print(f"{ind}: exception ({RESLICE_EXCEPTIONS[ind]}): own split; {diff_bins} of {all_bins} region bins + "
              f"copy-B rows differ from step 17 at full depth", flush=True)
    print(ind, len(pairs), "pairs", flush=True)
    # normal test regions: step 48's streaming and generator, nucleosome bp in the FIRE slot
    sample = pd.read_csv(dx2.NORMAL / "test_sample.tsv", sep="\t")
    sample["k"] = np.arange(len(sample))
    mine = sample[sample.individual == ind]
    cram, crai, _ = C3.fire_source(ind)
    ref = T40.reference(ind)
    for hid, g in mine.groupby("hap"):
        arrays = {}
        z48 = np.load(dx2.NORMAL / "halves" / f"{T40.safe(hid)}.npz")
        for r in g.to_dict("records"):
            q_f, full_f, q_n, full_n = normal_region(r, ind, cram, crai, ref)
            ok = (np.array_equal(q_f, z48[f"{r['region']}|q"].astype(np.int64))
                  and np.array_equal(full_f, z48[f"{r['region']}|full"]))
            if not ok:
                raise RuntimeError(f"{ind} {r['region']}: recomputed normal FIRE sums differ from step 48")
            arrays[f"{r['region']}|full"], arrays[f"{r['region']}|q"] = full_n, q_n
            checks.append(dict(part="normal", key=r["region"], fibers=-1, equal=True))
        np.savez(OUT / f"normal_{T40.safe(hid)}.npz", **arrays)
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    pd.DataFrame(checks).to_csv(chk, sep="\t", index=False)
    print(ind, "done:", sum(c["part"] == "region" for c in checks), "regions,", len(pairs), "pairs,", len(mine),
          "normal regions; FIRE sums", "reproduced exactly" if exact else "checked at full depth (exception)", flush=True)


def normal_region(r, ind, cram, crai, ref):
    """step 48's per-region streaming and split, returning FIRE (check) and nucleosome sums."""
    from types import SimpleNamespace
    reg = SimpleNamespace(**r)
    h = G.Hap(reg.hap)
    tmp = dx2.TMP / "nuc" / ind
    stem = tmp / T40.safe(reg.region)
    bam, ext = f"{stem}.bam", f"{stem}.tsv"
    fc = f"{h.fire_contig(reg.contig)}:{int(reg.start) + 1}-{int(reg.end)}"
    src = [cram, crai] if cram.startswith("http") else [cram]
    flag = ["-X"] if cram.startswith("http") else []
    T40.run_cmd(["samtools", "view", "-T", str(ref), *flag, "-F", "0x900", "-b", "-o", bam, *src, fc], cwd=dx2.TMP)
    T40.run_cmd([str(dx2.FT_BIN), "extract", "-t", "2", "--all", ext, bam])
    fib, _ = H48.parse(ext)
    nucs = nuc_of(ext)
    subprocess.run(["rm", "-f", bam, ext], check=True)
    r0, L = int(reg.start), int(reg.end - reg.start)
    fibers = [(None, s - r0, e - r0, fs - r0, fe - r0, cp - r0, cq) for s, e, fs, fe, cp, cq in fib]
    nbs = [(None, s - r0, e - r0, ns - r0, ne - r0, cp - r0, cq)
           for (s, e, fs, fe, cp, cq), (ns, ne) in zip(fib, nucs)]
    assign = np.random.default_rng([dx2.SEED, int(reg.k)]).integers(0, 4, size=(dx2.N_SPLITS, len(fibers)))
    _, full_f, q_f = S2.region_sums(L, fibers, assign)
    _, full_n, q_n = S2.region_sums(L, nbs, assign)
    return (np.clip(np.rint(q_f), 0, 65535).astype(np.int64), np.rint(full_f).astype(np.int64),
            np.clip(np.rint(q_n[:, :, :2]), 0, 65535).astype(np.uint16), np.rint(full_n[:2]).astype(np.int64))


def nuc_of(path):
    """Nucleosome intervals of the fibers step 48's parse keeps, in the same order."""
    d = pd.read_csv(path, sep="\t", usecols=H48.COLS, dtype=str)
    d = d[(d.sam_flag.astype(int) & 0x900) == 0].sort_values("fiber").reset_index(drop=True)
    out = []
    for r in d.itertuples(index=False):
        ml = S2.ints(r.msp_lengths)
        if len(ml) < C3.FIRE_MIN_MSP or ml.mean() < C3.FIRE_MIN_AVE_MSP:
            continue
        ms, mlr = S2.ints(r.ref_msp_starts), S2.ints(r.ref_msp_lengths)
        ns, nl = S2.ints(r.ref_nuc_starts), S2.ints(r.ref_nuc_lengths)
        if not (np.concatenate([ms, ns]) >= 0).any():
            continue
        ok = ns >= 0
        out.append((ns[ok], (ns + nl)[ok]))
    return out


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
