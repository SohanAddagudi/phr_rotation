"""Stage 2, step 3: regions of one individual, chosen on its first haplotype (CHM13: its only one).

Classes (PROTOCOL.md section 4):
  PH      PHRs of both haplotypes, from the PHR paper's final table (chr1-22, X arms; chrY excluded)
  SD      both copies of SD pairs sampled from the haplotype's own SD calls: fracMatch >= 0.95,
          alignment >= 10 kb, up to SD_PAIRS_PER_STRATUM pairs per identity band x {intra, inter}
          chromosome; copies trimmed to their central SD_MAX_LEN
  ORD     ordinary controls: <= 5% SD, matched to each PH (K_ORD_PHR) and SD region (K_ORD_SD) on
          GC, repeat, gene and TSS density, same length, no reuse
  SDCTRL  SD-matched controls for PHRs: >= 50% covered by 95% SDs, also matched on SD coverage
          and k100 mappability (K_SDCTRL_PHR, no reuse)
  SUB     subtelomere controls for PHRs: inside terminal 500 kb flanks without a PHR (acrocentric
          and chrX ends excluded), also matched on telomere distance (shared pool, reuse allowed)
  PROBE   ordinary probe-training windows (114,688 bp, all k100-mappable, <= 5% SD)
Exclusions for every non-PH, non-SUB window: contigs not on chr1-22/X or < 5 Mb, within 1 Mb of
contig ends, acrocentric first 20 Mb, > 30% satellite, > 1% N, overlap with any PHR or chosen window.
Matching: standardized Euclidean distance on the class's covariates (z-scores over the candidate
pool at that length), nearest first, test regions longest first (prior benchmark's procedure).

Outputs ($DATA/regions/<individual>/): regions_sel.tsv (selection haplotype: all classes),
ph_hap2.tsv (second haplotype's own PHRs), matches.tsv (test region -> control, rank, distance).
Usage: python 03_regions.py <individual> [...]   (or --all)
"""
import sys

import numpy as np
import pandas as pd

import config as C
import genomes as G
from covariates import load_cov, window_covariates

RNG_SEED = C.SEED


# ---------------------------------------------------------------- PHRs
def phr_table():
    t = pd.read_csv(C.PHR_TABLE, sep="\t")
    t = t[t.seq != "seq"].copy()
    for c in ["region_start", "region_end"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    p = t.seq.str.extract(r"^(?P<contig>.+):(?P<fs>\d+)-(?P<fe>\d+)_(?P<chrom>chr[0-9XY]+)_(?P<pq>[pq])arm$")
    assert p.notna().all().all(), "unparsed PHR flank names"
    t = pd.concat([t, p], axis=1)
    t["fs"], t["fe"] = t.fs.astype(int) - 1, t.fe.astype(int)       # 1-based inclusive -> 0-based half-open
    t["arm"] = t.chrom + "_" + t.pq
    return t


def phrs_of(h, t, sizes):
    pre = h.phr_prefix()
    x = t[t.contig.str.startswith(pre)].copy()
    x["contig"] = x.contig.map(h.phr_contig_to_local)
    x = x[x.contig.isin(sizes)]
    flanks = x[["contig", "fs", "fe", "chrom", "arm"]].copy()           # all telomere-anchored 500 kb flanks
    ph = x[(x.region_end > x.region_start) & x.chrom.isin(G.CHROMS)].copy()
    ph["start"] = (ph.fs + ph.region_start).astype(int)
    ph["end"] = (ph.fs + ph.region_end).astype(int)
    ph = ph[~ph.chrom.isin(G.ACRO)]                                       # non-acrocentric arms (as before)
    comm = pd.read_csv(C.COMMUNITIES, sep="\t")
    comm = dict(zip(comm.ChromArm, comm.Community))
    out = pd.DataFrame({"region_id": "PH_" + ph.arm, "contig": ph.contig, "chrom": ph.chrom,
                        "start": ph.start, "end": ph.end, "cls": "PH", "arm": ph.arm,
                        "community": ph.arm.map(comm).fillna("none"), "is_par": ph.chrom.eq("chrX")})
    return out.drop_duplicates("region_id").reset_index(drop=True), flanks


# ---------------------------------------------------------------- exclusion zones
def zone_mask(h, cov, contig, phr_iv):
    """Per-100bp-bin boolean: True = window may not overlap this bin (non-PH classes)."""
    L = h.sizes()[contig]
    b = cov[contig]
    nb = len(b["gc_bp"])
    bad = b["acgt_bp"] < 99                       # bins with >= 2 N (scaffold gaps); satellite is a window rule
    e = C.END_BUFFER // C.COV_BIN
    bad[:e] = True
    bad[max(0, nb - e):] = True
    if h.contig_chrom().get(contig) in G.ACRO:
        bad[:C.ACRO_P_MASK // C.COV_BIN] = True
    for s, en in phr_iv:
        bad[s // C.COV_BIN:-(-en // C.COV_BIN)] = True
    return bad


class Occupied:
    """Bins already taken by chosen windows (per contig)."""

    def __init__(self, nbins):
        self.m = {c: np.zeros(n, dtype=bool) for c, n in nbins.items()}

    def add(self, c, s, e):
        self.m[c][s // C.COV_BIN:-(-e // C.COV_BIN)] = True

    def free(self, c, starts, L):
        cs = np.concatenate([[0], np.cumsum(self.m[c])])
        b0, b1 = starts // C.COV_BIN, -(-(starts + L) // C.COV_BIN)
        return (cs[b1] - cs[b0]) == 0


def blocked(cs_bad, starts, L):
    b0, b1 = starts // C.COV_BIN, -(-(starts + L) // C.COV_BIN)
    return (cs_bad[b1] - cs_bad[b0]) > 0


# ---------------------------------------------------------------- SD pairs
def window_ok(cv):
    """Window-level rules: <= MAX_SAT satellite, <= MAX_N N."""
    return (cv.sat <= C.MAX_SAT) & (cv.n_frac <= C.MAX_N)


def choose_sd_pairs(h, cov, cs, bad_cs, rng):
    sd = h.segdups()
    cc = h.contig_chrom()
    usable = set(h.usable_contigs(C.MIN_CONTIG))
    sd = sd[(sd.frac_match >= C.SD_MIN_ID) & (sd.aln_len >= C.SD_MIN_ALN)
            & sd.chr1.isin(usable) & sd.chr2.isin(usable)].copy()
    # one row per unordered pair
    k1 = sd.chr1 + ":" + sd.s1.astype(str)
    k2 = sd.chr2 + ":" + sd.s2.astype(str)
    sd["key"] = np.where(k1 < k2, k1 + "|" + k2, k2 + "|" + k1)
    sd = sd.drop_duplicates("key")

    def trim(s, e):
        L = e - s
        if L <= C.SD_MAX_LEN:
            return s, e
        m = s + L // 2
        return m - C.SD_MAX_LEN // 2, m + C.SD_MAX_LEN // 2

    rows = []
    for r in sd.itertuples():
        a, b = trim(r.s1, r.e1), trim(r.s2, r.e2)
        if r.chr1 == r.chr2 and a[0] < b[1] and b[0] < a[1]:
            continue                                           # overlapping (tandem) copies
        ok = True
        for c, (s, e) in ((r.chr1, a), (r.chr2, b)):
            if blocked(bad_cs[c], np.array([s]), e - s)[0] or \
                    not window_ok(window_covariates(cs[c], h.sizes()[c], np.array([s]), e - s)).iloc[0]:
                ok = False
        if ok:
            rows.append((r.chr1, a[0], a[1], r.chr2, b[0], b[1], r.frac_match, r.aln_len,
                         "intra" if cc[r.chr1] == cc[r.chr2] else "inter"))
    cand = pd.DataFrame(rows, columns=["c1", "s1", "e1", "c2", "s2", "e2", "frac_match", "aln_len", "sd_type"])
    cand["band"] = pd.cut(cand.frac_match, C.SD_ID_BANDS, right=False, labels=False)
    nb = {c: len(v["gc_bp"]) for c, v in cov.items()}
    occ = Occupied(nb)
    chosen = []
    for (band, typ), g in cand.groupby(["band", "sd_type"]):
        g = g.iloc[rng.permutation(len(g))]
        n = 0
        for r in g.itertuples():
            if n >= C.SD_PAIRS_PER_STRATUM:
                break
            if not (occ.free(r.c1, np.array([r.s1]), r.e1 - r.s1)[0]
                    and occ.free(r.c2, np.array([r.s2]), r.e2 - r.s2)[0]):
                continue
            occ.add(r.c1, r.s1, r.e1)
            occ.add(r.c2, r.s2, r.e2)
            chosen.append(r)
            n += 1
    ch = pd.DataFrame(chosen).drop(columns="Index").reset_index(drop=True)
    ch["pair_id"] = [f"SDP{i + 1:03d}" for i in range(len(ch))]
    reg = []
    for r in ch.itertuples():
        for side, (c, s, e) in (("a", (r.c1, r.s1, r.e1)), ("b", (r.c2, r.s2, r.e2))):
            reg.append(dict(region_id=f"SD_{r.pair_id}{side}", contig=c, chrom=cc[c], start=int(s), end=int(e),
                            cls="SD", pair_id=r.pair_id, sd_type=r.sd_type, sd_pair_id_frac=r.frac_match,
                            sd_band=int(r.band)))
    return pd.DataFrame(reg), cand


# ---------------------------------------------------------------- matched controls
def candidates(h, cov, cs, contigs, L, bad_cs, extra_ok=None, step=None):
    step = step or max(1000, (L // 4) // 1000 * 1000)
    out = []
    for c in contigs:
        size = h.sizes()[c]
        starts = np.arange(0, size - L, step, dtype=np.int64)
        starts = starts[~blocked(bad_cs[c], starts, L)]
        if not len(starts):
            continue
        cv = window_covariates(cs[c], size, starts, L)
        cv.insert(0, "start", starts)
        cv.insert(0, "contig", c)
        out.append(cv[window_ok(cv).values])
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    return d if extra_ok is None else d[extra_ok(d)]


def match(test, pool, on, k, occ, L, reuse=False):
    """k nearest pool windows to one test region (standardized distance)."""
    if pool.empty:
        return []
    if not reuse:
        free = np.ones(len(pool), dtype=bool)
        for c, idx in pool.groupby("contig").groups.items():
            free[pool.index.get_indexer(idx)] = occ.free(c, pool.loc[idx, "start"].values, L)
        pool = pool[free]
    if pool.empty:
        return []
    mu, sd = pool[on].mean(), pool[on].std().replace(0, 1)
    z = (pool[on] - mu) / sd
    zt = (test[on].astype(float) - mu) / sd
    d = np.sqrt(((z - zt) ** 2).sum(1)).sort_values()
    picks = []
    for i in d.index:
        r = pool.loc[i]
        if not reuse:
            if not occ.free(r.contig, np.array([r.start]), L)[0]:
                continue
            occ.add(r.contig, r.start, r.start + L)
        picks.append((r.contig, int(r.start), float(d[i])))
        if len(picks) == k:
            break
    return picks


def run(ind):
    rng = np.random.default_rng(RNG_SEED)
    hid = "CHM13" if ind == "CHM13" else f"{ind}.1"
    h = G.Hap(hid)
    cov, cs = load_cov(hid)
    sizes = h.sizes()
    cc = h.contig_chrom()
    t = phr_table()
    ph, flanks = phrs_of(h, t, sizes)
    allph = t[t.contig.str.startswith(h.phr_prefix()) & (t.region_end > t.region_start)].copy()
    allph["contig"] = allph.contig.map(h.phr_contig_to_local)
    phr_iv = {c: list(zip((g.fs + g.region_start).astype(int), (g.fs + g.region_end).astype(int)))
              for c, g in allph.groupby("contig")}
    contigs = [c for c in h.usable_contigs(C.MIN_CONTIG) if c in cov]
    bad = {c: zone_mask(h, cov, c, phr_iv.get(c, [])) for c in cov}
    bad_cs = {c: np.concatenate([[0], np.cumsum(b)]) for c, b in bad.items()}

    # PH covariates
    phc = pd.concat([window_covariates(cs[r.contig], sizes[r.contig], np.array([r.start]), r.end - r.start)
                     for r in ph.itertuples()], ignore_index=True)
    ph = pd.concat([ph, phc], axis=1)

    sdr, sdcand = choose_sd_pairs(h, cov, cs, bad_cs, rng)
    sdc = pd.concat([window_covariates(cs[r.contig], sizes[r.contig], np.array([r.start]), r.end - r.start)
                     for r in sdr.itertuples()], ignore_index=True)
    sdr = pd.concat([sdr, sdc], axis=1)

    nb = {c: len(v["gc_bp"]) for c, v in cov.items()}
    occ = Occupied(nb)
    for d in (ph, sdr):
        for r in d.itertuples():
            occ.add(r.contig, r.start, r.end)

    regions, matches = [ph, sdr], []
    tests = pd.concat([ph.assign(k_ord=C.K_ORD_PHR), sdr.assign(k_ord=C.K_ORD_SD)], ignore_index=True)
    tests["L"] = tests.end - tests.start
    tests = tests.sort_values("L", ascending=False)

    # ordinary controls for every test region
    n_ord = 0
    for r in tests.itertuples():
        pool = candidates(h, cov, cs, contigs, r.L, bad_cs, lambda d: d.sd_any <= C.ORD_MAX_SD)
        for rank, (c, s, dist) in enumerate(match(pd.Series(r._asdict()), pool, C.MATCH_ON["ordinary"],
                                                  r.k_ord, occ, r.L), 1):
            n_ord += 1
            rid = f"ORD{n_ord:04d}"
            regions.append(pd.DataFrame([dict(region_id=rid, contig=c, chrom=cc[c], start=s, end=s + r.L, cls="ORD")]))
            matches.append((r.region_id, rid, "ORD", rank, dist))

    # SD-matched and subtelomere controls for PHRs
    sub_starts = []
    for f in flanks[~flanks.chrom.isin(G.ACRO | {"chrX", "chrY"})].itertuples():
        sub_starts.append(f)
    n_sdc = 0
    sub_rows = {}
    for r in tests[tests.cls == "PH"].itertuples():
        pool = candidates(h, cov, cs, contigs, r.L, bad_cs, lambda d: d.sd95 >= C.SDCTRL_MIN_SD95)
        for rank, (c, s, dist) in enumerate(match(pd.Series(r._asdict()), pool, C.MATCH_ON["sdctrl"],
                                                  C.K_SDCTRL_PHR, occ, r.L), 1):
            n_sdc += 1
            rid = f"SDC{n_sdc:04d}"
            regions.append(pd.DataFrame([dict(region_id=rid, contig=c, chrom=cc[c], start=s, end=s + r.L, cls="SDCTRL")]))
            matches.append((r.region_id, rid, "SDCTRL", rank, dist))
        # subtelomere: windows inside PHR-free terminal flanks, telomere edge 1-500 kb from the end
        rows = []
        for f in sub_starts:
            size = sizes[f.contig]
            at_start = f.fs < size / 2
            if at_start:
                st = np.arange(C.TEL_SKIP, C.SUBTEL - r.L + 1, 1000, dtype=np.int64)
            else:
                st = size - r.L - np.arange(C.TEL_SKIP, C.SUBTEL - r.L + 1, 1000, dtype=np.int64)
            st = st[(st >= 0) & (st + r.L <= size)]
            if not len(st):
                continue
            ivs = phr_iv.get(f.contig, [])
            ok = np.ones(len(st), dtype=bool)
            for s0, e0 in ivs:
                ok &= ~((st < e0) & (st + r.L > s0))
            st = st[ok]
            if not len(st):
                continue
            cv = window_covariates(cs[f.contig], size, st, r.L)
            cv.insert(0, "start", st)
            cv.insert(0, "contig", f.contig)
            rows.append(cv)
        pool = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        for rank, (c, s, dist) in enumerate(match(pd.Series(r._asdict()), pool, C.MATCH_ON["subtelomere"],
                                                  C.K_SUB_PHR, occ, r.L, reuse=True), 1):
            key = (c, s, r.L)
            if key not in sub_rows:
                sub_rows[key] = f"SUB{len(sub_rows) + 1:04d}"
                regions.append(pd.DataFrame([dict(region_id=sub_rows[key], contig=c, chrom=cc[c], start=s,
                                                  end=s + r.L, cls="SUB")]))
            matches.append((r.region_id, sub_rows[key], "SUB", rank, dist))

    # probe-training windows
    pool = candidates(h, cov, cs, contigs, C.PROBE_LEN, bad_cs,
                      lambda d: (d.sd_any <= C.ORD_MAX_SD) & (d.map_k100 >= 0.99), step=C.PROBE_LEN)
    pool = pool.iloc[rng.permutation(len(pool))]
    n = 0
    for r in pool.itertuples():
        if n >= C.N_PROBE_WINDOWS:
            break
        if not occ.free(r.contig, np.array([r.start]), C.PROBE_LEN)[0]:
            continue
        occ.add(r.contig, r.start, r.start + C.PROBE_LEN)
        n += 1
        regions.append(pd.DataFrame([dict(region_id=f"PRB{n:03d}", contig=r.contig, chrom=cc[r.contig],
                                          start=int(r.start), end=int(r.start + C.PROBE_LEN), cls="PROBE")]))

    reg = pd.concat(regions, ignore_index=True)
    covs = pd.concat([window_covariates(cs[r.contig], sizes[r.contig], np.array([r.start]), r.end - r.start)
                      for r in reg.itertuples()], ignore_index=True)
    reg = pd.concat([reg.drop(columns=[c for c in covs.columns if c in reg.columns]), covs], axis=1)
    reg.insert(0, "hap", hid)
    reg.insert(0, "individual", ind)
    out = C.OUT / ind
    out.mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / "regions_sel.tsv", sep="\t", index=False)
    pd.DataFrame(matches, columns=["test_id", "control_id", "control_cls", "rank", "dist"]).to_csv(
        out / "matches.tsv", sep="\t", index=False)
    sdcand.to_csv(out / "sd_pair_candidates.tsv.gz", sep="\t", index=False)
    if ind != "CHM13":
        h2 = G.Hap(f"{ind}.2")
        ph2, _ = phrs_of(h2, t, h2.sizes())
        ph2.to_csv(out / "ph_hap2.tsv", sep="\t", index=False)
    print(ind, reg.cls.value_counts().to_dict(),
          f"{(reg.end - reg.start).sum() / 1e6:.1f} Mb", flush=True)


if __name__ == "__main__":
    inds = G.individuals_of(G.all_haps()) if sys.argv[1:] == ["--all"] else sys.argv[1:]
    for i in inds:
        run(i)
