"""Step 22: leakage check at the model's window size (P1), per haplotype and linking setting.

Test windows. For every bin of every pair that is test data of fold k (fold_a == fold_b == k), both of its model inputs
are checked: the 2 kb window centred on the copy-A bin and the 2 kb window centred on the copy-B interval.
Training sequence of fold k. Every base within WIN/2 of a segment whose family is in another fold (and is not masked)
lies inside some training window. It is located on the locus representatives of the library (step 14): the
representatives' own segments, plus every haplotype's segments projected onto their representative through
same-locus alignments at >= ALLELIC_MIN_ID (so an allelic copy that sits in another family and fold, because its
segment did not link to the representative's, is still marked as training sequence of its own fold).
Check. Every library alignment of this haplotype (step 15; minimap2 asm10, up to 50 hits, record identity >=
LIB_MIN_ID) is expanded per base; for each test window the aligned and matching bases that land on fold-k training
sequence are counted. The window leaks if, for some alignment, >= LEAK_MIN_ALN such bases match at >= LEAK_MIN_ID.
Per window the maximum identity over alignments with >= LEAK_MIN_ALN covered bases is kept (the distribution of
maximum test-to-train identity). Bins whose window leaks are removed from the test set (compiled dataset column
leak_<setting>); the build fails for a setting when > LEAK_MAX_FRAC of any fold's confident test bins leak (step 24).
Unique allelic loci are checked separately (step 23).
Leak sources recorded per window: leak_same_locus (the relative is at the window's own locus: its allelic copies in
other genomes and its own region, i.e. an adjacent segment of another fold), leak_other_locus (a paralog elsewhere), and
boundary (the window lies within WIN/2 of a contiguous segment of another fold: it shares >= WIN/2 bases with that
segment's training windows by construction, the price of segment-level families).
Output: $DATA/v2/leakage/<setting>/<hap>.parquet (pair_uid, row, side, fold, confident, boundary, max_identity,
max_aligned, leak_same_locus, leak_other_locus, leak)
Usage: python 22_leakage.py --bits [setting ...]        (once per setting, after step 21; clears that setting's
                                                         per-haplotype tables, which the folds just made stale)
       python 22_leakage.py <individual> [setting ...]
"""
import sys

import numpy as np
import pandas as pd

import importlib

import dx2
import fastaln as F

S12 = importlib.import_module("12_selfaln")
HALF = dx2.WIN // 2


def projected_segments(hid, segs_h, loci, lib, regs_h, same_locus_only=True, min_id=None, min_alen=0):
    """Library intervals of this haplotype's segments: every same-locus library alignment (step 15) at >= ALLELIC_MIN_ID
    projects each query segment onto the representative's coordinates. Returns DataFrame (lib_id, seg, lo, hi).
    same_locus_only=False / min_id / min_alen: project through every alignment passing those thresholds instead."""
    rec = S12.read_paf(dx2.DATA / "library" / f"{hid}.paf.gz")
    rec = rec[rec.alen >= min_alen]
    rec["identity"] = [F.identity(c) for c in rec.cg]
    keep = rec.identity >= (dx2.ALLELIC_MIN_ID if min_id is None else min_id)
    if same_locus_only:
        locus = loci.set_index(loci.hap + "|" + loci.region_id).locus
        lib_locus = lib.set_index("lib_id").locus
        keep &= rec.qname.map(locus).values == rec.tname.map(lib_locus).values
    rec = rec[keep]
    sizes = dict(zip(regs_h.region_id, regs_h.start))
    q_flank = {f"{hid}|{r}": s - max(0, s - dx2.LIB_FLANK) for r, s in sizes.items()}
    bounds = {k: (g.seg.values, np.r_[g.start.values, g.end.values[-1]]) for k, g in segs_h.groupby("key")}
    out = []
    for r in rec.itertuples():
        if r.qname not in bounds:
            continue
        names, qb = bounds[r.qname]
        qbs = qb + q_flank[r.qname]
        inner = qbs[(qbs > r.qs) & (qbs < r.qe)]
        u = (inner - r.qs) if r.strand == "+" else (r.qe - inner)
        pts = np.unique(np.concatenate([[0, r.qe - r.qs], u]))
        T, _, _ = F.at(F.record_runs(r.cg), pts)
        mid = (pts[:-1] + pts[1:]) / 2
        qpos = (r.qs + mid if r.strand == "+" else r.qe - mid) - q_flank[r.qname]
        sq = np.searchsorted(qb, qpos, side="right") - 1
        ok = (sq >= 0) & (sq < len(names)) & (T[1:] > T[:-1])
        for k in np.flatnonzero(ok):
            out.append((r.tname, names[sq[k]], int(r.ts + T[k]), int(r.ts + T[k + 1])))
    return pd.DataFrame(out, columns=["lib_id", "seg", "lo", "hi"])


def library_intervals(setting, lib, fold_of_seg):
    """Library intervals of every genome's segments, with their fold (unmasked segments only):
    the representatives' own segments (library coordinates = region + flank_left) and every haplotype's segments
    projected onto their representative through same-locus alignments (projected_segments), so an allelic copy whose
    segment did not link to the representative's (and may sit in another family and fold) still carries its own fold.
    Saved to families/<setting>/lib_intervals.parquet (used by steps 22 and 23)."""
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    flank = dict(zip(lib.lib_id, lib.flank_left))
    iv = []
    for p in dx2.PEOPLE:
        segs = pd.read_parquet(dx2.DATA / "regions" / p / "segments.parquet", columns=["seg", "hap", "region_id",
                                                                                     "start", "end"])
        segs["key"] = segs.hap + "|" + segs.region_id
        segs = segs.sort_values(["key", "start"])
        rep = segs[segs.key.isin(flank)]
        iv.append(pd.DataFrame({"lib_id": rep.key.values, "seg": rep.seg.values,
                                "lo": rep.start.values + rep.key.map(flank).values,
                                "hi": rep.end.values + rep.key.map(flank).values}))
        regs = pd.read_csv(dx2.DATA / "regions" / p / "regions.tsv", sep="\t", usecols=["hap", "region_id", "start"])
        for hid in dx2.haps(p):
            iv.append(projected_segments(hid, segs[segs.hap == hid], loci, lib, regs[regs.hap == hid]))
    iv = pd.concat(iv, ignore_index=True)
    iv["fold"] = iv.seg.map(fold_of_seg).fillna(-1).astype(int)
    iv = iv[iv.fold >= 0].reset_index(drop=True)
    iv.to_parquet(dx2.DATA / "families" / setting / "lib_intervals.parquet", index=False)
    print(setting, f"{len(iv)} segment intervals on the library "
          f"({(iv.lib_id != iv.seg.str.rsplit('|', n=1).str[0]).mean():.1%} projected from other genomes)", flush=True)
    return iv


def interval_bits(iv, lib, held_out):
    """Per library entry: uint8 per position. held_out=False: bit k set within WIN/2 of a segment of ANOTHER fold
    (fold-k training sequence, step 22). held_out=True: bit k set within WIN/2 of a fold-k segment (fold-k held-out
    sequence, step 23)."""
    by = {k: g for k, g in iv.groupby("lib_id")}
    bits = {}
    for lid, L in zip(lib.lib_id, lib.seq_end - lib.seq_start):
        b = np.zeros(L, np.uint8)
        g = by.get(lid)
        if g is not None:
            for k in range(dx2.N_FOLDS):
                x = g[g.fold == k] if held_out else g[g.fold != k]
                if x.empty:
                    continue
                d = np.zeros(L + 1, np.int32)
                np.add.at(d, np.clip(x.lo.values - HALF, 0, L), 1)
                np.add.at(d, np.clip(x.hi.values + HALF, 0, L), -1)
                b |= ((np.cumsum(d[:-1]) > 0).astype(np.uint8) << k)
        bits[lid] = b
    return bits


def windows_of(ind, hid, fold_of_seg):
    b = pd.read_parquet(dx2.DATA / "bins" / f"{ind}.parquet",
                        columns=["pair_uid", "row", "a_bin", "b_lo", "b_hi", "seg_a", "seg_b", "confident"])
    b = b[b.seg_a != ""]
    b["fold_a"] = b.seg_a.map(fold_of_seg).fillna(-1).astype(int)
    b["fold_b"] = b.seg_b.map(fold_of_seg).fillna(-1).astype(int)
    b = b[(b.fold_a == b.fold_b) & (b.fold_a >= 0)]
    parts = b.pair_uid.str.split("|", expand=True)
    hap_a = parts[0].where(~b.pair_uid.str.endswith("|allelic"), parts[0] + ".1")
    hap_b = parts[0].where(~b.pair_uid.str.endswith("|allelic"), parts[0] + ".2")
    wa = b[hap_a == hid].assign(side="A", region=parts[1][hap_a == hid],
                                centre=lambda x: x.a_bin.astype(np.int64) * dx2.BIN + dx2.BIN // 2)
    wb = b[hap_b == hid].assign(side="B", region=parts[2][hap_b == hid], centre=lambda x: (x.b_lo + x.b_hi) // 2)
    wa["seg"], wb["seg"] = wa.seg_a, wb.seg_b
    w = pd.concat([wa, wb], ignore_index=True)[["pair_uid", "row", "side", "region", "centre", "seg", "fold_a",
                                                "confident"]]
    return w.rename(columns={"fold_a": "fold"})


def boundary_flags(ind, hid, W, fold_of_seg):
    """True for windows within WIN/2 of a contiguous neighbouring segment (same region) in another fold: such a window
    shares >= WIN/2 bases with that segment's training windows by construction (segment-level families)."""
    segs = pd.read_parquet(dx2.DATA / "regions" / ind / "segments.parquet", columns=["seg", "hap", "region_id", "start",
                                                                                    "end"])
    segs = segs[segs.hap == hid].sort_values(["region_id", "start"])
    segs["fold"] = segs.seg.map(fold_of_seg).fillna(-1).astype(int)
    g = segs.groupby("region_id").fold
    segs["prev_diff"] = (g.shift(1).notna() & (g.shift(1) != segs.fold)).values
    segs["next_diff"] = (g.shift(-1).notna() & (g.shift(-1) != segs.fold)).values
    x = W[["seg", "centre"]].merge(segs[["seg", "start", "end", "prev_diff", "next_diff"]], on="seg", how="left")
    near_l = x.prev_diff.fillna(False).astype(bool) & (x.centre - x.start < HALF + dx2.BIN // 2)
    near_r = x.next_diff.fillna(False).astype(bool) & (x.end - x.centre < HALF + dx2.BIN // 2)
    return (near_l | near_r).values


def run_setting(ind, hid, setting, rec, lib, q_off):
    od = dx2.DATA / "families" / setting
    nodes = pd.read_parquet(od / "nodes.parquet", columns=["seg", "family", "masked"])
    fams = pd.read_csv(od / "families.tsv", sep="\t", usecols=["family", "fold"]).set_index("family").fold
    fold_of_seg = nodes.family.map(fams).where(~nodes.masked).fillna(-1).astype(int)
    fold_of_seg.index = nodes.seg
    z = np.load(od / "libbits.npz")
    bits = {k: z[k] for k in z.files}
    W = windows_of(ind, hid, fold_of_seg)
    W["boundary"] = boundary_flags(ind, hid, W, fold_of_seg)
    W["max_identity"] = np.nan
    W["max_aligned"] = 0
    W["leak_same_locus"] = False
    W["leak_other_locus"] = False
    byq = {k: g for k, g in W.groupby("region")}
    for r in rec.itertuples():
        col = "leak_same_locus" if r.same_locus else "leak_other_locus"
        reg = r.qname.split("|", 1)[1]
        g = byq.get(reg)
        if g is None:
            continue
        qo = q_off[r.qname]
        lo_q, hi_q = r.qs - qo, r.qe - qo                       # hit span in region coordinates
        sel = g[(g.centre + HALF > lo_q) & (g.centre - HALF < hi_q)]
        if sel.empty:
            continue
        q, t, m = F.expand(r.cg, r.qs, r.qe, r.ts, r.strand)
        tb = bits[r.tname][np.clip(t, 0, len(bits[r.tname]) - 1)]
        if not tb.any():
            continue
        q = q - qo - lo_q
        span = hi_q - lo_q
        for k, sk in sel.groupby("fold"):
            on = ((tb >> k) & 1).astype(bool)
            if not on.any():
                continue
            A = np.bincount(q[on], minlength=span)[:span]
            M = np.bincount(q[on & m], minlength=span)[:span]
            cA, cM = np.r_[0, np.cumsum(A)], np.r_[0, np.cumsum(M)]
            a0 = np.clip(sk.centre.values - HALF - lo_q, 0, span)
            a1 = np.clip(sk.centre.values + HALF - lo_q, 0, span)
            na, nm = cA[a1] - cA[a0], cM[a1] - cM[a0]
            ok = na >= dx2.LEAK_MIN_ALN
            if not ok.any():
                continue
            ident = np.where(ok, nm / np.maximum(na, 1), np.nan)
            ix = sk.index.values
            cur = W.loc[ix, "max_identity"].values
            W.loc[ix, "max_identity"] = np.fmax(cur, ident)
            W.loc[ix, "max_aligned"] = np.maximum(W.loc[ix, "max_aligned"].values, np.where(ok, na, 0))
            W.loc[ix, col] = W.loc[ix, col].values | (ok & (ident >= dx2.LEAK_MIN_ID))
    W["leak"] = W.leak_same_locus | W.leak_other_locus
    out = dx2.DATA / "leakage" / setting
    out.mkdir(parents=True, exist_ok=True)
    W.drop(columns=["region", "centre", "seg"]).to_parquet(out / f"{hid}.parquet", index=False)
    c = W[W.confident]
    print(f"{hid} {setting}: {len(W)} test windows, {W.leak.mean():.2%} leak (confident: {c.leak.mean():.2%}; "
          f"boundary {W.boundary.mean():.2%}; other-locus {W.leak_other_locus.mean():.2%}; same-locus away from "
          f"boundaries {(W.leak_same_locus & ~W.boundary).mean():.2%}); max identity median "
          f"{np.nanmedian(W.max_identity):.3f}", flush=True)


def make_bits(setting):
    """Once per setting, before the per-haplotype runs: library training-sequence bitmasks -> libbits.npz."""
    od = dx2.DATA / "families" / setting
    lib = pd.read_csv(dx2.DATA / "library" / "library.tsv", sep="\t")
    nodes = pd.read_parquet(od / "nodes.parquet", columns=["seg", "family", "masked"])
    fams = pd.read_csv(od / "families.tsv", sep="\t", usecols=["family", "fold"]).set_index("family").fold
    fold_of_seg = nodes.family.map(fams).where(~nodes.masked).fillna(-1).astype(int)
    fold_of_seg.index = nodes.seg
    iv = library_intervals(setting, lib, fold_of_seg)
    np.savez(od / "libbits.npz", **interval_bits(iv, lib, held_out=False))
    # folds may have changed (regrouping): every per-haplotype result of this setting is stale and must be redone
    stale = sorted((dx2.DATA / "leakage" / setting).glob("*.parquet"))
    for f in stale:
        f.unlink()
    if stale:
        print(setting, f"removed {len(stale)} stale per-haplotype leakage tables", flush=True)
    print(setting, "library bitmasks written", flush=True)


def run(ind, settings):
    lib = pd.read_csv(dx2.DATA / "library" / "library.tsv", sep="\t")
    reg = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t")
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    locus = loci.set_index(loci.hap + "|" + loci.region_id).locus
    lib_locus = lib.set_index("lib_id").locus
    for hid in dx2.haps(ind):
        todo = [s for s in settings if not (dx2.DATA / "leakage" / s / f"{hid}.parquet").exists()]
        if not todo:
            continue
        rec = S12.read_paf(dx2.DATA / "library" / f"{hid}.paf.gz")
        rec = rec[(rec.alen >= dx2.LEAK_MIN_ALN)]
        rec["identity"] = [F.identity(c) for c in rec.cg]
        rec = rec[rec.identity >= dx2.LIB_MIN_ID]
        rec["same_locus"] = rec.qname.map(locus).values == rec.tname.map(lib_locus).values
        rh = reg[reg.hap == hid]
        q_off = {f"{hid}|{r.region_id}": r.start - max(0, r.start - dx2.LIB_FLANK) for r in rh.itertuples()}
        for s in todo:
            run_setting(ind, hid, s, rec, lib, q_off)


if __name__ == "__main__":
    if sys.argv[1] == "--bits":
        for s in sys.argv[2:] or list(dx2.LINK_SETTINGS) + ["v1def"]:
            make_bits(s)
    else:
        run(sys.argv[1], sys.argv[2:] or list(dx2.LINK_SETTINGS) + ["v1def"])
