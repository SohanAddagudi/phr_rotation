"""Step 12: per-haplotype duplication graph (P1): self alignment, segments, segment links, paralogous pairs.

Per haplotype:
  1. All regions (step 11) aligned all-vs-all: minimap2 SELF_ALN (asm20 -c --eqx -X -N 50 -p 0.1). -X drops only the
     trivial self-diagonal and dual hits, so duplications inside one block are kept.
  2. Records used: >= REC_MIN_LEN aligned, identity (= / (= + X + I + D)) >= REC_MIN_ID, the two copies disjoint,
     and SD-supported: the two ends overlap the two copies of one of the haplotype's SD calls (>= SD_SUPPORT_MIN bp
     each). Support keeps repeat-only alignments (e.g. young L1s between unrelated SDs) out of the graph; the
     leakage check (step 21) still sees them.
  3. Segments: every region is cut where its set of homologous partners changes, i.e. at the projected start and
     end of every used record on either side. Cuts closer than SNAP bp are merged and pieces < MIN_SEG are
     absorbed by the previous piece, so each segment has one partner set along its length.
  4. Segment links: each used record is cut into chunks of L aligned query bp (L = 2 kb and 5 kb; the last chunk
     takes the remainder, so every chunk is >= L); a chunk links the segments it maps onto each other (>= 128 bp
     projected overlap) and carries its identity. links.parquet keeps, per (segment, segment, L), the best chunk
     identity, so a LINK_SETTINGS (identity, L) edge exists if max_identity >= identity.
  5. Paralogous pairs: per (region A, region B) with used records, homologous 128 bp bins and the exact copy-B
     interval of each (fastaln.bin_map, identical to homologous_worse's; records >= REC_MIN_LEN). Each bin row gets
     the segment of copy A's bin and of copy B's interval midpoint.
Outputs ($DATA/v2/selfaln/<hap>.paf.gz; $DATA/v2/regions/<ind>/): segments.parquet, links.parquet, records.parquet
(used records with CIGAR), pairs.tsv, binmaps.parquet.
Usage: python 12_selfaln.py <individual> [threads]
(fastaln.bin_map was checked equal to homologous_worse's bin_map on 300 random region pairs; see README.)
"""
import gzip
import subprocess
import sys

import numpy as np
import pandas as pd
import py2bit

import dx2
import fastaln as F

dx2.use_hw()
import genomes as G  # noqa: E402

PAF_COLS = ["qname", "qlen", "qs", "qe", "strand", "tname", "tlen", "ts", "te", "nmatch", "alen", "mapq"]


def read_paf(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            cg = next((x[5:] for x in p[12:] if x.startswith("cg:Z:")), "")
            tp = next((x[5:] for x in p[12:] if x.startswith("tp:A:")), "")
            rows.append(p[:12] + [tp, cg])
    d = pd.DataFrame(rows, columns=PAF_COLS + ["tp", "cg"])
    for c in ["qlen", "qs", "qe", "tlen", "ts", "te", "nmatch", "alen", "mapq"]:
        d[c] = d[c].astype(np.int64)
    return d


def self_align(hid, reg, threads):
    out = dx2.DATA / "selfaln" / f"{hid}.paf.gz"
    if out.exists():
        return out
    h = G.Hap(hid)
    tb = py2bit.open(str(h.twobit))
    fa = dx2.TMP / f"selfaln_{hid}.fa"
    with open(fa, "w") as f:
        for r in reg.itertuples():
            f.write(f">{r.region_id}\n{tb.sequence(r.contig, int(r.start), int(r.end)).upper()}\n")
    cmd = (f"minimap2 {' '.join(dx2.SELF_ALN)} -t {threads} {fa} {fa} 2> {out}.log | gzip -1 > {out}.part "
           f"&& mv {out}.part {out}")
    subprocess.run(cmd, shell=True, check=True)
    fa.unlink()
    return out


def supported(rec, reg, sd):
    """Boolean per record: both ends overlap the two copies of one SD call by >= SD_SUPPORT_MIN."""
    off = reg.set_index("region_id")
    qc, q0 = off.loc[rec.qname, "contig"].values, off.loc[rec.qname, "start"].values
    tc, t0 = off.loc[rec.tname, "contig"].values, off.loc[rec.tname, "start"].values
    qs, qe, ts, te = q0 + rec.qs.values, q0 + rec.qe.values, t0 + rec.ts.values, t0 + rec.te.values
    # both orientations of every call: side X (to match the query end), side Y (target end)
    X = pd.concat([sd[["chr1", "s1", "e1", "chr2", "s2", "e2"]].set_axis(["xc", "xs", "xe", "yc", "ys", "ye"], axis=1),
                   sd[["chr2", "s2", "e2", "chr1", "s1", "e1"]].set_axis(["xc", "xs", "xe", "yc", "ys", "ye"], axis=1)],
                  ignore_index=True)
    idx = {}
    for c, g in X.groupby("xc"):
        g = g.sort_values("xs")
        idx[c] = (g["xs"].values, g["xe"].values, g["yc"].values, g["ys"].values, g["ye"].values,
                  int((g["xe"] - g["xs"]).max()))
    m = dx2.SD_SUPPORT_MIN
    ok = np.zeros(len(rec), bool)
    for i in range(len(rec)):
        if qc[i] not in idx:
            continue
        xs, xe, yc, ys, ye, mx = idx[qc[i]]
        lo, hi = np.searchsorted(xs, qs[i] - mx), np.searchsorted(xs, qe[i])
        if hi <= lo:
            continue
        sl = slice(lo, hi)
        ovx = np.minimum(xe[sl], qe[i]) - np.maximum(xs[sl], qs[i])
        ovy = np.minimum(ye[sl], te[i]) - np.maximum(ys[sl], ts[i])
        ok[i] = bool(((ovx >= m) & (ovy >= m) & (yc[sl] == tc[i])).any())
    return ok


def segment_region(L, cuts):
    """Sorted segment boundaries [0, ..., L] from cut points (snapped, short pieces absorbed)."""
    c = np.unique(np.clip(np.asarray(cuts, np.int64), 0, L))
    c = c[(c > 0) & (c < L)]
    b = [0]
    for x in c:
        if x - b[-1] >= dx2.SNAP:
            b.append(int(x))
    if L - b[-1] < dx2.MIN_SEG and len(b) > 1:
        b.pop()
    b.append(int(L))
    # absorb pieces shorter than MIN_SEG into the previous piece
    out = [b[0]]
    for x in b[1:]:
        if x - out[-1] < dx2.MIN_SEG and len(out) > 1 and x != b[-1]:
            continue
        out.append(x)
    return np.array(out, np.int64)


def partner_consistency(seg, rec):
    """Per segment: the used records covering a point 64 bp inside its start equal those covering a point
    64 bp inside its end (the partner set does not change along the segment)."""
    ends = pd.concat([rec[["qname", "qs", "qe"]].set_axis(["r", "s", "e"], axis=1).assign(i=rec.index),
                      rec[["tname", "ts", "te"]].set_axis(["r", "s", "e"], axis=1).assign(i=rec.index)])
    byr = {r: (g.s.values, g.e.values, g.i.values) for r, g in ends.groupby("r")}
    out = np.ones(len(seg), bool)
    for j, (r, s0, e0) in enumerate(zip(seg.region_id.values, seg.start.values, seg.end.values)):
        if r not in byr or e0 - s0 < 256:
            continue
        s, e, i = byr[r]
        p1, p2 = s0 + 64, e0 - 65
        a = set(i[(s <= p1) & (e > p1)])
        b = set(i[(s <= p2) & (e > p2)])
        out[j] = a == b
    return out


def chunk_links(rec, bounds, Ls):
    """Links between segments of one record's query and target regions, per chunk length L."""
    R = F.record_runs(rec.cg)
    qlen = rec.qe - rec.qs
    qb, tb = bounds[rec.qname], bounds[rec.tname]
    # query segment boundaries in walk space
    if rec.strand == "+":
        uq = qb[(qb > rec.qs) & (qb < rec.qe)] - rec.qs
    else:
        uq = rec.qe - qb[(qb > rec.qs) & (qb < rec.qe)]
    out = []
    for L in Ls:
        n = qlen // L
        if n == 0:
            continue
        cb = np.arange(n + 1, dtype=np.int64) * L
        cb[-1] = qlen
        pts = np.unique(np.concatenate([cb, uq]))
        T, M, C = F.at(R, pts)
        Tc, Mc, Cc = F.at(R, cb)
        ident = (Mc[1:] - Mc[:-1]) / np.maximum(Cc[1:] - Cc[:-1], 1)
        chunk = np.searchsorted(cb, pts[:-1], side="right") - 1
        mid = (pts[:-1] + pts[1:]) / 2
        qpos = rec.qs + mid if rec.strand == "+" else rec.qe - mid
        sq = np.searchsorted(qb, qpos, side="right") - 1
        t_lo, t_hi = rec.ts + T[:-1], rec.ts + T[1:]
        for k in range(len(chunk)):
            lo, hi = t_lo[k], t_hi[k]
            if hi <= lo:
                continue
            j0, j1 = np.searchsorted(tb, lo, side="right") - 1, np.searchsorted(tb, hi - 1, side="right") - 1
            for j in range(j0, j1 + 1):
                ov = min(hi, tb[j + 1]) - max(lo, tb[j])
                if ov > 0:
                    out.append((int(sq[k]), int(j), L, float(ident[chunk[k]]), int(ov)))
    return out


def run_hap(ind, hid, reg, sd, threads):
    paf = self_align(hid, reg, threads)
    rec = read_paf(paf)
    n0 = len(rec)
    rec["identity"] = [F.identity(c) for c in rec.cg]
    rec = rec[(rec.alen >= dx2.REC_MIN_LEN) & (rec.identity >= dx2.REC_MIN_ID)]
    same = rec.qname == rec.tname
    disjoint = ~same | (rec.qe <= rec.ts) | (rec.te <= rec.qs)
    rec = rec[disjoint].reset_index(drop=True)
    n1 = len(rec)
    rec = rec[supported(rec, reg, sd)].reset_index(drop=True)
    print(f"{hid}: {n0} records, {n1} >= {dx2.REC_MIN_LEN} bp at >= {dx2.REC_MIN_ID}, {len(rec)} SD-supported", flush=True)
    # segments
    Lreg = (reg.end - reg.start).set_axis(reg.region_id).to_dict()
    cuts = {r: [] for r in Lreg}
    for r in rec.itertuples():
        cuts[r.qname] += [r.qs, r.qe]
        cuts[r.tname] += [r.ts, r.te]
    bounds = {r: segment_region(Lreg[r], cuts[r]) for r in Lreg}
    seg_rows = []
    for r, b in bounds.items():
        for k in range(len(b) - 1):
            seg_rows.append((hid, r, k, int(b[k]), int(b[k + 1])))
    seg = pd.DataFrame(seg_rows, columns=["hap", "region_id", "k", "start", "end"])
    seg["seg"] = seg.hap + "|" + seg.region_id + "|" + seg.k.astype(str)
    seg["consistent"] = partner_consistency(seg, rec)
    # links
    Ls = sorted({L for _, L in dx2.LINK_SETTINGS.values()})
    links = []
    for r in rec.itertuples():
        for sq, st, L, idt, ov in chunk_links(r, bounds, Ls):
            links.append((r.qname, sq, r.tname, st, L, idt, ov))
    lk = pd.DataFrame(links, columns=["ra", "ka", "rb", "kb", "L", "identity", "overlap"])
    lk = lk[lk.overlap >= dx2.LINK_MIN_OVERLAP]
    lk["seg_a"] = hid + "|" + lk.ra + "|" + lk.ka.astype(str)
    lk["seg_b"] = hid + "|" + lk.rb + "|" + lk.kb.astype(str)
    lk = lk[lk.seg_a != lk.seg_b]
    lk = lk.groupby(["seg_a", "seg_b", "L"]).agg(max_identity=("identity", "max"), overlap=("overlap", "sum")).reset_index()
    # pairs
    info = reg.set_index("region_id")
    pairs, maps = [], []
    for (a, b), g in rec.groupby(["qname", "tname"]):
        bm = F.bin_map(g, Lreg[a], Lreg[b], dx2.BIN, dx2.REC_MIN_LEN)
        if len(bm) < dx2.PAIR_MIN_BINS:
            continue
        ca, cb = info.at[a, "cls"], info.at[b, "cls"]
        kind = {("PH", "PH"): "PHR", ("SD", "SD"): "SD"}.get((ca, cb), "PHR_SD")
        uid = f"{hid}|{a}|{b}"
        w = bm.n_aligned.values
        ident = float((bm.identity.values * w).sum() / w.sum())
        sup_len = int(g.alen.sum())
        ba, bb = bounds[a], bounds[b]
        bm["seg_a"] = np.searchsorted(ba, bm.a_bin.values * dx2.BIN + dx2.BIN // 2, side="right") - 1
        bm["seg_b"] = np.searchsorted(bb, (bm.b_lo.values + bm.b_hi.values) // 2, side="right") - 1
        pairs.append(dict(pair_uid=uid, individual=ind, hap_a=hid, hap_b=hid, a=a, b=b, kind=kind,
                          sd_scope="intra" if info.at[a, "chrom"] == info.at[b, "chrom"] else "inter",
                          n_bins=len(bm), identity=ident, record_identity_max=float(g.identity.max()),
                          aligned_len=sup_len, n_records=len(g),
                          id_tier="core" if ident >= dx2.CORE_ID else "older",
                          len_tier="short" if sup_len < dx2.SHORT_MAX else "long",
                          strand=bm.strand.mode().iloc[0],
                          aligned_frac=len(bm) / min(-(-Lreg[a] // dx2.BIN), -(-Lreg[b] // dx2.BIN))))
        maps.append(bm.assign(pair_uid=uid))
    pairs = pd.DataFrame(pairs)
    maps = pd.concat(maps, ignore_index=True)
    maps["seg_a"] = hid + "|" + maps.pair_uid.str.split("|").str[1] + "|" + maps.seg_a.astype(str)
    maps["seg_b"] = hid + "|" + maps.pair_uid.str.split("|").str[2] + "|" + maps.seg_b.astype(str)
    cons = ((seg.end - seg.start) * seg.consistent).sum() / (seg.end - seg.start).sum()
    print(f"{hid}: {len(seg)} segments (median {int((seg.end - seg.start).median())} bp; "
          f"{cons:.1%} of bases in segments with one partner set end to end), "
          f"{len(lk)} segment links, {len(pairs)} pairs "
          f"({pairs.groupby(['id_tier', 'len_tier']).size().to_dict()})", flush=True)
    return seg, lk, rec.drop(columns=["tp"]), pairs, maps


def run(ind, threads):
    out = dx2.DATA / "regions" / ind
    if (out / "binmaps.parquet").exists():
        print(ind, "exists")
        return
    reg = pd.read_csv(out / "regions.tsv", sep="\t")
    sd = pd.read_parquet(out / "sd_calls.parquet")
    res = [run_hap(ind, hid, reg[reg.hap == hid], sd[sd.hap == hid], threads) for hid in dx2.haps(ind)]
    for k, name in enumerate(["segments", "links", "records"]):
        pd.concat([r[k] for r in res], ignore_index=True).to_parquet(out / f"{name}.parquet", index=False)
    pd.concat([r[3] for r in res], ignore_index=True).to_csv(out / "pairs.tsv", sep="\t", index=False)
    pd.concat([r[4] for r in res], ignore_index=True).to_parquet(out / "binmaps.parquet", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else dx2.THREADS)
