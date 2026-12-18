"""Step 16: allelic pairs (P1: unique DNA; P2: duplicated regions), built as the haplotype-puzzle report recommends.

Unique-DNA loci (once, in CHM13 coordinates; --select):
  - eligible: chr1-22/X, outside acrocentric short arms, >= AL_DUP_BUFFER from every CHM13 SD call (>= 90%, >= 1 kb)
    and every v2 CHM13 region, no satellite, no N, >= 95% k100-uniquely mappable (CHM13 genmap mask);
  - AL_N_LOCI loci of AL_LEN bp, non-overlapping: AL_PEAK_FRAC centred on CHM13 FIRE peaks, the rest uniform
    (seed 0). Each locus is independent of every other (unique DNA has no paralogs); its fold is per locus (step 20).
  - for each, the duplicated loci (step 14) within AL_FLANK_EXCLUDE on CHM13 are listed, so step 20 can keep it
    out of training whenever one of them is held out.
Per person (<individual>):
  - unique loci are lifted to both haplotypes (CHM13 -> haplotype chain = chainSwap of the assembly's to_chm13
    chain; liftOver -minMatch=0.95; one interval within 5% of the length; not within 10 kb of a duplicated region);
  - duplicated allelic pairs: the hap1 and hap2 regions of one synteny locus (reciprocal best alignment when a locus
    holds several copies per haplotype);
  - every allelic pair is matched by DIRECT hap1 -> hap2 alignment (minimap2 asm5 -c --eqx), never by id; bin map
    as for paralogs (copy B over the exact bases aligned to each copy-A bin). Pairs need >= PAIR_MIN_BINS bins and
    at least one sequence difference (identical haplotypes give randomly placed reads: no allelic information).
  - tier: 'allele' (>= 99.5% identity and >= 90% of the shorter copy aligned) or 'divergent' (subtelomeric
    "alleles" are often different paralog content).
Outputs ($DATA/v2/allelic/): loci_unique.tsv; <ind>.regions.tsv (AL regions), <ind>.pairs.tsv, <ind>.binmaps.parquet
Usage: python 16_allelic.py --select
       python 16_allelic.py <individual> [threads]
"""
import importlib
import subprocess
import sys

import numpy as np
import pandas as pd
import py2bit
import pyBigWig

import dx2
import fastaln as F

dx2.use_hw()
import genomes as G  # noqa: E402

S12 = importlib.import_module("12_selfaln")
OUT = dx2.DATA / "allelic"
ALLELE_MIN_ID, ALLELE_MIN_FRAC = 0.995, 0.90
CHM13_MAP = dx2.HW_DATA / "mappability" / "CHM13" / "k100.unique.bb"


def merged_mask(L, iv, pad=0):
    m = np.zeros(L + 1, np.int32)
    for s, e in iv:
        m[max(0, s - pad)] += 1
        m[min(L, e + pad)] -= 1
    return np.cumsum(m[:-1]) > 0


def select():
    rng = np.random.default_rng(dx2.SEED)
    h = G.Hap("CHM13")
    sizes = h.sizes()
    sd = pd.read_parquet(dx2.DATA / "regions" / "CHM13" / "sd_calls.parquet")
    reg = pd.read_csv(dx2.DATA / "regions" / "CHM13" / "regions.tsv", sep="\t")
    rm = h.rmsk_intervals()
    sat = rm[rm.rep_class.str.contains("Satellite", na=False)]
    tb = py2bit.open(str(h.twobit))
    mp = pyBigWig.open(str(CHM13_MAP))
    peaks = pyBigWig.open(str(dx2.CHM13_FIRE_PEAKS))
    cand_u, cand_p = [], []
    for c in [f"chr{i}" for i in range(1, 23)] + ["chrX"]:
        L = sizes[c]
        bad = merged_mask(L, list(zip(sd.s1[sd.chr1 == c], sd.e1[sd.chr1 == c])) +
                          list(zip(sd.s2[sd.chr2 == c], sd.e2[sd.chr2 == c])) +
                          list(zip(reg.start[reg.contig == c], reg.end[reg.contig == c])), dx2.AL_DUP_BUFFER)
        bad |= merged_mask(L, list(zip(sat.start[sat.contig == c], sat.end[sat.contig == c])), 1_000)
        if c in G.ACRO:
            bad[:dx2.ACRO_P_MASK] = True
        seq = np.frombuffer(tb.sequence(c).encode(), np.uint8)
        bad |= (seq == ord("N")) | (seq == ord("n"))
        um = np.zeros(L, bool)
        for s, e, _ in mp.entries(c, 0, L) or []:
            um[s:e] = True
        cs_bad = np.r_[0, np.cumsum(bad)]
        cs_um = np.r_[0, np.cumsum(um)]

        def ok(st):
            st = st[(st >= 0) & (st + dx2.AL_LEN <= L)]
            e = st + dx2.AL_LEN
            return st[((cs_bad[e] - cs_bad[st]) == 0) & ((cs_um[e] - cs_um[st]) >= 0.95 * dx2.AL_LEN)]
        cand_u.append(pd.DataFrame({"chrom": c, "start": ok(np.arange(0, L - dx2.AL_LEN, dx2.AL_LEN))}))
        pk = peaks.entries(c, 0, L) or []
        ctr = np.array([(s + e) // 2 for s, e, _ in pk], np.int64)
        cand_p.append(pd.DataFrame({"chrom": c, "start": ok(ctr - dx2.AL_LEN // 2)}))
        print(c, "uniform", len(cand_u[-1]), "peak", len(cand_p[-1]), flush=True)
    cu, cp = pd.concat(cand_u, ignore_index=True), pd.concat(cand_p, ignore_index=True)
    n_p = int(dx2.AL_N_LOCI * dx2.AL_PEAK_FRAC)
    pick_p = cp.iloc[rng.permutation(len(cp))]
    chosen, occ = [], {}

    def free(c, s):
        a = occ.setdefault(c, [])
        return all(not (s < e0 and s + dx2.AL_LEN > s0) for s0, e0 in a)
    for r in pick_p.itertuples():
        if len([x for x in chosen if x[2] == "peak"]) >= n_p:
            break
        if free(r.chrom, r.start):
            occ[r.chrom].append((r.start, r.start + dx2.AL_LEN))
            chosen.append((r.chrom, r.start, "peak"))
    for r in cu.iloc[rng.permutation(len(cu))].itertuples():
        if len(chosen) >= dx2.AL_N_LOCI:
            break
        if free(r.chrom, r.start):
            occ[r.chrom].append((r.start, r.start + dx2.AL_LEN))
            chosen.append((r.chrom, r.start, "uniform"))
    loci = pd.DataFrame(chosen, columns=["chrom", "start", "source"]).sort_values(["chrom", "start"])
    loci["end"] = loci.start + dx2.AL_LEN
    loci.insert(0, "al_locus", [f"AL{i:05d}" for i in range(1, len(loci) + 1)])
    # duplicated loci within AL_FLANK_EXCLUDE (synteny intervals of every region of every genome)
    syn = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["chrom", "lo", "hi", "locus", "status"])
    syn = syn[syn.status != "none"]
    near = []
    for r in loci.itertuples():
        g = syn[(syn.chrom == r.chrom) & (syn.lo < r.end + dx2.AL_FLANK_EXCLUDE) & (syn.hi > r.start - dx2.AL_FLANK_EXCLUDE)]
        near.append(",".join(sorted(set(g.locus))))
    loci["near_dup_loci"] = near
    OUT.mkdir(parents=True, exist_ok=True)
    loci.to_csv(OUT / "loci_unique.tsv", sep="\t", index=False)
    print(len(loci), "loci;", loci.source.value_counts().to_dict(), "; with a duplicated locus within "
          f"{dx2.AL_FLANK_EXCLUDE // 1000} kb: {(loci.near_dup_loci != '').sum()}", flush=True)


def chm13_to_hap_chain(hid):
    out = OUT / "chains" / f"chm13_to_{hid}.chain"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        src = dx2.GENOMES / hid / "to_chm13.chain.gz"
        subprocess.run(f"zcat {src} | chainSwap stdin {out}.part && mv {out}.part {out}", shell=True, check=True)
    return out


def lift(loci, hid, reg_h):
    h = G.Hap(hid)
    sizes = h.sizes()
    ch = chm13_to_hap_chain(hid)
    bed, out, un = OUT / f"lift_{hid}.bed", OUT / f"lift_{hid}.out.bed", OUT / f"lift_{hid}.unmapped"
    loci[["chrom", "start", "end", "al_locus"]].to_csv(bed, sep="\t", header=False, index=False)
    subprocess.run(["liftOver", "-minMatch=0.95", str(bed), str(ch), str(out), str(un)], check=True,
                   stderr=subprocess.DEVNULL)
    d = pd.read_csv(out, sep="\t", header=None, names=["contig", "start", "end", "al_locus"])
    for p in (bed, out, un):
        p.unlink()
    pre = f"{h.individual}#{h.hap}#"
    d["contig"] = [c if c in sizes else pre + c for c in d.contig]
    d = d[d.contig.isin(sizes) & ((d.end - d.start - dx2.AL_LEN).abs() <= 0.05 * dx2.AL_LEN)]
    d = d[~d.al_locus.duplicated(keep=False)]
    # not within 10 kb of a duplicated region of this haplotype
    keep = np.ones(len(d), bool)
    regc = {c: g for c, g in reg_h.groupby("contig")}
    for k, r in enumerate(d.itertuples()):
        g = regc.get(r.contig)
        if g is not None and ((g.start < r.end + 10_000) & (g.end > r.start - 10_000)).any():
            keep[k] = False
    return d[keep]


def align_pairs(ind, pairs_in, seqs, threads, kind):
    """pairs_in: rows (a, b, region_a, region_b) on hap1 / hap2; seqs: {(hap, region): sequence}."""
    work = dx2.TMP / f"allelic_{ind}_{kind}"
    work.mkdir(parents=True, exist_ok=True)
    pairs, maps = [], []
    h1, h2 = f"{ind}.1", f"{ind}.2"
    qa, ta = work / "q.fa", work / "t.fa"
    with open(qa, "w") as f:
        for r in sorted(set(pairs_in.a)):
            f.write(f">{r}\n{seqs[(h1, r)]}\n")
    with open(ta, "w") as f:
        for r in sorted(set(pairs_in.b)):
            f.write(f">{r}\n{seqs[(h2, r)]}\n")
    paf = work / "aln.paf.gz"
    subprocess.run(f"minimap2 {' '.join(dx2.AL_ALN)} -N 5 -t {threads} {ta} {qa} 2> /dev/null | gzip -1 > {paf}",
                   shell=True, check=True)
    rec = S12.read_paf(paf)
    want = set(zip(pairs_in.a, pairs_in.b))
    rec = rec[[(q, t) in want for q, t in zip(rec.qname, rec.tname)]]
    for (a, b), g in rec.groupby(["qname", "tname"]):
        la, lb = len(seqs[(h1, a)]), len(seqs[(h2, b)])
        bm = F.bin_map(g, la, lb, dx2.BIN, dx2.REC_MIN_LEN)
        if len(bm) < dx2.PAIR_MIN_BINS:
            continue
        cig = [F.parse(c) for c in g.cg]
        n_diff = int(sum(((o == 1) * n).sum() + ((o >= 2) & (o <= 3)).sum() for o, n in cig))
        if n_diff == 0:
            continue
        w = bm.n_aligned.values
        ident = float((bm.identity.values * w).sum() / w.sum())
        frac = len(bm) / min(-(-la // dx2.BIN), -(-lb // dx2.BIN))
        uid = f"{ind}|{a}|{b}|allelic"
        pairs.append(dict(pair_uid=uid, individual=ind, hap_a=h1, hap_b=h2, a=a, b=b, kind=kind,
                          sd_scope="allelic", n_bins=len(bm), aligned_bp=int(bm.n_aligned.sum()),
                          identity=ident, aligned_frac=frac, n_diff=n_diff,
                          allelic_tier="allele" if ident >= ALLELE_MIN_ID and frac >= ALLELE_MIN_FRAC else "divergent",
                          strand=bm.strand.mode().iloc[0]))
        maps.append(bm.assign(pair_uid=uid))
    subprocess.run(["rm", "-rf", str(work)], check=True)
    if kind == "AL_dup" and pairs:
        # a synteny locus can hold several copies per haplotype (tandem duplicates): only reciprocal best matches
        # (most aligned bases) are allelic; the other combinations are paralogs across haplotypes
        d = pd.DataFrame(pairs)
        best_a = d.sort_values("aligned_bp", ascending=False).drop_duplicates("a").set_index("a").b
        best_b = d.sort_values("aligned_bp", ascending=False).drop_duplicates("b").set_index("b").a
        keep = [best_a.get(x.a) == x.b and best_b.get(x.b) == x.a for x in d.itertuples()]
        kept = set(d.pair_uid[keep])
        pairs = [x for x in pairs if x["pair_uid"] in kept]
        maps = [m for m in maps if m.pair_uid.iloc[0] in kept]
    return pairs, maps


def run(ind, threads):
    if ind == "CHM13" or (OUT / f"{ind}.pairs.tsv").exists():
        print(ind, "no allelic pairs (single haplotype)" if ind == "CHM13" else "exists")
        return
    loci = pd.read_csv(OUT / "loci_unique.tsv", sep="\t")
    reg = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t")
    h1, h2 = f"{ind}.1", f"{ind}.2"
    lifted = {h: lift(loci, h, reg[reg.hap == h]) for h in (h1, h2)}
    both = sorted(set(lifted[h1].al_locus) & set(lifted[h2].al_locus))
    al_reg = pd.concat([lifted[h][lifted[h].al_locus.isin(both)].assign(hap=h) for h in (h1, h2)], ignore_index=True)
    al_reg["region_id"] = al_reg.al_locus
    al_reg["cls"] = "AL"
    al_reg["individual"] = ind
    cc = {h: G.Hap(h).contig_chrom() for h in (h1, h2)}
    al_reg["chrom"] = [cc[h].get(c, "") for h, c in zip(al_reg.hap, al_reg.contig)]
    seqs = {}
    for h in (h1, h2):
        tb = py2bit.open(str(G.Hap(h).twobit))
        for r in al_reg[al_reg.hap == h].itertuples():
            seqs[(h, r.region_id)] = tb.sequence(r.contig, int(r.start), int(r.end)).upper()
        for r in reg[reg.hap == h].itertuples():
            seqs[(h, r.region_id)] = tb.sequence(r.contig, int(r.start), int(r.end)).upper()
    pu, mu = align_pairs(ind, pd.DataFrame({"a": both, "b": both}), seqs, threads, "AL_unique")
    syn = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    s1, s2 = syn[syn.hap == h1], syn[syn.hap == h2]
    cand = s1.merge(s2, on="locus", suffixes=("_1", "_2"))[["region_id_1", "region_id_2"]].set_axis(["a", "b"], axis=1)
    pdup, mdup = align_pairs(ind, cand, seqs, threads, "AL_dup")
    pairs = pd.DataFrame(pu + pdup)
    pairs.to_csv(OUT / f"{ind}.pairs.tsv", sep="\t", index=False)
    pd.concat(mu + mdup, ignore_index=True).to_parquet(OUT / f"{ind}.binmaps.parquet", index=False)
    al_reg[["individual", "hap", "region_id", "cls", "contig", "chrom", "start", "end"]].to_csv(
        OUT / f"{ind}.regions.tsv", sep="\t", index=False)
    print(ind, f"unique loci lifted to both haplotypes: {len(both)} of {len(loci)};",
          pairs.groupby(["kind", "allelic_tier"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--select":
        select()
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
