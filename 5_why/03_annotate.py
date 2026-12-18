"""Step 3 (env mp_torch, CPU, ~2 min): the gene context of each copy of every pooled unit.

From CHM13 RefSeq (positions of the copies lifted through each haplotype's chain; 3_benchmark/c_pooled/06_locus.py):
gene context of a copy = promoter (within 1 kb of a transcription start), exon (the bin +- 64 bp overlaps an exon),
intron (inside a transcript span), intergenic; the gene (a named gene wins over a LOC gene, an exon over a span, a
shorter gene over a longer one); distance to the nearest transcription start.
Step 4 groups units into pairs of paralogous genes with it.
Output: $DATA/annot_units.parquet (one row per pooled unit), results/tables/why/annotation_summary.tsv
Usage: python 03_annotate.py
"""
import sys

import numpy as np
import pandas as pd

import why_config as C
import ilib as I

CATS = ["promoter", "exon", "intron", "intergenic"]


class Genes:
    def __init__(self):
        e = pd.read_csv(C.EXONS, sep="\t")
        e["named"] = ~e.gene.astype(str).str.startswith("LOC")
        tx = e.drop_duplicates(["chrom", "gene", "tx_start", "tx_end", "strand"])
        tx = tx.assign(tss=np.where(tx.strand == "+", tx.tx_start, tx.tx_end))
        self.tss = {c: g.sort_values("tss")[["tss", "gene", "named", "strand"]].reset_index(drop=True) for c, g in tx.groupby("chrom")}
        g = e.groupby(["chrom", "gene"], sort=False).agg(start=("tx_start", "min"), end=("tx_end", "max"), named=("named", "first"),
                                                         strand=("strand", "first")).reset_index()
        g["len"] = g.end - g.start
        # paint order: LOC genes before named genes, long before short (the last paint wins)
        self.genes = {c: x.sort_values(["named", "len"], ascending=[True, False]) for c, x in g.groupby("chrom")}
        ex = e.drop_duplicates(["chrom", "start", "end", "gene"])
        self.exons = {c: x.sort_values("named") for c, x in ex.groupby("chrom")}
        I.log(f"RefSeq: {len(g):,} genes ({int(g.named.sum()):,} named), {len(tx):,} transcripts, {len(ex):,} exons")

    def annotate(self, chrom, pos):
        n = len(pos)
        cat = np.array(["intergenic"] * n, object)
        gene = np.array([""] * n, object)
        strand = np.array([""] * n, object)
        dist = np.full(n, -1, np.int64)
        near = np.array([""] * n, object)
        for c, ix in pd.Series(np.arange(n)).groupby(np.asarray(chrom)).indices.items():
            if c not in self.tss:
                continue
            o = ix[np.argsort(pos[ix], kind="stable")]
            p = pos[o]
            body = np.zeros(len(o), bool)
            gn, st = np.array([""] * len(o), object), np.array([""] * len(o), object)
            G = self.genes[c]
            lo, hi = np.searchsorted(p, G.start.to_numpy(), "left"), np.searchsorted(p, G.end.to_numpy(), "right")
            for a, b_, nm, s_ in zip(lo, hi, G.gene.to_numpy(), G.strand.to_numpy()):
                if b_ > a:
                    body[a:b_], gn[a:b_], st[a:b_] = True, nm, s_
            exon = np.zeros(len(o), bool)
            E = self.exons[c]
            lo, hi = np.searchsorted(p, E.start.to_numpy() - 64, "right"), np.searchsorted(p, E.end.to_numpy() + 64, "left")
            for a, b_, nm, s_ in zip(lo, hi, E.gene.to_numpy(), E.strand.to_numpy()):
                if b_ > a:
                    exon[a:b_], gn[a:b_], st[a:b_] = True, nm, s_
            T = self.tss[c]
            t = T.tss.to_numpy()
            j = np.clip(np.searchsorted(t, p), 1, len(t) - 1)
            left = np.abs(p - t[j - 1]) <= np.abs(t[j] - p)
            jn = np.where(left, j - 1, j)
            d = np.abs(p - t[jn])
            prom = d <= C.PROMOTER
            k = np.where(prom, "promoter", np.where(exon, "exon", np.where(body, "intron", "intergenic")))
            # a promoter bin takes the gene of that transcription start
            gn = np.where(prom, T.gene.to_numpy()[jn], gn)
            st = np.where(prom, T.strand.to_numpy()[jn], st)
            cat[o], gene[o], strand[o], dist[o], near[o] = k, gn, st, d, T.gene.to_numpy()[jn]
        return cat, gene, strand, dist, near


def main():
    U = I.units()
    G = Genes()
    out = pd.DataFrame(dict(unit=U.unit))
    for s in "AB":
        cat, gene, strand, dist, near = G.annotate(U[f"chrom{s}"].to_numpy(), U[f"pos{s}"].to_numpy())
        out[f"cat{s}"], out[f"gene{s}"], out[f"strand{s}"], out[f"tss_dist{s}"], out[f"near{s}"] = cat, gene, strand, dist, near
    rank = {c: i for i, c in enumerate(CATS)}
    ra, rb = out.catA.map(rank).to_numpy(), out.catB.map(rank).to_numpy()
    out["cat_pair"] = np.where(ra <= rb, out.catA, out.catB)                    # the more "functional" of the two copies
    out["cat_same"] = out.catA == out.catB
    out.to_parquet(C.DATA / "annot_units.parquet", index=False)

    # ---- summary: how the kinds of pairs are spread over the gene contexts
    S = []
    w = U.weight.to_numpy(float)
    for grp, m in (("paralogs", np.ones(len(U), bool)), ("SD", (U.kind == "SD").to_numpy()), ("PHR", U.kind.isin(["PHR", "PHR_SD"]).to_numpy()),
                   ("paralogs, active", U.active.to_numpy()), ("paralogs, RNA-active", U.active_rna.to_numpy())):
        for nm_ in CATS:
            x = np.concatenate([(out.catA == nm_).to_numpy()[m], (out.catB == nm_).to_numpy()[m]])
            S.append(dict(group=grp, value=nm_, share_units=float(x.mean()),
                          share_family_weighted=float(np.average(x, weights=np.r_[w[m], w[m]])), n=int(m.sum())))
        S.append(dict(group=grp, value="same context in both copies", share_units=float(out.cat_same[m].mean()),
                      share_family_weighted=float(np.average(out.cat_same[m], weights=w[m])), n=int(m.sum())))
    S = pd.DataFrame(S)
    S.to_csv(C.RES / "annotation_summary.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(S.pivot_table(index="value", columns="group", values="share_units", sort=False).round(3).to_string())
    I.log("genes with a pooled unit:", out.geneA[out.geneA != ""].nunique(), "| units in named genes:",
          float(((out.geneA != "") & ~out.geneA.str.startswith("LOC")).mean()))


if __name__ == "__main__":
    sys.exit(main())
