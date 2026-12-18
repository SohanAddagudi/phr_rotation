"""Step 20 (before/after): the v1 family definition applied to the v2 data, as setting 'v1def'.

v1 (../../scripts/07_groups.py) grouped whole regions: regions joined when their CHM13 hits (>= 5 kb, >= 95%, primary
and up to 50 secondary hits) overlap by >= 5 kb, when they share a PHR arm id within a person, or when they form a
qualifying paralogous pair. Here the same rules run on the v2 regions (step 11), v2 pairs (step 12) and the v2 region
-> CHM13 alignments (step 13, -N 50); every segment of a region gets the region's family; nothing is masked.
Folds for v1def are assigned as v1 did (21_folds.py: confident bins only, largest family first, least-loaded fold).
Outputs: $DATA/v2/families/v1def/nodes.parquet, summary.json; results/20_graph_v1def.txt
Usage: python 20_v1def.py
"""
import gzip
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import dx2

MIN_LEN, MIN_ID, MIN_OVL = 5_000, 0.95, 5_000


def hits(hid):
    rows = []
    with gzip.open(dx2.DATA / "synteny" / "work" / f"{hid}.regions.paf.gz", "rt") as f:
        for line in f:
            p = line.split("\t")
            alen, nm = int(p[10]), int(p[9])
            if alen >= MIN_LEN and nm / alen >= MIN_ID:
                tp = next((x[5] for x in p[12:] if x.startswith("tp:A:")), "P")
                rows.append((p[0], p[5], int(p[7]), int(p[8]), tp == "P"))
    return pd.DataFrame(rows, columns=["region_id", "chr", "s", "e", "primary"]).assign(hap=hid)


def sweep_edges(h):
    out = []
    for _, g in h.sort_values(["chr", "s"]).groupby("chr"):
        s, e, nid = g.s.values, g.e.values, g.nid.values
        active = []
        for i in range(len(g)):
            active = [(ae, j) for ae, j in active if ae - s[i] >= MIN_OVL]
            for ae, j in active:
                if min(ae, e[i]) - s[i] >= MIN_OVL:
                    out.append((nid[i], nid[j]))
            active.append((e[i], i))
    return out


def main():
    reg = pd.concat([pd.read_csv(dx2.DATA / "regions" / i / "regions.tsv", sep="\t",
                                 usecols=["individual", "hap", "region_id", "cls"]) for i in dx2.PEOPLE], ignore_index=True)
    reg["nid"] = np.arange(len(reg))
    key = reg.set_index(["hap", "region_id"]).nid
    H = pd.concat([hits(h) for p in dx2.PEOPLE for h in dx2.haps(p)], ignore_index=True)
    H["nid"] = key.reindex(list(zip(H.hap, H.region_id))).values
    H = H.dropna(subset=["nid"]).astype({"nid": int})
    edges = sweep_edges(H[H.primary]) + sweep_edges(H)
    for (ind, rid), g in reg[reg.cls == "PH"].groupby(["individual", "region_id"]):
        edges += [(g.nid.iloc[0], x) for x in g.nid.iloc[1:]]
    for ind in dx2.PEOPLE:
        p = pd.read_csv(dx2.DATA / "regions" / ind / "pairs.tsv", sep="\t", usecols=["hap_a", "a", "hap_b", "b"])
        edges += list(zip(key.reindex(list(zip(p.hap_a, p.a))).values, key.reindex(list(zip(p.hap_b, p.b))).values))
    E = np.array(edges, np.int64)
    n = len(reg)
    comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)[1]
    reg["comp"] = comp
    segs = pd.concat([pd.read_parquet(dx2.DATA / "regions" / i / "segments.parquet",
                                      columns=["seg", "hap", "region_id", "start", "end"]) for i in dx2.PEOPLE],
                     ignore_index=True)
    segs["bp"] = segs.end - segs.start
    segs = segs.merge(reg[["hap", "region_id", "comp"]], on=["hap", "region_id"])
    w = segs.groupby("comp").bp.sum().sort_values(ascending=False)
    names = {c: f"Fv1def_{k:06d}" for k, c in enumerate(w.index)}
    segs["family"] = segs.comp.map(names)
    segs["masked"] = False
    segs["node"] = segs.comp
    od = dx2.DATA / "families" / "v1def"
    od.mkdir(parents=True, exist_ok=True)
    segs[["seg", "hap", "node", "family", "masked", "bp"]].to_parquet(od / "nodes.parquet", index=False)
    summ = dict(setting="v1def", regions=int(n), families=int(len(w)), largest_family_frac=float(w.iloc[0] / w.sum()),
                top5_frac=[round(float(x), 4) for x in (w.iloc[:5] / w.sum())], masked_bp_frac=0.0)
    (od / "summary.json").write_text(json.dumps(summ, indent=1))
    (dx2.RES / "20_graph_v1def.txt").write_text("\n".join(f"{k}: {v}" for k, v in summ.items()) + "\n")
    print(summ, flush=True)


if __name__ == "__main__":
    main()
