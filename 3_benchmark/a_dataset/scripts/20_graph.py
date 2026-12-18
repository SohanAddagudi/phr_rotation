"""Step 20: global family graph per linking setting (P1: segment families, direct links, bridges, one ID per family).

Nodes. Every segment of every haplotype (step 12). Segments that are the same place in different genomes (allelic
correspondence to their locus representative, step 15) are merged first into one node, a "locus-segment": a family is
then the same in every genome, whatever the copy number or segment boundaries of each assembly.
Edges. Per LINK_SETTINGS (identity I, length L): two locus-segments are linked if, in any haplotype, an alignment chunk
of >= L aligned bp at >= I identity maps one onto the other (step 12 links).
Bridges. In every connected component holding > BRIDGE_COMPONENT_FRAC of all segment bases, cut nodes (articulation
points) are found from the block-cut tree; the one whose removal gives the most balanced split (largest second part)
is masked if that part holds >= BRIDGE_MIN_PART_FRAC of all bases. Repeat until no such cut node remains or masked
bases would exceed BRIDGE_MAX_MASK_FRAC. Masked locus-segments are excluded from training AND testing.
Families. Connected components after masking; ids F<setting>_<n>, ordered by size.
Outputs ($DATA/v2/families/<setting>/): nodes.parquet (seg -> node, family, masked), summary.json;
results/20_graph_<setting>.txt
Usage: python 20_graph.py [setting ...]   (default: all LINK_SETTINGS)
"""
import json
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import dx2


def load_segments():
    segs, links, allelic = [], [], []
    for ind in dx2.PEOPLE:
        d = dx2.DATA / "regions" / ind
        s = pd.read_parquet(d / "segments.parquet", columns=["seg", "hap", "region_id", "start", "end"])
        segs.append(s)
        links.append(pd.read_parquet(d / "links.parquet"))
        for h in dx2.haps(ind):
            allelic.append(pd.read_parquet(dx2.DATA / "library" / f"{h}.allelic.parquet", columns=["seg", "rep_seg"]))
    segs = pd.concat(segs, ignore_index=True)
    segs["bp"] = segs.end - segs.start
    return segs, pd.concat(links, ignore_index=True), pd.concat(allelic, ignore_index=True)


def components(n, a, b):
    m = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(m, directed=False)[1]


def branch_weights(G, w):
    """For each articulation point of connected graph G: weights of the parts left when it is removed."""
    aps = set(nx.articulation_points(G))
    if not aps:
        return {}
    blocks = [set(b) for b in nx.biconnected_components(G)]
    T = nx.Graph()
    for i, bl in enumerate(blocks):
        T.add_node(("B", i), w=sum(w[v] for v in bl if v not in aps))
        for v in bl & aps:
            T.add_edge(("B", i), ("A", v))
    for v in aps:
        T.nodes[("A", v)]["w"] = w[v]
    total = sum(T.nodes[x]["w"] for x in T)
    root = next(iter(T))
    sub = {}
    order = list(nx.dfs_postorder_nodes(T, root))
    parent = dict(nx.dfs_predecessors(T, root))
    for x in order:
        sub[x] = T.nodes[x]["w"] + sum(sub[c] for c in T.neighbors(x) if parent.get(c) == x)
    out = {}
    for v in aps:
        x = ("A", v)
        parts = [sub[c] for c in T.neighbors(x) if parent.get(c) == x]
        if x != root:
            parts.append(total - sub[x])
        out[v] = sorted(parts, reverse=True)
    return out


def run(setting, segs, links, allelic):
    I, L = dx2.LINK_SETTINGS[setting]
    n = len(segs)
    sid = pd.Series(np.arange(n), index=segs.seg)
    # locus-segments: allelic correspondences
    al = allelic[allelic.seg.isin(sid.index) & allelic.rep_seg.isin(sid.index)]
    node = components(n, sid[al.seg].values, sid[al.rep_seg].values)
    segs = segs.assign(node=node)
    nn = node.max() + 1
    w = np.bincount(node, weights=segs.bp.values, minlength=nn)
    lk = links[(links.L == L) & (links.max_identity >= I)]
    lk = lk[lk.seg_a.isin(sid.index) & lk.seg_b.isin(sid.index)]
    ea, eb = node[sid[lk.seg_a].values], node[sid[lk.seg_b].values]
    keep = ea != eb
    E = np.unique(np.sort(np.c_[ea[keep], eb[keep]], axis=1), axis=0)
    comp0 = components(nn, E[:, 0], E[:, 1])
    total = w.sum()
    masked = np.zeros(nn, bool)
    budget = dx2.BRIDGE_MAX_MASK_FRAC * total
    log = []
    G = nx.Graph()
    G.add_nodes_from(range(nn))
    G.add_edges_from(map(tuple, E))
    while True:
        comps = [c for c in nx.connected_components(G) if sum(w[v] for v in c) > dx2.BRIDGE_COMPONENT_FRAC * total]
        best = None
        for c in comps:
            sg = G.subgraph(c)
            for v, parts in branch_weights(sg, w).items():
                if len(parts) >= 2 and parts[1] >= dx2.BRIDGE_MIN_PART_FRAC * total:
                    key = (parts[1], -w[v])
                    if best is None or key > best[0]:
                        best = (key, v, parts)
        if best is None or w[masked].sum() + w[best[1]] > budget:
            break
        v = best[1]
        masked[v] = True
        G.remove_node(v)
        log.append(dict(node=int(v), bp=float(w[v]), part1=float(best[2][0]), part2=float(best[2][1])))
    keepE = ~masked[E[:, 0]] & ~masked[E[:, 1]]
    comp = components(nn, E[keepE, 0], E[keepE, 1])
    comp[masked] = -1
    fam_w = pd.Series(w[~masked]).groupby(comp[~masked]).sum().sort_values(ascending=False)
    names = {c: f"F{setting}_{k:06d}" for k, c in enumerate(fam_w.index)}
    segs["family"] = [names.get(c, "MASKED") for c in comp[node]]
    segs["masked"] = masked[node]
    od = dx2.DATA / "families" / setting
    od.mkdir(parents=True, exist_ok=True)
    segs[["seg", "hap", "node", "family", "masked", "bp"]].to_parquet(od / "nodes.parquet", index=False)
    comp0_w = pd.Series(w).groupby(comp0).sum().sort_values(ascending=False)
    summ = dict(setting=setting, identity=I, length=L, segments=int(n), locus_segments=int(nn), edges=int(len(E)),
                families_before_bridges=int(len(comp0_w)), largest_before_bridges_frac=float(comp0_w.iloc[0] / total),
                families=int(len(fam_w)), largest_family_frac=float(fam_w.iloc[0] / total),
                top5_frac=[round(float(x), 4) for x in (fam_w.iloc[:5] / total)],
                masked_nodes=int(masked.sum()), masked_bp_frac=float(w[masked].sum() / total),
                masked_segments=int(segs.masked.sum()), singleton_families=int((pd.Series(comp[~masked]).value_counts() == 1).sum()),
                bridge_log=log)
    (od / "summary.json").write_text(json.dumps(summ, indent=1))
    dx2.RES.mkdir(exist_ok=True)
    txt = "\n".join(f"{k}: {v}" for k, v in summ.items() if k != "bridge_log")
    (dx2.RES / f"20_graph_{setting}.txt").write_text(txt + "\n")
    print(txt, flush=True)


if __name__ == "__main__":
    segs, links, allelic = load_segments()
    for s in (sys.argv[1:] or list(dx2.LINK_SETTINGS)):
        run(s, segs, links, allelic)
