"""Vectorized CIGAR utilities for minimap2 --eqx alignments (v2).

  parse(cg)             op codes and lengths of a cg string
  record_runs(...)      per-op walk offsets: query advance Q, target advance T, matches M, columns C
  at(runs, u)           T, M, C at query walk offsets u (piecewise linear; deletions attributed to what follows)
  expand(...)           per aligned base (= or X): query position, target position, is_match (numpy, no loops)
  bin_map(recs, ...)    homologous 128 bp bins between two regions; identical output to
                        homologous_worse common/align.py bin_map (checked in 12_selfaln.py --check), but
                        aggregated with numpy instead of a per-base pandas groupby
Query walk offset u: distance walked along the query from the alignment start (strand '+': q = qs + u;
strand '-': the walk runs backward from qe, base at u is q = qe - 1 - u). Targets always run forward.
"""
import re

import numpy as np
import pandas as pd

CIG = re.compile(r"(\d+)([=XIDM])")
OPS = {"=": 0, "X": 1, "I": 2, "D": 3, "M": 4}
QADV = np.array([1, 1, 1, 0, 1])
TADV = np.array([1, 1, 0, 1, 1])
ISM = np.array([1, 0, 0, 0, 0])


def parse(cg):
    p = CIG.findall(cg)
    n = np.fromiter((int(a) for a, _ in p), dtype=np.int64, count=len(p))
    o = np.fromiter((OPS[b] for _, b in p), dtype=np.int8, count=len(p))
    return o, n


def identity(cg):
    o, n = parse(cg)
    cols = n.sum()
    return float(n[o == 0].sum() / cols) if cols else 0.0


def record_runs(cg):
    """Arrays over ops: op, length, and cumulative Q, T, M, C at each op START (plus a final total)."""
    o, n = parse(cg)
    q = n * QADV[o]
    t = n * TADV[o]
    m = n * ISM[o]
    z = np.zeros(1, np.int64)
    return dict(o=o, n=n, Q=np.concatenate([z, np.cumsum(q)]), T=np.concatenate([z, np.cumsum(t)]),
                M=np.concatenate([z, np.cumsum(m)]), C=np.concatenate([z, np.cumsum(n)]))


def at(r, u):
    """T, M, C at query walk offsets u (array)."""
    u = np.asarray(u, np.int64)
    qa = QADV[r["o"]]
    # last op whose start <= u among ops that advance the query (deletions have zero query length)
    i = np.searchsorted(r["Q"][:-1], u, side="right") - 1
    i = np.clip(i, 0, len(r["o"]) - 1)
    # if op i does not advance the query (a deletion), step back to the previous query-advancing op's end
    frac = u - r["Q"][i]
    adv = qa[i] == 1
    frac = np.where(adv, frac, 0)
    o = r["o"][i]
    T = r["T"][i] + np.where(adv & (TADV[o] == 1), frac, 0)
    M = r["M"][i] + np.where(adv & (ISM[o] == 1), frac, 0)
    C = r["C"][i] + frac
    return T, M, C


def expand(cg, qs, qe, ts, strand):
    """Per aligned base (= or X): query positions, target positions, is_match."""
    o, n = parse(cg)
    q_off = np.concatenate([[0], np.cumsum(n * QADV[o])])[:-1]
    t_off = np.concatenate([[0], np.cumsum(n * TADV[o])])[:-1]
    keep = o <= 1
    o, n, q_off, t_off = o[keep], n[keep], q_off[keep], t_off[keep]
    tot = int(n.sum())
    if tot == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
    within = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
    u = np.repeat(q_off, n) + within
    t = ts + np.repeat(t_off, n) + within
    q = qs + u if strand == "+" else qe - 1 - u
    return q, t, np.repeat(o == 0, n)


def bin_map(recs, a_len, b_len, bin_size=128, min_block=5000):
    """Same rules and output as homologous_worse align.bin_map (non-self pairs)."""
    recs = recs[recs.alen >= min_block]
    cols = ["a_bin", "b_bin", "n_aligned", "identity", "strand", "b_lo", "b_hi"]
    if recs.empty:
        return pd.DataFrame(columns=cols)
    qa, tb, mm, st = [], [], [], []
    for r in recs.itertuples():
        q, t, m = expand(r.cg, r.qs, r.qe, r.ts, r.strand)
        qa.append(q)
        tb.append(t)
        mm.append(m)
        st.append(np.full(len(q), 1 if r.strand == "+" else -1, dtype=np.int8))
    q, t, m, s = (np.concatenate(x) for x in (qa, tb, mm, st))
    ab, bb = q // bin_size, t // bin_size
    big = int(bb.max()) + 1
    key = ab * big + bb
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    nm = np.bincount(inv, weights=m.astype(np.float64))
    ss = np.bincount(inv, weights=s.astype(np.float64))
    g = pd.DataFrame({"a_bin": uk // big, "b_bin": uk % big, "n_aligned": cnt, "n_match": nm.astype(np.int64),
                      "strand": ss / cnt})
    g = g.sort_values("n_aligned", ascending=False)
    g = g.drop_duplicates("a_bin").drop_duplicates("b_bin")
    g["identity"] = g.n_match / g.n_aligned
    g["strand"] = np.where(g.strand >= 0, "+", "-")
    nb_a, nb_b = -(-a_len // bin_size), -(-b_len // bin_size)
    g = g[(g.a_bin < nb_a) & (g.b_bin < nb_b)]
    if g.empty:
        return pd.DataFrame(columns=cols)
    keep_b = np.full(int(ab.max()) + 1, -10, np.int64)
    keep_b[g.a_bin.values] = g.b_bin.values
    near = (keep_b[ab] >= 0) & (np.abs(bb - keep_b[ab]) <= 1)
    a2, t2 = ab[near], t[near]
    lo = np.full(len(keep_b), np.iinfo(np.int64).max)
    hi = np.full(len(keep_b), -1)
    np.minimum.at(lo, a2, t2)
    np.maximum.at(hi, a2, t2)
    g["b_lo"] = lo[g.a_bin.values].astype(np.int64)
    g["b_hi"] = hi[g.a_bin.values].astype(np.int64) + 1
    return g[cols].sort_values("a_bin").reset_index(drop=True)
