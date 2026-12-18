"""Step 21: folds, family weights and allelic-locus exclusions for one linking setting (P1 folds, P1/P2 weights).

Units. A bin belongs to the family of its copy-A segment (fam_a) and its copy-B segment (fam_b); for most bins these
are the same family. Masked segments (bridges, step 20) take family MASKED. Unique allelic loci are their own families
(AL:<locus>); duplicated allelic pairs use their segments' families.
Fold assignment. Whole families go to one of N_FOLDS folds, in every genome. Families are taken largest first (by
their largest share of any measure). A family with sequence proximity to families already placed (affinity: shared
segment boundaries, near-identical sequence >= LEAK_MIN_ID over >= LEAK_MIN_ALN, cross-family pairs; see affinity())
joins the fold holding most of that affinity, if that fold has room (every measure stays <= (1 + FOLD_BALANCE_TOL) x
the mean fold load so far); this keeps a fold's test windows out of other folds' training windows (step 22). Otherwise
it goes to the fold furthest below target across the measures, weighted by the family's own composition
(argmin_k sum_m x_fm (load_km - 1/K)). Measures (each normalized by its total):
confident bins; reliable-difference mass (sum of dd over confident bins, floored at 0 per family); PHR-containing
families; families with a hard pair (noise v2, FIRE); confident bins of each pair kind (PHR, PHR_SD, SD, AL_dup);
of each identity tier (core >= 95%, older 90-95%) and each length tier (short < 10 kb, long). Unique allelic loci
are assigned the same way among themselves (confident bins, difference mass).
A bin is test data of fold k if fold_a == fold_b == k, training data of fold k if neither is k; otherwise it is not
used in fold k. Masked bins are never used.
Weights. Every family should count equally: pair_weight = 1 / (number of pairs, over all people, with confident bins
in the family); bin_weight = pair_weight / (that pair's confident bins in the family). The bin weights of each
family's confident bins sum to 1. Evaluation should use the same weights (family-averaged metrics).
Unique allelic loci near held-out families. A unique locus within AL_FLANK_EXCLUDE of a duplicated locus whose
family is in fold k is kept out of fold k's training (al_exclude_folds bitmask).
Outputs ($DATA/v2/families/<setting>/): units.parquet, families.tsv, al_loci.tsv, affinity.parquet, folds_info.json;
results/21_folds_<setting>.tsv
Setting 'v1def' (the v1 definition on v2 data, step 20_v1def) is balanced on confident bins only, as v1 was (no affinity).
Usage: python 21_folds.py <setting> [...]
"""
import importlib
import json
import sys
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import dx2
from v2io import pairs_all

KINDS = ["PHR", "PHR_SD", "SD", "AL_dup"]
HALF = dx2.WIN // 2


def units_of(ind, fam):
    b = pd.read_parquet(dx2.DATA / "bins" / f"{ind}.parquet",
                        columns=["pair_uid", "seg_a", "seg_b", "confident", "dd"])
    p, _ = pairs_all(ind, bm_columns=["pair_uid"])
    lab = pd.read_csv(dx2.DATA / "noise" / ind / "pairs_fire.tsv", sep="\t", usecols=["pair_uid", "label"])
    p = p.merge(lab, on="pair_uid", how="left")
    b["fam_a"] = b.seg_a.map(fam).fillna("")
    b["fam_b"] = b.seg_b.map(fam).fillna("")
    al = b.pair_uid.map(p.set_index("pair_uid").kind) == "AL_unique"
    loc = b.pair_uid.str.split("|").str[1]
    b.loc[al, "fam_a"] = "AL:" + loc[al]
    b.loc[al, "fam_b"] = "AL:" + loc[al]
    b["ddc"] = np.where(b.confident, b.dd, 0.0)
    u = b.groupby(["pair_uid", "fam_a", "fam_b"], sort=False).agg(n_bins=("confident", "size"),
                                                                 n_conf=("confident", "sum"),
                                                                 dd_sum=("ddc", "sum")).reset_index()
    cols = ["pair_uid", "kind", "label", "individual"] + [c for c in ["id_tier", "len_tier", "allelic_tier"] if c in p]
    u = u.merge(p[cols], on="pair_uid", how="left")
    return u


def affinity(fam_of_seg, U):
    """Sequence proximity between families, as weighted edges (f, g, type, w in bp). Affinity steers WHICH fold a
    family joins, so that sequence one fold tests on is not inside another fold's training windows; homology edges
    also define independent units (independent_units). Edge types:
      boundary   contiguous segments of one region in different families (every haplotype): their 2 kb windows overlap
                 by construction; w = bases within WIN/2 of the boundary on both sides. Also library projections (below)
                 whose reach zones overlap but whose sequence does not.
      homology   every library alignment (step 15) of >= LEAK_MIN_ALN at >= LEAK_MIN_ID, any locus: a query segment
                 projected onto the representative overlaps a representative segment of another family by
                 >= LEAK_MIN_ALN of sequence (allelic copies that landed in another family, near-identical paralogs not
                 linked at the link length); w = overlap of the two WIN/2 reach zones. And core-tier (>= 95%) pairs of
                 >= LEAK_MIN_ALN whose two copies are in different families; w = bins x BIN.
      pair_older older-tier (90-95%) pairs whose two copies are in different families; w = bins x BIN"""
    S22 = importlib.import_module("22_leakage")
    lib = pd.read_csv(dx2.DATA / "library" / "library.tsv", sep="\t")
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    flank = dict(zip(lib.lib_id, lib.flank_left))
    edges, rep, proj = [], [], []
    for p in dx2.PEOPLE:
        segs = pd.read_parquet(dx2.DATA / "regions" / p / "segments.parquet", columns=["seg", "hap", "region_id",
                                                                                     "start", "end"])
        segs["key"] = segs.hap + "|" + segs.region_id
        segs = segs.sort_values(["key", "start"]).reset_index(drop=True)
        segs["family"] = segs.seg.map(fam_of_seg)
        ln = (segs.end - segs.start).values
        same_reg = segs.key.values[1:] == segs.key.values[:-1]
        fa, fb = segs.family.values[:-1], segs.family.values[1:]
        m = same_reg & (fa != fb)
        edges.append(pd.DataFrame({"f": fa[m], "g": fb[m], "type": "boundary",
                                   "w": (np.minimum(ln[:-1], HALF) + np.minimum(ln[1:], HALF))[m]}))
        r = segs[segs.key.isin(flank)]
        rep.append(pd.DataFrame({"lib_id": r.key.values, "family": r.family.values,
                                 "lo": r.start.values + r.key.map(flank).values,
                                 "hi": r.end.values + r.key.map(flank).values}))
        regs = pd.read_csv(dx2.DATA / "regions" / p / "regions.tsv", sep="\t", usecols=["hap", "region_id", "start"])
        for hid in dx2.haps(p):
            proj.append(S22.projected_segments(hid, segs[segs.hap == hid], loci, lib, regs[regs.hap == hid],
                                               same_locus_only=False, min_id=dx2.LEAK_MIN_ID,
                                               min_alen=dx2.LEAK_MIN_ALN))
    rep = pd.concat(rep, ignore_index=True).sort_values(["lib_id", "lo"])
    proj = pd.concat(proj, ignore_index=True)
    proj["family"] = proj.seg.map(fam_of_seg)
    rep_by = {k: (g.lo.values, g.hi.values, g.family.values) for k, g in rep.groupby("lib_id")}
    for lid, g in proj.groupby("lib_id"):
        R = rep_by.get(lid)
        if R is None:
            continue
        rlo, rhi, rf = R
        zlo, zhi = g.lo.values - HALF, g.hi.values + HALF
        j0 = np.searchsorted(rhi + HALF, zlo, side="right")
        j1 = np.searchsorted(rlo - HALF, zhi, side="left")
        n = np.maximum(j1 - j0, 0)
        if not n.any():
            continue
        i = np.repeat(np.arange(len(g)), n)
        j = np.repeat(j0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        ov = np.minimum(zhi[i], rhi[j] + HALF) - np.maximum(zlo[i], rlo[j] - HALF)
        seq_ov = np.minimum(g.hi.values[i], rhi[j]) - np.maximum(g.lo.values[i], rlo[j])
        fq = g.family.values[i]
        k = (ov >= dx2.LEAK_MIN_ALN) & (fq != rf[j])
        edges.append(pd.DataFrame({"f": fq[k], "g": rf[j][k], "w": ov[k],
                                   "type": np.where(seq_ov[k] >= dx2.LEAK_MIN_ALN, "homology", "boundary")}))
    x = U[U.fam_a != U.fam_b]
    hom = (x.id_tier == "core") & (x.n_bins * dx2.BIN >= dx2.LEAK_MIN_ALN)
    edges.append(pd.DataFrame({"f": x.fam_a.values, "g": x.fam_b.values, "w": x.n_bins.values * dx2.BIN,
                               "type": np.where(hom, "homology", "pair_older")}))
    E = pd.concat(edges, ignore_index=True).dropna()
    E = E[~E.f.isin(["MASKED", "UNLINKED"]) & ~E.g.isin(["MASKED", "UNLINKED"]) & (E.f != E.g)]
    a, b = np.where(E.f.values < E.g.values, E.f.values, E.g.values), np.where(E.f.values < E.g.values, E.g.values, E.f.values)
    E = pd.DataFrame({"f": a, "g": b, "type": E.type.values, "w": E.w.values.astype(float)})
    return E.groupby(["f", "g", "type"], sort=False).w.sum().reset_index()


def independent_units(families, aff):
    """Families joined by a homology edge (shared sequence at the leakage criterion, >= LEAK_MIN_ID over >= LEAK_MIN_ALN:
    an allelic copy that landed in another family, a near-identical paralog not linked at the link length, a core-tier
    pair spanning two families) are not independent: connected components over homology edges = independent units."""
    pos = pd.Series(np.arange(len(families)), index=families)
    h = aff[aff.type == "homology"] if aff is not None else pd.DataFrame(columns=["f", "g"])
    ia, ib = h.f.map(pos), h.g.map(pos)
    ok = ia.notna() & ib.notna()
    m = coo_matrix((np.ones(int(ok.sum())), (ia[ok].astype(int), ib[ok].astype(int))), shape=(len(pos), len(pos)))
    return pd.Series(connected_components(m, directed=False)[1], index=families)


def assign(fam_tab, measures, K, aff=None, tol=dx2.FOLD_BALANCE_TOL):
    """Fold per family. Families with measured quantities are taken largest first. Without affinity (or when no
    neighbour is placed yet, or no fold has room) a family goes to the fold furthest below target across the measures,
    weighted by its own composition: argmin_k sum_m x_fm (load_km - 1/K). With affinity, it joins the fold holding the
    most affinity to its already placed neighbours among folds with room: every measure the family carries stays
    <= (1 + tol) x the mean fold load of everything placed so far (including it). Families without measured
    quantities (no confident bins; still training sequence for other folds) follow their neighbours, else a stable
    hash of their id; they are placed last, twice (the second pass sees every neighbour). Then up to FOLD_REFINE_PASSES
    refinement passes: a family moves to the fold holding most of its affinity if every measure it carries keeps both
    folds within (1 +- tol) / K."""
    X = fam_tab[measures].to_numpy(float)
    tot = X.sum(0)
    tot[tot == 0] = 1
    X = X / tot
    n = len(X)
    load = np.zeros((K, X.shape[1]))
    placed = np.zeros(X.shape[1])
    fold = np.array([zlib.crc32(f.encode()) % K for f in fam_tab.index], int)
    nbr = [[] for _ in range(n)]
    if aff is not None and len(aff):
        aff = aff.groupby(["f", "g"], sort=False).w.sum().reset_index()
        pos = pd.Series(np.arange(n), index=fam_tab.index)
        ia, ib = aff.f.map(pos), aff.g.map(pos)
        ok = ia.notna() & ib.notna()
        for u, v, w in zip(ia[ok].astype(int), ib[ok].astype(int), aff.w[ok].values):
            nbr[u].append((v, w))
            nbr[v].append((u, w))
    done = np.zeros(n, bool)

    def pull(i):
        a = np.zeros(K)
        for j, w in nbr[i]:
            if done[j]:
                a[fold[j]] += w
        return a

    xmax = X.max(1)
    for i in [i for i in np.argsort(-xmax, kind="stable") if xmax[i] > 0]:
        score = (X[i] * (load - 1 / K)).sum(1)
        a = pull(i)
        k = int(np.argmin(score))
        if a.max() > 0:
            m = X[i] > 0
            room = ((load[:, m] + X[i, m]) <= (1 + tol) * (placed[m] + X[i, m]) / K + 1e-12).all(1)
            if room.any():
                cand = np.flatnonzero(room)
                k = int(cand[np.lexsort((score[cand], -a[cand]))[0]])
        fold[i] = k
        load[k] += X[i]
        placed += X[i]
        done[i] = True
    rest = [i for i in np.argsort(-np.array([sum(w for _, w in nb) for nb in nbr]), kind="stable") if xmax[i] == 0]
    for _ in range(2):
        for i in rest:
            a = pull(i)
            if a.max() > 0:
                fold[i] = int(np.argmax(a))
            done[i] = True
    # refinement (local moves, as in balanced graph partitioning): a family moves to the fold holding most of its
    # affinity if that gains affinity and every measure it carries keeps both folds within (1 +- tol) / K
    hi, lo = (1 + tol) / K, (1 - tol) / K
    for _ in range(dx2.FOLD_REFINE_PASSES):
        moved = 0
        for i in np.argsort(-xmax, kind="stable"):
            if not nbr[i]:
                continue
            a = pull(i)
            k, c = int(np.argmax(a)), fold[i]
            if k == c or a[k] <= a[c]:
                continue
            m = X[i] > 0
            if m.any() and not ((load[k, m] + X[i, m] <= hi + 1e-12).all() and (load[c, m] - X[i, m] >= lo - 1e-12).all()):
                continue
            load[k] += X[i]
            load[c] -= X[i]
            fold[i] = k
            moved += 1
        if moved == 0:
            break
    return fold


def colocated(aff, fold):
    """Share of affinity weight whose two families share a fold."""
    if aff is None or not len(aff):
        return np.nan
    aff = aff.groupby(["f", "g"], sort=False).w.sum().reset_index()
    fa, fb = aff.f.map(fold), aff.g.map(fold)
    ok = fa.notna() & fb.notna()
    return float(aff.w[ok & (fa == fb)].sum() / max(aff.w[ok].sum(), 1))


def run(setting):
    od = dx2.DATA / "families" / setting
    nodes = pd.read_parquet(od / "nodes.parquet", columns=["seg", "family"])
    fam = nodes.set_index("seg").family
    U = pd.concat([units_of(i, fam) for i in dx2.PEOPLE], ignore_index=True)
    U.loc[U.fam_a == "", "fam_a"] = "UNLINKED"
    U.loc[U.fam_b == "", "fam_b"] = "UNLINKED"
    same = U[(U.fam_a == U.fam_b) & ~U.fam_a.isin(["MASKED", "UNLINKED"])]
    g = same.groupby("fam_a")
    F = pd.DataFrame({"conf": g.n_conf.sum(), "dd": g.dd_sum.sum().clip(lower=0),
                      "phr": g.kind.agg(lambda k: float(k.isin(["PHR", "PHR_SD"]).any())),
                      "hard": g.label.agg(lambda x: float((x == "hard").any()))})
    for k in KINDS:
        F[f"k_{k}"] = same[same.kind == k].groupby("fam_a").n_conf.sum()
    for t in ["core", "older"]:
        F[f"t_{t}"] = same[same.id_tier == t].groupby("fam_a").n_conf.sum()
    for t in ["short", "long"]:
        F[f"l_{t}"] = same[same.len_tier == t].groupby("fam_a").n_conf.sum()
    F = F.fillna(0)
    # families seen only through cross-family bins still need a fold
    extra = sorted((set(U.fam_a) | set(U.fam_b)) - set(F.index) - {"MASKED", "UNLINKED"})
    F = pd.concat([F, pd.DataFrame(0.0, index=extra, columns=F.columns)])
    F.index.name = "family"
    is_al = F.index.str.startswith("AL:")
    dupm = [c for c in F.columns if c not in ("k_AL_dup",)] + ["k_AL_dup"]
    F["fold"] = -1
    # v1def reproduces v1's rule: confident bins only (largest family first into the least-loaded fold)
    aff = affinity(fam, U)
    F.loc[~is_al, "fold"] = assign(F[~is_al], ["conf"] if setting == "v1def" else dupm, dx2.N_FOLDS,
                                   None if setting == "v1def" else aff)
    F["unit"] = -1
    F.loc[~is_al, "unit"] = independent_units(F.index[~is_al], aff).values
    F.loc[is_al, "fold"] = assign(F[is_al], ["conf", "dd"], dx2.N_FOLDS)
    fold = F.fold.to_dict()
    U["fold_a"] = U.fam_a.map(fold).fillna(-1).astype(int)
    U["fold_b"] = U.fam_b.map(fold).fillna(-1).astype(int)
    # weights: pairs with confident bins per family (family of copy A)
    npairs = U[U.n_conf > 0].groupby("fam_a").pair_uid.nunique()
    U["family_n_pairs"] = U.fam_a.map(npairs).fillna(0).astype(int)
    U["pair_weight"] = np.where(U.family_n_pairs > 0, 1.0 / U.family_n_pairs.clip(lower=1), 0.0)
    # a pair can form several units within one family (copy B in different families): share the pair weight
    pair_conf = U.groupby(["pair_uid", "fam_a"]).n_conf.transform("sum")
    U["bin_weight"] = np.where(U.n_conf > 0, U.pair_weight / pair_conf.clip(lower=1), 0.0)
    U.loc[U.fam_a.isin(["MASKED", "UNLINKED"]) | U.fam_b.isin(["MASKED", "UNLINKED"]), ["pair_weight", "bin_weight"]] = 0.0
    U.to_parquet(od / "units.parquet", index=False)
    F.to_csv(od / "families.tsv", sep="\t")
    # unique allelic loci near held-out duplicated families
    al = pd.read_csv(dx2.DATA / "allelic" / "loci_unique.tsv", sep="\t")
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t", usecols=["hap", "region_id", "locus"])
    segs = pd.read_parquet(od / "nodes.parquet", columns=["seg", "family"])
    segs["hap"] = segs.seg.str.split("|").str[0]
    segs["region_id"] = segs.seg.str.split("|").str[1]
    lf = segs.merge(loci, on=["hap", "region_id"])
    lf["fold"] = lf.family.map(fold)
    locus_folds = lf.dropna(subset=["fold"]).groupby("locus").fold.agg(lambda f: sorted(set(int(x) for x in f)))
    mask = []
    for s in al.near_dup_loci.fillna(""):
        fs = set()
        for lc in [x for x in s.split(",") if x]:
            fs |= set(locus_folds.get(lc, []))
        mask.append(int(sum(1 << f for f in fs)))
    al["al_exclude_folds"] = mask
    al["fold"] = ("AL:" + al.al_locus).map(fold).fillna(-1).astype(int)
    al.to_csv(od / "al_loci.tsv", sep="\t", index=False)
    # fold table
    rows = []
    sig = (F.hard > 0) & (F.conf > 0)
    for k in range(dx2.N_FOLDS):
        fk = F[(F.fold == k) & ~is_al]
        test = U[(U.fold_a == k) & (U.fold_b == k)]
        rows.append(dict(fold=k, families=len(fk), families_with_hard=int(sig[(F.fold == k) & ~is_al].sum()),
                         independent_units=int(fk[fk.conf > 0].unit.nunique()),
                         independent_units_with_hard=int(fk[(fk.hard > 0) & (fk.conf > 0)].unit.nunique()),
                         phr_families=int(fk.phr.sum()), confident_bins=int(fk.conf.sum()),
                         diff_mass=round(float(fk.dd.sum()), 1),
                         **{f"bins_{c}": int(fk[f"k_{c}"].sum()) for c in KINDS},
                         bins_core=int(fk.t_core.sum()), bins_older=int(fk.t_older.sum()),
                         bins_short=int(fk.l_short.sum()), bins_long=int(fk.l_long.sum()),
                         al_loci=int(((F.fold == k) & is_al).sum()),
                         al_confident_bins=int(F[(F.fold == k) & is_al].conf.sum()),
                         test_pairs=int(test.pair_uid.nunique()),
                         hard_pairs=int(test[test.label == "hard"].pair_uid.nunique())))
    T = pd.DataFrame(rows)
    T.to_csv(dx2.RES / f"21_folds_{setting}.tsv", sep="\t", index=False)
    cross = U[(U.fam_a != U.fam_b)]
    aff.to_parquet(od / "affinity.parquet", index=False)
    dup = F[~is_al & (F.conf > 0)]
    info = dict(units=len(U), affinity_edges=len(aff),
                affinity_used_for_folds=setting != "v1def",
                affinity_colocated_frac=colocated(aff, F.fold),
                families_with_confident_bins=int(len(dup)),
                independent_units_with_confident_bins=int(dup.unit.nunique()),
                independent_units_with_hard=int(dup[dup.hard > 0].unit.nunique()),
                largest_unit_conf_frac=float(dup.groupby("unit").conf.sum().max() / max(dup.conf.sum(), 1)),
                units_spanning_folds=int((dup.groupby("unit").fold.nunique() > 1).sum()),
                cross_family_conf_bins=int(cross.n_conf.sum()),
                cross_family_conf_frac=float(cross.n_conf.sum() / max(U.n_conf.sum(), 1)),
                masked_conf_bins=int(U[U.fam_a.eq("MASKED") | U.fam_b.eq("MASKED")].n_conf.sum()),
                unlinked_conf_bins=int(U[U.fam_a.eq("UNLINKED") | U.fam_b.eq("UNLINKED")].n_conf.sum()))
    (od / "folds_info.json").write_text(json.dumps(info, indent=1))
    print(T.to_string(index=False), "\n", info, flush=True)


if __name__ == "__main__":
    for s in (sys.argv[1:] or list(dx2.LINK_SETTINGS)):
        run(s)
