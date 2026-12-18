"""Step 4 (env mp_torch, CPU): write the pooled subset iter6_v6_lcl (same file layout as iter4_v6_lcl; lib/subset.py loads it).

iter6 = every row of iter4, in iter4's order (so iter4's embeddings are iter6's), with a HYBRID label:

Pair rows (bins.parquet, modalities.parquet)
  tier = "pooled"  a paralog row whose unit (step 2) pools >= MIN_PEOPLE people with >= MIN_PEOPLE_HALF people in each
                   half of every split. A, B, dT = log1p(100 x pooled FIRE fraction); kA, nA, kB, nB, depthA, depthB,
                   lenA, lenB = the pooled sums / fibres; dh1 ... dd from the two halves of the PEOPLE.
  tier = "single"  every other row (paralogs not found in enough people, allelic pairs): iter4's single-person values,
                   unchanged.
  *_ind            the row's own single-person value of every replaced column (all rows)
  unit             pooled rows: the pooled unit; single rows: an id of their own (so "one unit = one label")
  unit_raw, people, haps   the row's step-2 unit (-1: none), and how many people / haplotypes it pools (1 without)
  active           either copy's FIRE fraction >= TAU_FIRE (pooled rows: pooled fraction; single rows: own fraction)
  bin_weight       every family sums to 1; every unit of a family counts equally; a unit's rows share its weight
  Kinnex RNA: tier_rna = "pooled" where the unit has >= MIN_PEOPLE_RNA people with RNA (>= MIN_PEOPLE_HALF per half):
  A_rna, B_rna, dT_rna = log1p(pooled reads per million), confident_rna = True; otherwise iter4's values.
Normal bins (normal.parquet): pooled = the bin is found (step 3) in >= MIN_PEOPLE people, >= MIN_PEOPLE_HALF per half:
  A = log1p(100 x FIRE fraction pooled over ALL people that have it), k, n = pooled sums, people, haps; otherwise
  iter4's values (298 regions lie in centromeric satellite and cannot be lifted). A_ind, k_ind, n_ind: own haplotype.
  Kinnex RNA of normal bins is single-person (no genome-wide Kinnex tracks in dataset 6.0.0).
Matched normal pairs (normal_pairs.parquet, normal_pairs_halves.npz): iter4's pairs (b_subset/06: matched to the paralog
  test pairs on length, activity, depth, GC, position). Bin t of a normal pair is the counterpart of test bin t of
  its paralog pair. Where that paralog bin is in the pooled tier, the two normal bins are pooled over THE SAME PEOPLE
  and the same number of haplotypes per person as the paralog unit (so label depth and the people behind the
  replicate halves match); where it is single, the normal bins keep their single-person labels. Columns added:
  cp (counterpart row), tier, A1, A2, dT, people, haps, depth1, depth2 (fibres), active;
  normal_pairs_halves.npz: h1, h2 (splits, 2, rows) = the two halves of bin 1 / bin 2 (pooled rows: halves of the
  people; single rows: iter4's fibre halves).
halves.npz / modality_halves.npz: iter4's arrays with pair_fire_A/B, pair_rna_A/B and normal_fire replaced by the
  halves of the people at pooled rows / bins.
Usage: python 04_build.py
"""
import hashlib
import json
import os
import shutil
from datetime import date

import numpy as np
import pandas as pd

import pool_config as C

os.environ["PHR_SUBSET"] = C.SUBSET_IN
from lib import subset as dev  # noqa: E402

SRC, OUT = C.BENCH / C.SUBSET_IN, C.BENCH / C.SUBSET_OUT
lab = lambda f: np.log1p(100 * f)  # noqa: E731


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def people_halves():
    """(people names, g: (splits, people) 0 / 1 = the half of every person in every split) from step 2's splits."""
    sp = pd.read_csv(C.DATA / "units" / "splits.tsv", sep="\t")
    people = sorted(set(",".join(sp.half0).split(",")) | set(",".join(sp.half1).split(",")))
    g = np.zeros((len(sp), len(people)), np.int8)
    for s in sp.itertuples():
        g[s.split, [people.index(p) for p in s.half1.split(",")]] = 1
    return people, g


def pairs(b4, m4, H4, MH4):
    rows = pd.read_parquet(C.DATA / "units" / "rows.parquet")
    un = pd.read_parquet(C.DATA / "units" / "units.parquet")
    H = np.load(C.DATA / "units" / "halves.npz")
    u = b4.i.map(pd.Series(rows.unit.to_numpy(), index=rows.i.to_numpy())).fillna(-1).astype(np.int64).to_numpy()
    par = b4.kind.isin(C.PARALOG).to_numpy()
    conf = (un.people.to_numpy() >= C.MIN_PEOPLE) & (H["fire_people"].min((0, 1)) >= C.MIN_PEOPLE_HALF)
    pooled = par & (u >= 0)
    pooled[pooled] = conf[u[pooled]]
    assert b4.confident.to_numpy()[u >= 0].all()
    ip, uu = np.flatnonzero(pooled), u[pooled]
    b, m = b4.copy(), m4.copy()
    g = lambda c: un[c].to_numpy()[uu]  # noqa: E731
    for c in ("A", "B", "dT", "depthA", "depthB", "kA", "nA", "kB", "nB", "lenA", "lenB", "bin_weight",
              "dh1", "dh2", "ah1", "ah2", "bh1", "bh2", "dd", "aa", "bb"):
        b[c + "_ind"] = b[c]
    fA, fB = g("kA") / g("nA"), g("kB") / g("nB")
    def setcol(tab, col, idx, v):
        x = tab[col].to_numpy(copy=True)
        x[idx] = v
        tab[col] = x
    setcol(b, "A", ip, lab(fA).astype(np.float32))
    setcol(b, "B", ip, lab(fB).astype(np.float32))
    setcol(b, "dT", ip, (lab(fA) - lab(fB)).astype(np.float32))
    for s in "AB":
        setcol(b, "k" + s, ip, g("k" + s))
        setcol(b, "n" + s, ip, g("n" + s))
        setcol(b, "depth" + s, ip, g("f" + s))
        setcol(b, "len" + s, ip, g("n" + s) / g("f" + s))
    hA, hB = lab(H["fire_A"][:, :, uu].astype(np.float64)), lab(H["fire_B"][:, :, uu].astype(np.float64))
    for col, v in (("ah1", hA[:, 0].mean(0)), ("ah2", hA[:, 1].mean(0)), ("bh1", hB[:, 0].mean(0)), ("bh2", hB[:, 1].mean(0)),
                   ("aa", (hA[:, 0] * hA[:, 1]).mean(0)), ("bb", (hB[:, 0] * hB[:, 1]).mean(0)),
                   ("dd", ((hA[:, 0] - hB[:, 0]) * (hA[:, 1] - hB[:, 1])).mean(0))):
        setcol(b, col, ip, v)
    setcol(b, "dh1", ip, hA[:, 0].mean(0) - hB[:, 0].mean(0))
    setcol(b, "dh2", ip, hA[:, 1].mean(0) - hB[:, 1].mean(0))
    b["tier"] = np.where(pooled, "pooled", "single")
    b["unit_raw"] = u
    U = len(un)
    b["unit"] = np.where(pooled, u, U + np.arange(len(b)))
    b["people"] = np.where(u >= 0, un.people.to_numpy()[np.maximum(u, 0)], 1)
    b["haps"] = np.where(u >= 0, un.haps.to_numpy()[np.maximum(u, 0)], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        act = np.maximum(np.nan_to_num((b.kA_ind / b.nA_ind).to_numpy(float)),
                         np.nan_to_num((b.kB_ind / b.nB_ind).to_numpy(float))) >= C.TAU_FIRE
    act[ip] = np.maximum(fA, fB) >= C.TAU_FIRE
    b["active"] = act
    nu = b.groupby("family_a").unit.transform("nunique").to_numpy()
    nr = b.groupby("unit").unit.transform("size").to_numpy()
    b["bin_weight"] = 1.0 / (nu * nr)
    # ---- Kinnex RNA
    L = un.L.to_numpy()
    rconf_u = (un.people_rna.to_numpy() >= C.MIN_PEOPLE_RNA) & (H["rna_people"].min((0, 1)) >= C.MIN_PEOPLE_HALF) & (L > 0)
    pr = par & (u >= 0)
    pr[pr] = rconf_u[u[pr]]
    ir, ur = np.flatnonzero(pr), u[pr]
    for c in ("A_rna", "B_rna", "dT_rna", "confident_rna", "dh1_rna", "dh2_rna", "ah1_rna", "ah2_rna", "bh1_rna",
              "bh2_rna", "dd_rna", "aa_rna", "bb_rna"):
        m[c + "_ind"] = m[c]
    rA, rB = un.cA.to_numpy()[ur] / L[ur], un.cB.to_numpy()[ur] / L[ur]
    setcol(m, "A_rna", ir, np.log1p(rA).astype(np.float32))
    setcol(m, "B_rna", ir, np.log1p(rB).astype(np.float32))
    setcol(m, "dT_rna", ir, (np.log1p(rA) - np.log1p(rB)).astype(np.float32))
    cr = m.confident_rna.fillna(False).to_numpy(bool).copy()
    cr[ir] = True
    m["confident_rna"] = cr
    rhA, rhB = np.log1p(H["rna_A"][:, :, ur].astype(np.float64)), np.log1p(H["rna_B"][:, :, ur].astype(np.float64))
    for col, v in (("ah1_rna", rhA[:, 0].mean(0)), ("ah2_rna", rhA[:, 1].mean(0)), ("bh1_rna", rhB[:, 0].mean(0)),
                   ("bh2_rna", rhB[:, 1].mean(0)), ("aa_rna", (rhA[:, 0] * rhA[:, 1]).mean(0)),
                   ("bb_rna", (rhB[:, 0] * rhB[:, 1]).mean(0)),
                   ("dd_rna", ((rhA[:, 0] - rhB[:, 0]) * (rhA[:, 1] - rhB[:, 1])).mean(0))):
        setcol(m, col, ir, v)
    setcol(m, "dh1_rna", ir, rhA[:, 0].mean(0) - rhB[:, 0].mean(0))
    setcol(m, "dh2_rna", ir, rhA[:, 1].mean(0) - rhB[:, 1].mean(0))
    m["tier_rna"] = np.where(pr, "pooled", "single")
    m["people_rna"] = np.where(u >= 0, un.people_rna.to_numpy()[np.maximum(u, 0)], 1)
    with np.errstate(invalid="ignore"):
        ar = cr & (np.maximum(np.nan_to_num(np.expm1(m.A_rna.to_numpy(float))), np.nan_to_num(np.expm1(m.B_rna.to_numpy(float)))) >= C.TAU_RNA)
    m["active_rna"] = ar
    # ---- halves
    h = dict(H4)
    for k, v in (("pair_fire_A", hA), ("pair_fire_B", hB)):
        x = np.array(h[k])
        x[:, :, ip] = v.astype(np.float32)
        h[k] = x
    mh = dict(MH4)
    for k, v in (("pair_rna_A", rhA), ("pair_rna_B", rhB)):
        x = np.array(mh[k])
        x[:, :, ir] = v.astype(np.float32)
        mh[k] = x
    # per-person haplotype counts of the pooled units that hold iter4 rows (for the matched normal pairs)
    B = pd.read_parquet(C.BINS, columns=["hap_a"])
    need = np.unique(uu)
    r = rows[rows.unit.isin(need)]
    r = r.assign(hap=B.hap_a.to_numpy()[r.i.to_numpy()])[["unit", "individual", "hap"]].drop_duplicates()
    return b, m, h, mh, pooled, r


def normal(nb4, H4, people, g):
    z = np.load(C.DATA / "normal" / "people.npz")
    assert list(z["people"]) == people
    K, N = z["k"].astype(np.float64), z["n"].astype(np.float64)
    npeople = (N > 0).sum(0)
    half_people = np.stack([np.stack([((N > 0) & (g[s] == h)[:, None]).sum(0) for h in (0, 1)]) for s in range(len(g))])
    pooled = (npeople >= C.MIN_PEOPLE) & (half_people.min((0, 1)) >= C.MIN_PEOPLE_HALF)
    nb = nb4.copy()
    for c in ("A", "k", "n"):
        nb[c + "_ind"] = nb[c]
    Ks, Ns = K.sum(0), N.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        nb["A"] = np.where(pooled, lab(Ks / Ns), nb.A_ind).astype(np.float32)
    nb["k"], nb["n"] = np.where(pooled, Ks, nb.k_ind).astype(np.int64), np.where(pooled, Ns, nb.n_ind).astype(np.int64)
    nb["tier"] = np.where(pooled, "pooled", "single")
    nb["people"], nb["haps"] = np.where(pooled, npeople, 1), np.where(pooled, z["haps"].sum(0), 1)
    hN = np.array(H4["normal_fire"])
    ip = np.flatnonzero(pooled)
    for s in range(len(g)):
        for hh in (0, 1):
            mk = g[s] == hh
            with np.errstate(invalid="ignore", divide="ignore"):
                hN[s, hh, ip] = lab(K[mk][:, ip].sum(0) / N[mk][:, ip].sum(0)).astype(np.float32)
    return nb, hN


def normal_pairs(b, pooled, unit_haps, nb4, H4, people, g):
    """Pooled labels of the matched normal pairs (see module docstring)."""
    NP = pd.read_parquet(SRC / "normal_pairs.parquet")
    M = pd.read_csv(SRC / "normal_match.tsv", sep="\t")
    # counterpart: test bin t of the matched paralog pair (b_subset/06's units: confident test bins in table order)
    tb = b.kind.isin(C.PARALOG).to_numpy() & (b.fold_a == b.fold_b).to_numpy() & ~b.exclude_test.to_numpy(bool) & \
        b.confident.to_numpy(bool)
    it = np.flatnonzero(tb)
    uid = b.pair_uid.to_numpy()[it]
    t = pd.Series(np.arange(len(it))).groupby(uid).cumcount().to_numpy()
    cp_of = pd.Series(it, index=pd.MultiIndex.from_arrays([uid, t]))
    o1 = NP.unit.map(M.set_index("unit").o1).to_numpy()
    key = pd.MultiIndex.from_arrays([NP.unit.to_numpy(), NP.j.to_numpy() - o1])
    cp = cp_of.reindex(key).fillna(-1).astype(np.int64).to_numpy()
    assert (cp >= 0).all(), "a normal pair bin has no paralog counterpart"
    want = pooled[cp]
    # per-haplotype counts of the normal bins
    haps = [f"{p}.{h}" for p in people for h in (1, 2)]
    N = len(nb4)
    KH, NH = np.zeros((len(haps), N), np.float32), np.zeros((len(haps), N), np.float32)
    for a, hp in enumerate(haps):
        z = np.load(C.DATA / "normal" / "hap" / f"{hp}.npz")
        good = z["ok"] & (z["n"] / C.BIN >= C.NORMAL_MIN_DEPTH)
        KH[a], NH[a] = np.where(good, z["k"], 0), np.where(good, z["n"], 0)
    # haplotypes per person of every needed unit
    units = np.unique(b.unit_raw.to_numpy()[cp[want]])
    cnt = np.zeros((len(units), len(people)), np.int8)
    uh = unit_haps[unit_haps.unit.isin(units)]
    np.add.at(cnt, (np.searchsorted(units, uh.unit.to_numpy()), pd.Categorical(uh.individual, categories=people).codes), 1)
    R, S, P = len(NP), len(g), len(people)
    i1, i2 = NP.i1.to_numpy(), NP.i2.to_numpy()
    own_p = pd.Categorical(NP.hap.str.split(".").str[0], categories=people).codes
    own_h = NP.hap.str.split(".").str[1].astype(int).to_numpy() - 1
    rng = np.random.default_rng(C.SEED)
    A1, A2 = nb4.A.to_numpy(np.float32)[i1].copy(), nb4.A.to_numpy(np.float32)[i2].copy()
    d1 = (nb4.n / C.BIN).to_numpy(np.float32)[i1].copy()
    d2 = (nb4.n / C.BIN).to_numpy(np.float32)[i2].copy()
    fr = np.nan_to_num((nb4.k / nb4.n).to_numpy(float))
    f1, f2 = fr[i1].copy(), fr[i2].copy()
    h1, h2 = np.array(H4["normal_fire"][:, :, i1]), np.array(H4["normal_fire"][:, :, i2])
    npp, nhh = np.ones(R, np.int16), np.ones(R, np.int16)
    tier = np.full(R, "single", object)
    idx = np.flatnonzero(want)
    for a in range(0, len(idx), 50_000):
        r = idx[a:a + 50_000]
        n = len(r)
        c = cnt[np.searchsorted(units, b.unit_raw.to_numpy()[cp[r]])].T                # (P, n) haplotypes wanted
        k1, n1 = KH[:, i1[r]].reshape(P, 2, n), NH[:, i1[r]].reshape(P, 2, n)
        k2, n2 = KH[:, i2[r]].reshape(P, 2, n), NH[:, i2[r]].reshape(P, 2, n)
        av = (n1 > 0) & (n2 > 0)                                                        # found in both bins
        pref = rng.integers(0, 2, (P, n))                                               # which haplotype when one of two
        pref[own_p[r], np.arange(n)] = own_h[r]                                         # own person: the bin's haplotype
        one = np.stack([pref == 0, pref == 1], 1) & av
        one |= av & ~av[:, ::-1]                                                        # only one found: that one
        use = np.where((c == 2)[:, None, :], av, np.where((c == 1)[:, None, :], one, False))
        K1, N1, K2, N2 = (k1 * use).sum(1), (n1 * use).sum(1), (k2 * use).sum(1), (n2 * use).sum(1)   # (P, n)
        got = N1 > 0
        hp = np.stack([np.stack([(got & (g[s] == hh)[:, None]).sum(0) for hh in (0, 1)]) for s in range(S)])
        ok = (got.sum(0) >= C.MIN_PEOPLE) & (hp.min((0, 1)) >= C.MIN_PEOPLE_HALF)
        ro = r[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            A1[ro], A2[ro] = lab(K1.sum(0) / N1.sum(0))[ok], lab(K2.sum(0) / N2.sum(0))[ok]
            f1[ro], f2[ro] = (K1.sum(0) / N1.sum(0))[ok], (K2.sum(0) / N2.sum(0))[ok]
            for s in range(S):
                for hh in (0, 1):
                    mk = g[s] == hh
                    h1[s, hh, ro] = lab(K1[mk].sum(0) / N1[mk].sum(0))[ok]
                    h2[s, hh, ro] = lab(K2[mk].sum(0) / N2[mk].sum(0))[ok]
        d1[ro], d2[ro] = (N1.sum(0) / C.BIN)[ok], (N2.sum(0) / C.BIN)[ok]
        npp[ro], nhh[ro] = got.sum(0)[ok], use.sum((0, 1))[ok]
        tier[ro] = "pooled"
    NP = NP.assign(cp=cp, tier=tier, cp_tier=np.where(want, "pooled", "single"), A1=A1, A2=A2, dT=A1 - A2, people=npp,
                   haps=nhh, depth1=d1, depth2=d2, active=np.maximum(f1, f2) >= C.TAU_FIRE,
                   cp_people=b.people.to_numpy()[cp], cp_haps=b.haps.to_numpy()[cp],
                   cp_depth=((b.depthA + b.depthB) / 2).to_numpy()[cp], cp_active=b.active.to_numpy()[cp])
    return NP, h1, h2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b4, m4 = dev.load_bins(), dev.load_modalities()
    H4, MH4 = dev.halves(), dev.modality_halves()
    nb4 = dev.load_normal()
    people, g = people_halves()
    b, m, h, mh, pooled, unit_haps = pairs(b4, m4, H4, MH4)
    par = b.kind.isin(C.PARALOG).to_numpy()
    cf = b.confident.to_numpy(bool)
    print(f"iter4 rows {len(b4):,} (paralog {par.sum():,}, FIRE-confident paralog {int((par & cf).sum()):,}); pooled tier "
          f"{pooled.sum():,} rows = {pooled.sum() / (par & cf).sum():.1%} of the confident paralog rows, "
          f"{b[pooled].unit.nunique():,} units, {b[pooled].family_a.nunique():,} of {b[par & cf].family_a.nunique():,} families",
          flush=True)
    nb, hN = normal(nb4, H4, people, g)
    h["normal_fire"] = hN
    print(f"normal bins pooled: {(nb.tier == 'pooled').mean():.1%}; fibres per pooled bin (median) "
          f"{np.median((nb.n / C.BIN)[nb.tier == 'pooled']):.0f}", flush=True)
    NP, h1, h2 = normal_pairs(b, pooled, unit_haps, nb4, H4, people, g)
    print(f"matched normal pairs: {len(NP):,} bins, counterpart pooled {np.mean(NP.cp_tier == 'pooled'):.1%}, pooled "
          f"{np.mean(NP.tier == 'pooled'):.1%}", flush=True)
    b.to_parquet(OUT / "bins.parquet", index=False)
    m.to_parquet(OUT / "modalities.parquet", index=False)
    nb.to_parquet(OUT / "normal.parquet", index=False)
    NP.to_parquet(OUT / "normal_pairs.parquet", index=False)
    np.savez(OUT / "halves.npz", **h)
    np.savez(OUT / "modality_halves.npz", **mh)
    np.savez(OUT / "normal_pairs_halves.npz", h1=h1.astype(np.float32), h2=h2.astype(np.float32))
    for f in ("normal_modalities.parquet", "normal_regions.tsv", "normal_pairs_random.parquet", "normal_match.tsv",
              "families.tsv", "intervals.tsv", "pairs.tsv"):
        shutil.copy2(SRC / f, OUT / f)
    pc = b[pooled]
    man = dict(dev_version=C.SUBSET_OUT, created=str(date.today()), derived_from=C.SUBSET_IN, builder="3_benchmark/c_pooled",
               dataset_version="6.0.0", source="dataset 6.0.0",
               parameters=dict(min_people=C.MIN_PEOPLE, min_people_half=C.MIN_PEOPLE_HALF, min_people_rna=C.MIN_PEOPLE_RNA,
                               tau_fire=C.TAU_FIRE, tau_rna=C.TAU_RNA, b_tol=C.B_TOL, n_splits=C.N_SPLITS,
                               local_w=C.LOCAL_W, local_min_id=C.LOCAL_MIN_ID, normal_max_shift=C.NORMAL_MAX_SHIFT,
                               seed=C.SEED),
               bins=len(b), paralog_rows=int(par.sum()), confident_paralog_rows=int((par & cf).sum()),
               families=int(b.family_a.nunique()), paralog_families_confident=int(b[par & cf].family_a.nunique()),
               pooled=dict(rows=int(pooled.sum()), units=int(pc.unit.nunique()), families=int(pc.family_a.nunique()),
                           active_rows=int(pc.active.sum()), active_units=int(pc[pc.active].unit.nunique()),
                           active_families=int(pc[pc.active].family_a.nunique()),
                           mean_people=float(pc.drop_duplicates("unit").people.mean()),
                           mean_fibres=float(pc.drop_duplicates("unit").depthA.mean()),
                           families_per_fold={int(k): int(v) for k, v in pc.drop_duplicates("family_a").fold_a.value_counts().sort_index().items()},
                           kinds={k: int(v) for k, v in pc.kind.value_counts().items()}),
               single=dict(confident_paralog_rows=int((par & cf & ~pooled).sum()),
                           families=int(b[par & cf & ~pooled].family_a.nunique())),
               rna=dict(pooled_rows=int((m.tier_rna == "pooled").sum()),
                        pooled_families=int(b[(m.tier_rna == "pooled").to_numpy()].family_a.nunique())),
               normal=dict(bins=len(nb), pooled_bins=int((nb.tier == "pooled").sum()),
                           regions_not_lifted=int((nb.groupby("region").tier.agg(lambda x: (x == "pooled").mean()) == 0).sum()),
                           median_fibres_pooled=float(np.median((nb.n / C.BIN)[nb.tier == "pooled"])),
                           rna="single person"),
               normal_pairs=dict(bins=len(NP), pairs=int(NP.pair.nunique()), pooled_bins=int((NP.tier == "pooled").sum()),
                                 counterpart_pooled_bins=int((NP.cp_tier == "pooled").sum())),
               people=len(people),
               md5={f: md5(OUT / f) for f in ("bins.parquet", "modalities.parquet", "normal.parquet", "normal_pairs.parquet",
                                              "halves.npz", "normal_pairs_halves.npz")})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "md5"}, indent=1))


if __name__ == "__main__":
    main()
