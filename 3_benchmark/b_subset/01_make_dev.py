"""Step 1: the dev subset, a small fixed sample of the dupli_expand dataset for fast iteration of every baseline and model.

Unit: whole families (family_a / family_b of the bins), so the dataset's split rules (dataset_utils.split, folds,
leakage bits) work unchanged on the subset. People: DEV_PEOPLE only (the 6 original genomes; a family's cost in model
windows grows with the number of haplotypes, so all 22 people made the subset ~12k Enformer windows). Per fold and kind
group (SD, PHR = PHR / PHR_SD, AL_dup, AL_unique: the group of the family's bins, families.tsv), DEV_FAMILIES[group]
families are drawn at random (DEV_SEED) among those with >= DEV_MIN_CONF confident bins in DEV_PEOPLE and an estimated
<= DEV_MAX_FAMILY_WINDOWS windows (distinct copy regions in DEV_PEOPLE, a region > 1 window counted by length): the
subset under-represents the largest families. A bin is kept when both its families are drawn (pairs between a drawn and
an undrawn family are dropped). With DEV_PHR_TEST (iter2 on), a PHR family is also eligible when it has >=
min_test_bins within-family PHR / PHR_SD test bins (confident, unmasked, both copies in its fold, not exclude_test) in
DEV_PEOPLE and <= its own max_family_windows: the PHR families that can be tested are large.
With DEV_CAPS (iter4), families have no window cap; their redundant rows are capped instead (cap_rows): per family of
a capped group (caps groups: {group: (people, copies)}), its people with the most confident bins (people in rank_last
last) and per person its copy regions with the most confident bins (ties at random, DEV_SEED); a bin is kept when both copies pass their family's
caps. Drawn families (not the included subset's) left with < DEV_MIN_CONF confident bins are dropped.
Kept rows are complete: every bins column, the counts (bins_counts.parquet) and i, the row in the full table.
Outputs ($DATA/dev/<DEV_VERSION>/): bins.parquet, families.tsv, pairs.tsv, intervals.tsv (merged genomic intervals of
all kept copies per haplotype: what a model must see), manifest.json (versions, parameters, sizes, md5)
Usage: python 01_make_dev.py
"""
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import subset_config as C  # noqa: E402

GROUPS = list(C.DEV_FAMILIES)


def family_groups():
    F = pd.read_csv(C.DX / "families.tsv", sep="\t")
    F["group"] = np.where(F.family.str.startswith("AL:"), "AL_unique",
                          np.where(F.k_PHR + F.k_PHR_SD > 0, "PHR", np.where(F.k_AL_dup > F.k_SD, "AL_dup", "SD")))
    return F


def family_cost(bins_file):
    """Per family in DEV_PEOPLE: confident bins and estimated windows (distinct copy regions, long ones by length)."""
    t = pd.read_parquet(bins_file, columns=["family_a", "family_b", "confident", "hap_a", "a", "hap_b", "b"],
                        filters=[("individual", "in", C.DEV_PEOPLE)])
    conf = t[t.confident].groupby("family_a").size().rename("conf_dev")
    reg = pd.read_csv(C.DX / "regions.tsv", sep="\t", usecols=["hap", "region_id", "start", "end"])
    reg["w"] = np.maximum(1, np.ceil((reg.end - reg.start) / C.DEV_WINDOW)).astype(int)
    reg = reg.set_index(["hap", "region_id"]).w
    u = pd.concat([t[["family_a", "hap_a", "a"]].set_axis(["family", "hap", "region_id"], axis=1),
                   t[["family_b", "hap_b", "b"]].set_axis(["family", "hap", "region_id"], axis=1)]).drop_duplicates()
    u["w"] = reg.reindex(pd.MultiIndex.from_frame(u[["hap", "region_id"]])).to_numpy()
    win = u.groupby("family").w.sum().rename("windows_est")
    return pd.concat([conf, win], axis=1).fillna(0)


def phr_test_bins(bins_file):
    """Per family: within-family PHR / PHR_SD test bins in DEV_PEOPLE (any fold: the family's own)."""
    t = pd.read_parquet(bins_file, columns=["family_a", "family_b", "fold_a", "fold_b", "confident", "masked",
                                            "exclude_test"],
                        filters=[("individual", "in", C.DEV_PEOPLE), ("kind", "in", ["PHR", "PHR_SD"])])
    t = t[(t.family_a == t.family_b) & t.confident & ~t.masked.astype(bool) & (t.fold_a == t.fold_b) & ~t.exclude_test]
    return t.groupby("family_a").size().rename("phr_test")


def eligible(F):
    cap = lambda w: np.inf if w is None else w  # noqa: E731  (None: no window cap, iter4)
    ok = (F.conf_dev >= C.DEV_MIN_CONF) & (F.windows_est <= cap(C.DEV_MAX_FAMILY_WINDOWS))
    if C.DEV_PHR_TEST:
        ok |= ((F.group == "PHR") & (F.phr_test >= C.DEV_PHR_TEST["min_test_bins"])
               & (F.windows_est <= cap(C.DEV_PHR_TEST["max_family_windows"])))
    return ok


def draw(F):
    """With SUBSETS[...]["include"] (an earlier subset), its families are kept first and the rest of each (fold, group)
    quota is drawn from the remaining eligible families: the new subset is a superset of the earlier one."""
    rng = np.random.default_rng(C.DEV_SEED)
    ok = F[eligible(F)]
    inc = C.SUBSETS[C.DEV_VERSION].get("include")
    keep = set(pd.read_csv(C.BENCH / inc / "families.tsv", sep="\t").family) if inc else set()
    out = []
    for (fold, grp), g in ok.groupby(["fold", "group"], sort=True):
        g0, g1 = g[g.family.isin(keep)], g[~g.family.isin(keep)]
        n = min(max(C.DEV_FAMILIES[grp] - len(g0), 0), len(g1))
        out.append(pd.concat([g0, g1.iloc[np.sort(rng.choice(len(g1), n, replace=False))]]))
    S = pd.concat(out, ignore_index=True)
    if inc:
        miss = keep - set(S.family)
        assert not miss, f"{len(miss)} families of {inc} are not eligible here"
    return S


def take_rows(path, idx, columns=None):
    """Rows idx (sorted global row numbers) of a parquet file (all columns, or `columns`), read row group by row group."""
    f = pq.ParquetFile(path)
    parts, off = [], 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [off, off + n])
        if hi > lo:
            parts.append(f.read_row_group(g, columns=columns).take(pa.array(idx[lo:hi] - off)))
        off += n
    return pa.concat_tables(parts)


def cap_rows(bins_file, idx, S):
    """DEV_CAPS: -> (idx of the kept rows, S without the drawn families left with too few confident bins, report)."""
    cap, inc = C.DEV_CAPS, C.SUBSETS[C.DEV_VERSION].get("include")
    inc = set(pd.read_csv(C.BENCH / inc / "families.tsv", sep="\t").family) if inc else set()
    t = take_rows(bins_file, idx, ["individual", "family_a", "family_b", "hap_a", "a", "hap_b", "b",
                                   "confident"]).to_pandas()
    grp = S.set_index("family").group
    capped = lambda f: f.map(grp).isin(list(cap["groups"])).to_numpy()  # noqa: E731
    lim = lambda f, i: f.map(grp).map({g: v[i] for g, v in cap["groups"].items()}).fillna(np.inf).to_numpy()  # noqa: E731
    rng = np.random.default_rng(C.DEV_SEED)
    conf = t.confident.to_numpy()
    # people: confident bins of the family (A side) per person, people in rank_last after every other
    pf = t[conf].groupby(["family_a", "individual"]).size().rename("c").reset_index()
    pf["last"] = pf.individual.isin(cap["rank_last"])
    pf["r"] = rng.random(len(pf))
    pf = pf.sort_values(["family_a", "last", "c", "r"], ascending=[True, True, False, True])
    prank = pd.Series(pf.groupby("family_a").cumcount().to_numpy(), index=pf.family_a + "|" + pf.individual)
    # copies: confident bins on the copy (either side) per (family, person)
    cp = pd.concat([t[["family_a", "individual", "hap_a", "a", "confident"]].set_axis(["fam", "ind", "hap", "rid", "c"], axis=1),
                    t[["family_b", "individual", "hap_b", "b", "confident"]].set_axis(["fam", "ind", "hap", "rid", "c"], axis=1)])
    cp = cp.groupby(["fam", "ind", "hap", "rid"]).c.sum().reset_index()
    cp["r"] = rng.random(len(cp))
    cp = cp.sort_values(["fam", "ind", "c", "r"], ascending=[True, True, False, True])
    crank = pd.Series(cp.groupby(["fam", "ind"]).cumcount().to_numpy(), index=cp.fam + "|" + cp.hap + "|" + cp.rid)
    ok = np.ones(len(t), bool)
    for f, h, r in (("family_a", "hap_a", "a"), ("family_b", "hap_b", "b")):
        c = capped(t[f])
        p = (t[f] + "|" + t.individual).map(prank).fillna(np.inf).to_numpy()
        k = (t[f] + "|" + t[h] + "|" + t[r]).map(crank).fillna(np.inf).to_numpy()
        ok &= ~c | ((p < lim(t[f], 0)) & (k < lim(t[f], 1)))
    # drawn families (not the included subset's) left with < DEV_MIN_CONF confident bins: dropped with their rows
    left = t[ok & conf].family_a.value_counts().reindex(S.family, fill_value=0)
    drop = set(S.family[(left.to_numpy() < C.DEV_MIN_CONF) & ~S.family.isin(inc).to_numpy() & capped(S.family)])
    ok &= ~(t.family_a.isin(drop) | t.family_b.isin(drop)).to_numpy()
    rep = dict(caps={k: ({g: list(x) for g, x in v.items()} if isinstance(v, dict) else list(v)) for k, v in cap.items()},
               rows_before=len(t),
               rows_after=int(ok.sum()), confident_before=int(conf.sum()), confident_after=int((ok & conf).sum()),
               families_dropped_low_data=len(drop))
    return idx[ok], S[~S.family.isin(drop)].reset_index(drop=True), rep


def intervals(b):
    """Merged [start, end) per (hap, contig) of every kept copy (A: [a_start, a_end), B: [b_start, b_end))."""
    iv = pd.DataFrame({"hap": np.r_[b.hap_a, b.hap_b], "contig": np.r_[b.a_contig.astype(str), b.b_contig.astype(str)],
                       "start": np.r_[b.a_start, b.b_start], "end": np.r_[b.a_end, b.b_end]})
    rows = []
    for (h, c), g in iv.sort_values("start").groupby(["hap", "contig"], sort=True):
        s, e = g.start.to_numpy(), g.end.to_numpy()
        cur_s, cur_e = s[0], e[0]
        for a, z in zip(s[1:], e[1:]):
            if a <= cur_e:
                cur_e = max(cur_e, z)
            else:
                rows.append((h, c, cur_s, cur_e))
                cur_s, cur_e = a, z
        rows.append((h, c, cur_s, cur_e))
    return pd.DataFrame(rows, columns=["hap", "contig", "start", "end"])


def n_windows(iv, width):
    """Windows of `width` bp a greedy cover of the intervals needs (the size check of the subset)."""
    n = 0
    for _, g in iv.groupby(["hap", "contig"]):
        s, e = g.start.to_numpy().copy(), g.end.to_numpy()
        i = 0
        while i < len(s):
            lim = s[i] + width
            n += 1
            while i < len(s) and e[i] <= lim:
                i += 1
            if i < len(s) and s[i] < lim:          # interval straddles the window end: continue it from there
                s[i] = lim
    return n


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    C.DEV.mkdir(parents=True, exist_ok=True)
    meta = json.loads((C.DX / f"metadata.v{C.DX_RELEASE}.json").read_text())
    assert meta["dataset_version"] == C.DX_RELEASE, meta["dataset_version"]
    bins_file = C.DX / meta["bins_file"]
    F = family_groups().join(family_cost(bins_file), on="family")
    if C.DEV_PHR_TEST:
        F = F.join(phr_test_bins(bins_file), on="family")
        F["phr_test"] = F.phr_test.fillna(0)
    S = draw(F)
    fam = set(S.family)
    t = pq.read_table(bins_file, columns=["family_a", "family_b"])
    a_in, b_in = (pc.is_in(t.column(k), value_set=pa.array(list(fam), t.schema.field(k).type)).to_numpy(zero_copy_only=False)
                  for k in ("family_a", "family_b"))
    keep, dropped = a_in & b_in, int((a_in ^ b_in).sum())
    del t
    who = pq.read_table(bins_file, columns=["individual"]).column("individual")
    keep &= pc.is_in(who, value_set=pa.array(C.DEV_PEOPLE, who.type)).to_numpy(zero_copy_only=False)
    del who
    idx = np.flatnonzero(keep)
    caps = None
    if C.DEV_CAPS:
        idx, S, caps = cap_rows(bins_file, idx, S)
        print(json.dumps(caps), flush=True)
    b = take_rows(bins_file, idx).to_pandas()
    c = take_rows(C.DX / "bins_counts.parquet", idx).to_pandas()
    assert (b.pair_uid.values == c.pair_uid.values).all() and (b.row.values == c.row.values).all()
    b.insert(0, "i", idx)
    for col in c.columns.drop(["pair_uid", "row"]):
        b[col] = c[col].values
    b.to_parquet(C.DEV / "bins.parquet", index=False, compression="zstd")
    pairs = pd.read_csv(C.DX / meta["pairs_file"], sep="\t", low_memory=False)
    pairs[pairs.pair_uid.isin(set(b.pair_uid))].to_csv(C.DEV / "pairs.tsv", sep="\t", index=False)
    S.to_csv(C.DEV / "families.tsv", sep="\t", index=False)
    iv = intervals(b)
    iv.to_csv(C.DEV / "intervals.tsv", sep="\t", index=False)
    test = (b.fold_a == b.fold_b) & ~b.exclude_test & b.confident
    summ = (b.assign(test=test).groupby(["fold_a", "kind"]).agg(bins=("i", "size"), confident=("confident", "sum"),
                                                                test_bins=("test", "sum"),
                                                                pairs=("pair_uid", "nunique")).reset_index())
    summ.to_csv(C.RES / "subset_summary.tsv", sep="\t", index=False)
    manifest = dict(
        dev_version=C.DEV_VERSION, created=str(date.today()), source="dataset 6.0.0", dataset_version=meta["dataset_version"],
        bins_file=meta["bins_file"], seed=C.DEV_SEED, people_list=C.DEV_PEOPLE, min_confident_bins=C.DEV_MIN_CONF,
        max_family_windows=C.DEV_MAX_FAMILY_WINDOWS, phr_test=C.DEV_PHR_TEST,
        families_eligible=F.assign(ok=eligible(F)).groupby("group").ok.sum().astype(int).to_dict(),
        families_per_fold=C.DEV_FAMILIES, include=C.SUBSETS[C.DEV_VERSION].get("include"), families=len(S), pairs=int(b.pair_uid.nunique()), bins=len(b),
        confident_bins=int(b.confident.sum()), test_bins_all_folds=int(test.sum()),
        people=int(b.individual.nunique()), haplotypes=int(iv.hap.nunique()), interval_mb=float((iv.end - iv.start).sum() / 1e6),
        windows_114688=n_windows(iv.copy(), C.DEV_WINDOW), share_of_full_bins=len(b) / meta["n_bins"],
        dropped_cross_family_bins_all_people=dropped, caps=caps,
        families_with_min_confident=int((b[b.confident].family_a.value_counts() >= C.DEV_MIN_CONF).sum()),
        md5={f: md5(C.DEV / f) for f in ("bins.parquet", "pairs.tsv", "families.tsv", "intervals.tsv")})
    (C.DEV / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "md5"}, indent=1), flush=True)
    print(summ.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
