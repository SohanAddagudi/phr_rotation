"""Step 45: the corrected bins table of release dx2.RELEASE (bins.parquet, as built by step 30, is left untouched).

The per-base counts of step 40 come from each person's whole CRAM, contig by contig; the step 17 targets came from a
read slice per region. Where step 43 found the two disagree and the cause is understood (the slice missed reads), the
bins are listed in corrections/bins_<RELEASE>.tsv (pair_uid, side A or B, rows row_from..row_to, reason). For the
listed side of each listed bin:
  from counts      depth, FIRE and CpG targets (step 43 targets()); dT, dT_m recomputed against the other copy
  set missing      everything the counts cannot rebuild: split-half columns of that side (dd, aa or bb, dh1, dh2,
                   ah1 / ah2 or bh1 / bh2, with _m) and read placement (q20, q1); half_ok and confident become False
  per pair         label_fire, label_meth and their noise statistics (pairs.tsv) set missing: they came from the
                   wrong halves
Guards (the build fails otherwise): every listed bin disagrees with its counts on the listed side, every disagreeing
bin of a listed person is listed, and no listed bin was confident (weights and folds would need a rebuild).
Step 46 then requires the corrected table to match the counts for every bin.
Outputs ($OUT): dx2.BINS_FILE, pairs.v<RELEASE>.tsv; results/45_corrections.tsv (old and new values)
Usage: python 45_correct_bins.py
"""
import importlib
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import dx2

S43 = importlib.import_module("43_pair_counts")
FIRE = {"A": ["depthA", "A"], "B": ["depthB", "B"]}
HALVES = {"A": ["dd", "aa", "dh1", "dh2", "ah1", "ah2"], "B": ["dd", "bb", "dh1", "dh2", "bh1", "bh2"]}
PAIR_STATS = ["F", "F_corr", "z", "z_null975", "within", "rel_A", "rel_B", "D", "block"]


def listed_bins():
    """Corrections joined to the bins: i (row in bins.parquet), side, the counts and the built targets."""
    L = pd.read_csv(dx2.PROJ / "corrections" / f"bins_{dx2.RELEASE}.tsv", sep="\t")
    out = []
    for ind, g in L.groupby(L.pair_uid.str.split("|").str[0]):
        c = pd.read_parquet(dx2.DATA / "counts" / f"{ind}.parquet")
        b = pd.read_parquet(dx2.OUT / "bins.parquet", filters=[("individual", "=", ind)],
                            columns=["pair_uid", "row", "b_start", "b_end", "confident", "depthA", "depthB", "A", "B",
                                     "A_m", "B_m"])
        assert (b.pair_uid.values == c.pair_uid.values).all() and (b.row.values == c.row.values).all()
        new = S43.targets(c, b.b_start, b.b_end)
        bad = {s: np.zeros(len(b), bool) for s in FIRE}
        for s, cols in FIRE.items():
            for k in cols:
                bad[s] |= ~S43.matches(b[k], new[k])[0]
        listed = {s: np.zeros(len(b), bool) for s in FIRE}
        for r in g.itertuples():
            listed[r.side] |= (b.pair_uid.values == r.pair_uid) & (b.row.values >= r.row_from) & (b.row.values <= r.row_to)
        for s in FIRE:
            assert not (listed[s] & ~bad[s]).any(), f"{ind} side {s}: listed bins that match their counts"
            assert not (bad[s] & ~listed[s]).any(), f"{ind} side {s}: {int((bad[s] & ~listed[s]).sum())} unlisted mismatches"
            sel = np.flatnonzero(listed[s])
            assert not b.confident.values[sel].any(), f"{ind} side {s}: a listed bin is confident"
            x = pd.DataFrame({"i": c.i.values[sel], "side": s, "pair_uid": b.pair_uid.values[sel], "row": b.row.values[sel]})
            for k in ("depth", "", "_m"):
                col = f"depth{s}" if k == "depth" else f"{s}{k}"
                x[f"old_{col}"], x[f"new_{col}"] = b[col].values[sel], np.asarray(new[col])[sel]
            for k in ("k", "n", "mc", "mn"):
                x[f"{k}{s}"] = c[f"{k}{s}"].values[sel]
            if len(sel):
                out.append(x)
    return pd.concat(out, ignore_index=True)


def fix_group(t, fixes, uids):
    """Apply the corrections to one row group (pyarrow table); fixes: rows of listed_bins() in this group. Missing
    values are written as nulls, as step 30 stores them; every other value is copied unchanged."""
    names = {"depthA", "depthB", "A", "B", "A_m", "B_m", "dT", "dT_m", "half_ok", "confident", "q20A", "q20B", "q1A",
             "q1B", "label_fire", "label_meth"} | {f"{h}{m}" for s in HALVES for h in HALVES[s] for m in ("", "_m")}
    cols = {n: t.column(n).to_pylist() for n in t.column_names if n in names}

    def val(x):
        return None if x is None or not np.isfinite(x) else float(x)

    for f in fixes.itertuples():
        j, s = f.j, f.side
        cols[f"depth{s}"][j], cols[s][j], cols[f"{s}_m"][j] = val(f.new_depth), val(f.new_fire), val(f.new_meth)
        for m in ("", "_m"):
            a, b = cols[f"A{m}"][j], cols[f"B{m}"][j]
            cols[f"dT{m}"][j] = None if a is None or b is None else a - b
            for h in HALVES[s]:
                cols[f"{h}{m}"][j] = None
        cols[f"q20{s}"][j] = cols[f"q1{s}"][j] = None
        cols["half_ok"][j] = cols["confident"][j] = False
    hit = np.flatnonzero(pc.is_in(t.column("pair_uid"), value_set=pa.array(list(uids), pa.large_string()))
                         .to_numpy(zero_copy_only=False))
    for n in ("label_fire", "label_meth"):
        for j in hit:
            cols[n][j] = None
    for n, v in cols.items():
        t = t.set_column(t.schema.get_field_index(n), t.schema.field(n), pa.array(v, type=t.schema.field(n).type))
    return t


def write_pairs(uids):
    """pairs.tsv with the corrected pairs' noise labels and statistics emptied (other lines copied byte for byte)."""
    src, dst = dx2.OUT / "pairs.tsv", dx2.OUT / f"pairs.v{dx2.RELEASE}.tsv"
    with open(src) as fi, open(f"{dst}.part", "w") as fo:
        head = fi.readline()
        fo.write(head)
        names = head.rstrip("\n").split("\t")
        blank = [names.index(f"{s}_{m}") for m in ("fire", "meth") for s in ["label"] + PAIR_STATS]
        n = 0
        for line in fi:
            if line.split("\t", 1)[0] in uids:
                v = line.rstrip("\n").split("\t")
                for k in blank:
                    v[k] = ""
                line = "\t".join(v) + "\n"
                n += 1
            fo.write(line)
    assert n == len(uids), (n, len(uids))
    os.replace(f"{dst}.part", dst)


def main():
    X = listed_bins()
    X.to_csv(dx2.RES / "45_corrections.tsv", sep="\t", index=False)
    print(X.to_string(index=False), flush=True)
    s = X.side
    fx = pd.DataFrame({"i": X.i, "side": s,
                       "new_depth": np.where(s == "A", X.new_depthA, X.get("new_depthB", np.nan)),
                       "new_fire": np.where(s == "A", X.new_A, X.get("new_B", np.nan)),
                       "new_meth": np.where(s == "A", X.new_A_m, X.get("new_B_m", np.nan))})
    uids = set(X.pair_uid)
    f = pq.ParquetFile(dx2.OUT / "bins.parquet")
    dst = dx2.OUT / dx2.BINS_FILE
    w = pq.ParquetWriter(f"{dst}.part", f.schema_arrow, compression="zstd")
    off = 0
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g)
        n = t.num_rows
        sel = fx[(fx.i >= off) & (fx.i < off + n)].assign(j=lambda d: d.i - off)
        if len(sel) or pc.any(pc.is_in(t.column("pair_uid"),
                                                        value_set=pa.array(list(uids), pa.large_string()))).as_py():
            t = fix_group(t, sel, uids)
        w.write_table(t)
        off += n
    w.close()
    assert off == f.metadata.num_rows
    os.replace(f"{dst}.part", dst)
    write_pairs(uids)
    print(f"{dst.name}: {len(X)} bins of {len(uids)} pairs corrected", flush=True)


if __name__ == "__main__":
    main()
