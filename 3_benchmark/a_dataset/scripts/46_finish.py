"""Step 46: assemble phase D into the dataset, with its checks (fails if a check fails).

  - bins_counts.parquet: the per-person counts of step 43 in bins row order (checked row for row by pair_uid and row);
    the build fails unless every FIRE target (A, B, depthA, depthB) of every bin of the corrected table
    (dx2.BINS_FILE, step 45) is reproduced from the counts, with no exceptions. The step 43 checks against the
    table as built (bins.parquet) are kept as results/43_count_checks.tsv.
  - tracks/ and genomewide/ (per-base tracks, tile table, exclusion intervals) linked into the dataset (relative links:
    step 30 rebuilds the dataset folder, the data stays outside it)
  - metadata.json: dataset_version becomes dx2.RELEASE (built_version: the step 30 build), bins_file and
    corrections are recorded, and a phase_d section is added (definitions, parameters, checks, sources); README and dataset_utils.py are
    refreshed
Outputs: $OUT/{bins_counts.parquet, tracks, genomewide}, results/43_count_checks.tsv, results/42_exclusions.tsv,
results/40_tracks.tsv, results/46_count_checks.tsv
Usage: python 46_finish.py
"""
import importlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import dx2

S43 = importlib.import_module("43_pair_counts")
FIRE_TARGETS = ["A", "B", "depthA", "depthB"]


def main():
    out = dx2.OUT
    # checks of step 43 (against bins.parquet as built; informative)
    C = pd.concat([pd.read_csv(dx2.DATA / "counts" / f"{i}.check.tsv", sep="\t") for i in dx2.PEOPLE], ignore_index=True)
    C.to_csv(dx2.RES / "43_count_checks.tsv", sep="\t", index=False)
    # bins_counts.parquet in bins order
    bins = out / dx2.BINS_FILE
    n = pq.ParquetFile(bins).metadata.num_rows
    cnt = pd.concat([pd.read_parquet(dx2.DATA / "counts" / f"{i}.parquet") for i in dx2.PEOPLE], ignore_index=True)
    cnt = cnt.sort_values("i").reset_index(drop=True)
    assert len(cnt) == n and np.array_equal(cnt.i.to_numpy(), np.arange(n)), "counts do not cover the bins"
    key = pq.read_table(bins, columns=["pair_uid", "row"]).to_pandas()
    assert (key.pair_uid.to_numpy() == cnt.pair_uid.to_numpy()).all() and (key.row.to_numpy() == cnt.row.to_numpy()).all()
    del key
    # the strict check: the corrected table against the counts, every bin
    b = pd.read_parquet(bins, columns=["b_start", "b_end", "depthA", "depthB", "A", "B", "A_m", "B_m"])
    agg = S43.check(b, cnt).set_index("target")
    del b
    agg.reset_index().to_csv(dx2.RES / "46_count_checks.tsv", sep="\t", index=False)
    print(f"{dx2.BINS_FILE} against the counts:", agg.to_string(), sep="\n", flush=True)
    if (agg.loc[FIRE_TARGETS].match_frac < 1.0).any():
        print("BUILD FAILED: counts do not reproduce the FIRE targets", flush=True)
        sys.exit(1)
    cnt = cnt.drop(columns="i")
    for c in ("a_contig", "b_contig"):
        cnt[c] = cnt[c].astype("category")
    tmp = dx2.DATA / "counts" / "bins_counts.parquet"
    pq.write_table(pa.Table.from_pandas(cnt, preserve_index=False), f"{tmp}.part", row_group_size=1_000_000,
                   compression="zstd")
    os.replace(f"{tmp}.part", tmp)
    # links into the dataset (relative)
    for name, target in (("bins_counts.parquet", tmp), ("tracks", dx2.TRACKS), ("genomewide", dx2.GWT)):
        link = out / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(target, out))
    # summaries
    T = pd.concat([pd.read_csv(dx2.TRACKS / f"{i}.info.tsv", sep="\t") for i in dx2.PEOPLE], ignore_index=True)
    T.to_csv(dx2.RES / "40_tracks.tsv", sep="\t", index=False)
    X = pd.concat([pd.read_csv(dx2.GWT / "exclusions" / f"{i}.summary.tsv", sep="\t") for i in dx2.PEOPLE],
                  ignore_index=True)
    X.to_csv(dx2.RES / "42_exclusions.tsv", sep="\t", index=False)
    G = pd.read_csv(dx2.RES / "44_genomewide_summary.tsv", sep="\t")
    meta = json.loads((out / "metadata.json").read_text())
    built = meta.get("built_version", meta["dataset_version"])
    corr = pd.read_csv(dx2.PROJ / "corrections" / f"bins_{dx2.RELEASE}.tsv", sep="\t")
    meta.update(dataset_version=dx2.RELEASE, built_version=built, bins_file=dx2.BINS_FILE,
                pairs_file=f"pairs.v{dx2.RELEASE}.tsv", corrections=corr.to_dict("records"))
    meta["phase_d"] = dict(
        definitions=dict(
            n="fibers covering the base (FIRE-filtered fibers, annotated span)",
            k="of those, fibers with a FIRE element (MSP with nonzero FIRE quality) over the base",
            n_q20="fibers covering the base from reads with MAPQ >= 20",
            mc_mn="CpG 5mC calls at the base: methylated (ML >= 128), all (ft extract ML >= 125)",
            bin_counts="sums over a bin's bases; A: [a_start, a_start + 128) clipped at the region end; "
                       "B: [b_start, b_end)",
            tiles=f"{dx2.TILE} bp tiles of every chr1-22/X contig of each haplotype"),
        parameters=dict(tile_bp=dx2.TILE, fire_min_msp=10, fire_min_ave_msp=10, cpg_min_ml=128,
                        leak_min_identity=dx2.LEAK_MIN_ID, leak_min_aligned_bp=dx2.LEAK_MIN_ALN, window_bp=dx2.WIN),
        checks=agg.reset_index().to_dict("records"),
        checks_built_table=C.groupby("target").match_frac.min().to_dict(),
        tracks=dict(haplotypes=int(T.hap.nunique()), contigs=int(len(T)), mb=float(T.length.sum() / 1e6),
                    reads=int(T.reads.sum()), fibers_kept=int(T.fibers_kept.sum())),
        genomewide=dict(tiles=int(G.tiles.sum()), mb=float(G.mb.sum()),
                        excluded_frac_by_fold={f"fold{k}": float(np.average(G[f"excluded_frac_fold{k}"], weights=G.tiles))
                                               for k in range(dx2.N_FOLDS)}),
        exclusions_mb_per_hap_mean=X.groupby("fold").excluded_mb.mean().round(2).to_dict(),
        sources=T.groupby("individual").agg(cram=("cram", "first"), etag=("etag", "first")).reset_index()
        .to_dict("records"))
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(dx2.PROJ / "scripts" / "dataset_utils.py", out / "dataset_utils.py")
    shutil.copy(dx2.PROJ / "DATASET.md", out / "README.md")
    print("bins_counts:", len(cnt), "rows; tracks:", T.hap.nunique(), "haplotypes; tiles:", int(G.tiles.sum()), flush=True)


if __name__ == "__main__":
    main()
