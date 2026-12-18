"""Check that the data root holds every file the code reads (and say which stage reads it).

    python check_data.py            # prints one line per entry: ok / MISSING, files found, size
    python check_data.py --missing  # only the missing ones

Entries marked "rebuilt when missing" are caches a step regenerates by itself; they are not counted as missing.
The list is the inventory of the data kept after the rotation: anything else under the data root is scratch.
"""
import sys
from pathlib import Path

import paths as P

LCL = ["HG002", "HG01123", "HG01258", "HG01358", "HG03516", "HG01361", "HG01891", "HG02071", "HG02074", "HG02132",
       "HG02135", "HG02257", "HG02486", "HG02559", "HG02572", "HG02717", "HG02886", "HG03804", "HG03942", "HG04160",
       "HG04187", "HG00621", "HG00741", "HG01952", "HG01978"]                     # the 25 cell lines
HAPS = [f"{p}.{h}" for p in LCL for h in (1, 2)]
SUBSET = ["bins.parquet", "families.tsv", "halves.npz", "intervals.tsv", "manifest.json", "modalities.parquet",
          "modality_halves.npz", "normal.parquet", "normal_match.tsv", "normal_modalities.parquet", "normal_pairs.parquet",
          "normal_pairs_random.parquet", "normal_regions.tsv", "pairs.tsv"]
RUN = [f"f{k}_{x}" for k in range(5) for x in ("val.parquet", "test.parquet", "normal_pairs.parquet", "model.pt")]

# (folder, [files or glob patterns], read by, optional)
ENTRIES = [
    (P.PHRS, ["all-vs-all.1Mb.p95.id95.len.tsv", "chm13.phrs.bed", "chm13.phrs.no_acro.bed", "chm13v2.0_cytobands_allchrs.bed",
              "hprcv2.1Mb.subtelo.arm-leiden-k15.assignments.tsv"], "1_phr_overview, 2_first_test, 3_benchmark/a_dataset, 5_why/40, figures", False),
    (P.PUBLIC / "genome", ["hs1.2bit", "hs1.chrom.sizes.txt", "hg38.fa", "hg38.fa.fai"], "2_first_test, 5_why/50-51", False),
    (P.PUBLIC / "annotation", ["sedefSegDups.bb", "ncbiRefSeqCurated.bb", "ncbiRefSeq.bb"], "2_first_test, 3_benchmark/c_pooled/06", False),
    (P.PUBLIC / "mappability", ["k50.Unique.Mappability.bb", "k100.Unique.Mappability.bb"], "2_first_test/01", False),
    (P.PUBLIC / "fiberseq_chm13", ["all.percent.accessible.bw", "FDR-FIRE-peaks.bb"], "2_first_test/04, 3_benchmark/a_dataset", False),
    (P.PUBLIC / "model_targets", ["basenji_targets_human.txt", "borzoi_targets_human.txt"], "2_first_test/03", False),
    (P.PUBLIC / "model_splits", ["*"], "3_benchmark/a_dataset (step 23)", False),
    (P.ENFORMER_TF, ["saved_model.pb", "variables/*"], "2_first_test/03_predict_enformer", False),
    (P.BORZOI_DIR, ["params_pred.json", "f3c*/*"], "2_first_test/03_predict_borzoi", False),
    (P.ALPHAGENOME_CKPT, ["*"], "4_models/a_features, d_alphagenome_lora, 5_why/21, 23, 32", False),
    (P.HF_HOME / "hub" / "models--EleutherAI--enformer-official-rough", ["snapshots/*/*"], "4_models/a_features, b_enformer_lora", False),
    (P.GENOMES, [f"{h}/genome.2bit" for h in HAPS], "lib/subset.sequence: every step that reads sequence", False),
    (P.GENOMES, [f"{h}/to_chm13.chain.gz" for h in HAPS], "3_benchmark/c_pooled/03, 06", False),
    (P.DS, ["bins.v6.0.0.parquet", "bins_counts.parquet", "bins_modalities.v6.0.0.parquet", "dataset_utils.py", "families.tsv",
            "metadata.v6.0.0.json", "pairs.v6.0.0.tsv", "regions.tsv", "genomewide/normal/folds.tsv", "genomewide/normal/test_sample.tsv"],
     "lib/subset (dataset_utils), 3_benchmark/b_subset, c_pooled, 5_why/01", False),
    (P.DX / "library", ["library.tsv"] + [f"{h}.paf.gz" for h in HAPS], "3_benchmark/c_pooled/01", False),
    (P.DX / "tracks", [f"{h}/{t}.bw" for h in HAPS for t in ("k", "n")], "3_benchmark/c_pooled/03", False),
    (P.DX / "modalities" / "rna", ["*.info.tsv"], "3_benchmark/c_pooled/02, 5_why/01", False),
    (P.SUB4, SUBSET, "one-person benchmark: lib/subset", False),
    (P.SUB6, SUBSET + ["normal_pairs_halves.npz"], "pooled benchmark: lib/subset", False),
    (P.BENCH, ["iter2_v6_lcl/families.tsv", "iter3_v6_lcl/families.tsv"], "3_benchmark/b_subset/01", False),
    (P.POOL, ["register/*.parquet", "units/rows.parquet", "units/units.parquet", "units/halves.npz", "units/splits.tsv",
              "normal/chm13.parquet", "normal/people.npz", "normal/hap/*.npz"], "3_benchmark/c_pooled/04-05, 5_why/01, 02, 04", False),
    (P.LOCUS, ["locus_pairs.parquet", "locus_normal.parquet", "chm13_refseq_exons.tsv.gz"], "lib/bench, 5_why", False),
    (P.FEAT_AG, ["agpc.f16.npy", "agpca.npz", "agraw.f16.npy", "jobs.tsv", "ag_heads128.npz", "ag_heads128_tracks.tsv"], "4_models, 5_why", False),
    (P.FEAT_ENF, ["views.f16.npy", "pca.npz", "jobs.tsv"], "4_models", False),
    (P.FEAT_LORA, [f"z_f{k}.f16.npy" for k in range(5)] + [f"adapters_f{k}.pt" for k in range(5)], "4_models/c_readouts", False),
    (P.FEATS / "cache", ["iter6_v6_lcl_agraw_pool.f16.npy"], "4_models/c_readouts/glm_readout, 5_why/42 (rebuilt when missing, ~40 GB)", True),
    *[(P.RUNS6 / r, RUN, "4_models/c_readouts/score, 5_why", False) for r in ("enformer-probe", "enformer-lora-probe", "ag-probe", "ag-glm-nb")],
    (P.RUNS6 / "ag-glm-nb", ["f0_eta.npy", "f0_eta_in.npy", "f0_xfit.json", "f0_xfit_heads.npz"], "4_models/d_alphagenome_lora", False),
    (P.RUNS6 / "ft-xfit", ["f0_val.parquet"], "4_models/c_readouts/score (split=val)", False),
    (P.RUNS6 / "unfreeze", ["f0_tables.npz", "rows_map.npz", "ft-xfit/best.npz", "ft-xfit/config.json"], "4_models/d_alphagenome_lora", False),
    *[(P.RUNS4 / r / "parts", ["f*_preds.parquet", "f*_preds_normal_pairs.parquet"], "4_models/e_loss_variants", False)
      for r in ("i4_enf", "i4_enf_combo", "i4_enf_rloss", "i4_enfdiff_rloss")],
    (P.RUNS4 / "i4_enf" / "parts", ["f*_preds_normal.parquet"], "5_why/10", False),
    (P.FIRST, ["regions/regions.tsv", "regions/regions_all.tsv", "truth/*", "enformer/pred/*", "borzoi/pred/*",
               "enformer/probe/*", "borzoi/probe/*"], "2_first_test", False),
    (P.ANA, ["people.parquet", "units.parquet", "unit_rows.parquet", "annot_units.parquet", "diff_units.parquet", "diff_peaks.parquet",
             "unit_gene_pairs.parquet", "unit_predictions.parquet", "readout_weights.npz"], "5_why/01-07 (written by 01-05)", False),
    (P.ANA / "swap", ["loci.parquet", "jobs.parquet", "emb.f16.npy", "done_p*of*.npy"], "5_why/20-24", False),
    (P.ANA / "context", ["jobs.parquet"] + [f"{x}_{L}{e}" for L in (16384, 131072, 524288) for x, e in (("short", ".f16.npy"), ("done_short", ".npy"))], "5_why/24", False),
    (P.ANA / "whatwhere", ["tiles.parquet", "tiles_emb.f16.npy", "ntiles.parquet", "ntiles_emb.f16.npy", "tp_inst.parquet", "tp_jobs.parquet",
                           "tp_emb.f16.npy", "done_tp_p*of*.npy"], "5_why/30-33", False),
    (P.ANA / "latent", ["region_copies.parquet", "region_emb.f16.npy"], "5_why/40-42, 50-51", False),
    (P.ANA / "refgenome", ["copies.parquet", "anchors.parquet", "hits.parquet", "copies_ref.parquet"], "5_why/50-51", False),
    (P.ANA / "examples", ["bins.parquet", "pairs.parquet", "pair_alignment.parquet"], "5_why/10-13", False),
]


def size(paths):
    b = sum(p.stat().st_size for p in paths if p.is_file())
    return f"{b / 1e9:.1f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB"


def main():
    only_missing = "--missing" in sys.argv
    bad = 0
    print(f"data root: {P.DATA}")
    for folder, pats, reader, optional in ENTRIES:
        found, missing = [], []
        for pat in pats:
            hits = sorted(Path(folder).glob(pat))
            (found.extend(hits) if hits else missing.append(pat))
        ok = not missing
        bad += (not ok) and (not optional)
        if only_missing and (ok or optional):
            continue
        state = "ok" if ok else ("absent (rebuilt when missing)" if optional else "MISSING")
        print(f"{state:8s} {str(Path(folder).relative_to(P.DATA)):45s} {len(found):5d} files {size(found):>9s}   read by {reader}")
        for m in missing[:6]:
            print(f"           missing: {m}")
    print("all present" if not bad else f"{bad} entries have missing files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
