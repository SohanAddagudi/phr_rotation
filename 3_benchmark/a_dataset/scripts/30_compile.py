"""Step 30: compile dataset v2 (one place for every pair, its functional data, sequence, families, folds, weights,
leakage results and metadata) for the chosen linking setting (step 24).

$DATA/v2/dataset/:
  bins.parquet        one row per homologous bin of every paralogous and allelic pair (step 19 columns) plus pair
                      metadata, noise-v2 labels, family_a / family_b, fold_a / fold_b, masked, pair_weight / bin_weight,
                      test_leak / max_test_train_identity (step 22), exclude_train_folds (unique allelic loci near or
                      near-identical to a held-out family, steps 21 / 23), exclude_test, cA / cB / win_ok (centres of the
                      2 kb windows of both copies in seq.npy; rc_b: reverse-complement copy B's window)
  pairs.tsv           one row per pair: catalog, tiers, noise model v2 (FIRE and CpG), families, folds, weights
  regions.tsv         every region (duplicated blocks, PHRs, unique allelic loci): coordinates, locus, seq.npy offsets
  segments.parquet    every segment: haplotype, region, coordinates, locus-segment node, family, fold, masked
  families.tsv        every family: fold and the balanced quantities
  dup_graph/<ind>.links.parquet   per-haplotype duplication graphs (segment links with best chunk identity at 2 / 5 kb)
  leakage/            per-fold genome-wide exclusion BEDs (hg38, CHM13), model training windows to drop, leakage tables
  seq.npy             uint8 A,C,G,T,N = 0..4: every region that has bins, +- WIN, concatenated
  metadata.json       dataset and family version, every threshold and parameter, settings compared, leakage results,
                      software versions, input sources
  dataset_utils.py    loading, the split rules (family folds, combined person + family folds), family-weighted metrics
  README.md
Usage: python 30_compile.py
"""
import json
import shutil
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import py2bit
import pyarrow as pa
import pyarrow.parquet as pq

import dx2
from v2io import pairs_all, regions_all

dx2.use_hw()
import genomes as G  # noqa: E402

LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"):
    LUT[ord(ch)] = i
    LUT[ord(ch.lower())] = i
NOISE_COLS = ["label", "F", "F_corr", "z", "z_null975", "within", "rel_A", "rel_B", "D", "block"]


def versions():
    def out(cmd, env="dx2"):
        try:
            r = subprocess.run(f"source ~/miniforge3/etc/profile.d/conda.sh && conda activate {env} && {cmd}",
                               shell=True, capture_output=True, text=True, executable="/bin/bash", timeout=60)
            return (r.stdout or r.stderr).strip().splitlines()[0]
        except Exception as e:  # noqa: BLE001
            return f"unavailable ({e})"
    import edlib, networkx, numpy, pandas, pyarrow, pysam, scipy  # noqa: E401
    return {"minimap2": out("minimap2 --version"), "samtools": out("samtools --version"),
            "fibertools(ft)": out("ft --version", "hw_fiber"), "liftOver/chainSwap": "UCSC kent (bioconda ucsc-liftover, ucsc-chainswap)",
            "python": out("python --version"), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "pyarrow": pyarrow.__version__, "scipy": scipy.__version__, "networkx": networkx.__version__,
            "pysam": pysam.__version__, "edlib": getattr(edlib, "__version__", "1.3.x")}


def main():
    setting = (dx2.DATA / "families" / "chosen.txt").read_text().strip()
    fam_dir = dx2.DATA / "families" / setting
    out = dx2.OUT
    if out.exists():
        shutil.rmtree(out)
    (out / "dup_graph").mkdir(parents=True)
    (out / "leakage").mkdir()
    nodes = pd.read_parquet(fam_dir / "nodes.parquet")
    F = pd.read_csv(fam_dir / "families.tsv", sep="\t")
    fold = F.set_index("family").fold
    U = pd.read_parquet(fam_dir / "units.parquet")
    al_near = pd.read_csv(fam_dir / "al_loci.tsv", sep="\t").set_index("al_locus")
    al_gw = pd.read_csv(dx2.DATA / "leakage" / setting / "al_loci.tsv", sep="\t").set_index("al_locus")
    loci = pd.read_csv(dx2.DATA / "synteny" / "loci.tsv", sep="\t")
    seg_family = nodes.set_index("seg").family
    seg_masked = nodes.set_index("seg").masked

    # regions and the sequence store
    regs = pd.concat([regions_all(i) for i in dx2.PEOPLE], ignore_index=True)
    regs = regs.merge(loci[["hap", "region_id", "locus", "status"]].rename(columns={"status": "synteny"}),
                      on=["hap", "region_id"], how="left")
    regs.loc[regs.cls == "AL", "locus"] = regs.loc[regs.cls == "AL", "region_id"]
    with_bins = set()
    for ind in dx2.PEOPLE:
        p, _ = pairs_all(ind, bm_columns=["pair_uid"])
        b = pd.read_parquet(dx2.DATA / "bins" / f"{ind}.parquet", columns=["pair_uid"]).pair_uid.unique()
        p = p[p.pair_uid.isin(b)]
        with_bins |= set(zip(p.hap_a, p.a)) | set(zip(p.hap_b, p.b))
    regs["has_bins"] = [k in with_bins for k in zip(regs.hap, regs.region_id)]
    chunks, store, o = [], {}, 0
    off = np.full((len(regs), 3), -1, np.int64)
    for hap, rg in regs[regs.has_bins].groupby("hap", sort=False):
        tb = py2bit.open(str(G.Hap(hap).twobit))
        sizes = tb.chroms()
        for idx, r in rg.iterrows():
            s0, e0 = max(int(r.start) - dx2.WIN, 0), min(int(r.end) + dx2.WIN, sizes[r.contig])
            chunks.append(LUT[np.frombuffer(tb.sequence(r.contig, s0, e0).encode(), np.uint8)])
            store[(hap, r.region_id)] = (o, s0, e0 - s0)
            off[idx] = (o, s0, e0 - s0)
            o += e0 - s0
    np.save(out / "seq.npy", np.concatenate(chunks))
    del chunks
    regs["seq_off"], regs["seq_start"], regs["seq_len"] = off[:, 0], off[:, 1], off[:, 2]
    regs.to_csv(out / "regions.tsv", sep="\t", index=False)

    # bins and pairs, person by person
    writer, n_rows, pair_tabs = None, 0, []
    for ind in dx2.PEOPLE:
        p, _ = pairs_all(ind, bm_columns=["pair_uid"])
        for mod in ("fire", "meth"):
            nz = pd.read_csv(dx2.DATA / "noise" / ind / f"pairs_{mod}.tsv", sep="\t")
            nz = nz[["pair_uid"] + [c for c in NOISE_COLS if c in nz]]
            p = p.merge(nz.rename(columns={c: f"{c}_{mod}" for c in NOISE_COLS}), on="pair_uid", how="left")
        b = pd.read_parquet(dx2.DATA / "bins" / f"{ind}.parquet")
        pm = p.set_index("pair_uid")
        for c in ["hap_a", "hap_b", "a", "b", "kind"]:
            b[c] = pm.loc[b.pair_uid, c].values
        for c in ["id_tier", "len_tier", "allelic_tier"]:
            b[c] = pm.loc[b.pair_uid, c].values if c in pm else ""
        b["pair_identity"] = pm.loc[b.pair_uid, "identity"].values
        b["label_fire"] = pm.loc[b.pair_uid, "label_fire"].values
        b["label_meth"] = pm.loc[b.pair_uid, "label_meth"].values
        al = b.kind == "AL_unique"
        b["family_a"] = b.seg_a.map(seg_family).fillna("UNLINKED")
        b["family_b"] = b.seg_b.map(seg_family).fillna("UNLINKED")
        b.loc[al, "family_a"] = "AL:" + b.loc[al, "a"]
        b.loc[al, "family_b"] = "AL:" + b.loc[al, "a"]
        b["masked"] = b.seg_a.map(seg_masked).fillna(False).astype(bool) | b.seg_b.map(seg_masked).fillna(False).astype(bool)
        b["fold_a"] = b.family_a.map(fold).fillna(-1).astype(int)
        b["fold_b"] = b.family_b.map(fold).fillna(-1).astype(int)
        u = U[U.individual == ind][["pair_uid", "fam_a", "fam_b", "family_n_pairs", "pair_weight", "bin_weight"]]
        u = u.rename(columns={"fam_a": "family_a", "fam_b": "family_b"})
        b = b.merge(u, on=["pair_uid", "family_a", "family_b"], how="left")
        b.loc[~b.confident, "bin_weight"] = 0.0
        for c in ["pair_weight", "bin_weight"]:
            b[c] = b[c].fillna(0.0)
        b["family_n_pairs"] = b.family_n_pairs.fillna(0).astype(int)
        # leakage of this person's test bins (either window)
        lk = [pd.read_parquet(dx2.DATA / "leakage" / setting / f"{h}.parquet") for h in dx2.haps(ind)
              if (dx2.DATA / "leakage" / setting / f"{h}.parquet").exists()]
        lk = pd.concat(lk, ignore_index=True) if lk else pd.DataFrame(columns=["pair_uid", "row", "leak", "max_identity"])
        lk = lk.groupby(["pair_uid", "row"]).agg(test_leak=("leak", "any"),
                                                max_test_train_identity=("max_identity", "max")).reset_index()
        b = b.merge(lk, on=["pair_uid", "row"], how="left")
        b["test_leak"] = b.test_leak.fillna(False).astype(bool)
        locus = b.a.where(al, "")
        near = locus.map(al_near.al_exclude_folds).fillna(0).astype(int)
        gwl = locus.map(al_gw.al_leak_folds).fillna(0).astype(int)
        b["exclude_train_folds"] = np.where(al, near | gwl, 0).astype(np.int8)
        b.loc[al, "test_leak"] = locus[al].map(al_gw.al_test_leak).fillna(False).astype(bool).values
        b["exclude_test"] = b.masked | b.test_leak
        # sequence windows
        oa = np.array([store[k] for k in zip(b.hap_a, b.a)])
        ob = np.array([store[k] for k in zip(b.hap_b, b.b)])
        ra = regs.set_index(["hap", "region_id"]).loc[list(zip(b.hap_a, b.a))]
        rb = regs.set_index(["hap", "region_id"]).loc[list(zip(b.hap_b, b.b))]
        b["cA"] = oa[:, 0] + (ra.start.values - oa[:, 1]) + b.a_bin.values.astype(np.int64) * dx2.BIN + dx2.BIN // 2
        b["cB"] = ob[:, 0] + (rb.start.values - ob[:, 1]) + (b.b_lo.values + b.b_hi.values) // 2
        h = dx2.WIN // 2
        b["win_ok"] = ((b.cA - h >= oa[:, 0]) & (b.cA + h <= oa[:, 0] + oa[:, 2])
                       & (b.cB - h >= ob[:, 0]) & (b.cB + h <= ob[:, 0] + ob[:, 2]))
        first = ["pair_uid", "individual", "hap_a", "hap_b", "a", "b", "kind", "id_tier", "len_tier", "allelic_tier",
                 "row", "a_bin", "a_start", "b_lo", "b_hi", "b_start", "b_end", "rc_b", "identity", "pair_identity",
                 "seg_a", "seg_b", "family_a", "family_b", "fold_a", "fold_b", "masked", "confident", "half_ok",
                 "test_leak", "exclude_test", "exclude_train_folds", "max_test_train_identity",
                 "family_n_pairs", "pair_weight", "bin_weight", "label_fire", "label_meth", "cA", "cB", "win_ok"]
        b = b[first + [c for c in b.columns if c not in first]]
        t = pa.Table.from_pandas(b, preserve_index=False)
        if writer is None:
            schema = t.schema
            writer = pq.ParquetWriter(out / "bins.parquet", schema, compression="zstd")
        writer.write_table(t.cast(schema))
        n_rows += len(b)
        # pair table
        g = b.groupby("pair_uid")
        p = p.join(g.agg(n_bins_dataset=("row", "size"), n_confident=("confident", "sum"),
                         family_a=("family_a", lambda x: x.mode().iloc[0]), family_b=("family_b", lambda x: x.mode().iloc[0]),
                         fold_a=("fold_a", lambda x: x.mode().iloc[0]), fold_b=("fold_b", lambda x: x.mode().iloc[0]),
                         masked_frac=("masked", "mean"), test_leak_frac=("test_leak", "mean"),
                         pair_weight=("pair_weight", "max")), on="pair_uid")
        pair_tabs.append(p[p.n_bins_dataset.notna()])
        print(ind, len(b), "bins", flush=True)
    writer.close()
    P = pd.concat(pair_tabs, ignore_index=True)
    P.to_csv(out / "pairs.tsv", sep="\t", index=False)
    segs = pd.concat([pd.read_parquet(dx2.DATA / "regions" / i / "segments.parquet",
                                      columns=["seg", "hap", "region_id", "k", "start", "end", "consistent"])
                      for i in dx2.PEOPLE], ignore_index=True)
    segs = segs.merge(nodes[["seg", "node", "family", "masked"]], on="seg", how="left")
    segs["fold"] = segs.family.map(fold).fillna(-1).astype(int)
    segs = segs.merge(loci[["hap", "region_id", "locus"]], on=["hap", "region_id"], how="left")
    segs.to_parquet(out / "segments.parquet", index=False)
    F.to_csv(out / "families.tsv", sep="\t", index=False)
    for i in dx2.PEOPLE:
        shutil.copy(dx2.DATA / "regions" / i / "links.parquet", out / "dup_graph" / f"{i}.links.parquet")
    for f in (dx2.DATA / "leakage" / setting).glob("*"):
        if f.suffix in (".bed", ".tsv"):
            shutil.copy(f, out / "leakage" / f.name)
    for f in ["24_leakage_by_setting.tsv", "24_settings.tsv", f"21_folds_{setting}.tsv", f"23_genomewide_{setting}.tsv"]:
        shutil.copy(dx2.RES / f, out / "leakage" / f)
    # metadata
    graph = {s: {k: v for k, v in json.loads((dx2.DATA / "families" / s / "summary.json").read_text()).items()
                 if k != "bridge_log"} for s in list(dx2.LINK_SETTINGS) + ["v1def"]}
    sources = [pd.read_csv(dx2.DATA / "fiberseq" / i / "slice_info.tsv", sep="\t").iloc[0].to_dict() for i in dx2.PEOPLE]
    meta = dict(dataset_version=dx2.DATASET_VERSION, family_version=f"fam-{dx2.DATASET_VERSION}-{setting}",
                created=str(date.today()), chosen_link_setting=setting,
                link_rule=dict(identity=dx2.LINK_SETTINGS[setting][0], min_aligned_bp=dx2.LINK_SETTINGS[setting][1]),
                segmentation=dict(snap_bp=dx2.SNAP, min_segment_bp=dx2.MIN_SEG, record_min_len=dx2.REC_MIN_LEN,
                                  record_min_identity=dx2.REC_MIN_ID, sd_support_min_bp=dx2.SD_SUPPORT_MIN),
                bridges=dict(component_frac=dx2.BRIDGE_COMPONENT_FRAC, min_part_frac=dx2.BRIDGE_MIN_PART_FRAC,
                             max_mask_frac=dx2.BRIDGE_MAX_MASK_FRAC),
                leakage=dict(min_identity=dx2.LEAK_MIN_ID, min_aligned_bp=dx2.LEAK_MIN_ALN, window_bp=dx2.WIN,
                             max_leak_frac=dx2.LEAK_MAX_FRAC, build_passed=True,
                             per_fold=pd.read_csv(dx2.RES / "24_leakage_by_setting.tsv", sep="\t")
                             .query("setting == @setting").to_dict("records")),
                settings_compared=pd.read_csv(dx2.RES / "24_settings.tsv", sep="\t").to_dict("records"),
                graph_summaries=graph, parameters=dx2.params(), software=versions(),
                inputs=dict(fiberseq=sources, assemblies="HPRC release 2 / hg002v1.1 via homologous_worse genomes/",
                            sd_calls="each assembly's own SD calls (homologous_worse genomes/<hap>/segdups.bed; CHM13 sedefSegDups)",
                            model_training_windows=str(dx2.MODEL_SPLITS)),
                n_bins=int(n_rows), n_pairs=int(len(P)))
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(dx2.PROJ / "scripts" / "dataset_utils.py", out / "dataset_utils.py")
    shutil.copy(dx2.PROJ / "DATASET.md", out / "README.md")
    print("bins:", n_rows, "pairs:", len(P), "setting:", setting, flush=True)


if __name__ == "__main__":
    main()
