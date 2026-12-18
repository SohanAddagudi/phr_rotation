"""Step 49 (release 4.0.0): normal test pairs, a completeness check of the split halves, and the release files.

Run after step 48 for every person.
  test pairs  the single-copy analog of a copy pair, for scoring how well a model tells two different sequences apart:
              within each haplotype and fold, the fold's NORMAL_SAMPLE test regions (test_sample.tsv) are shuffled
              (generator [NORMAL_SEED, the group's number in (hap, fold) order]) and paired in turn (6 -> 3 pairs).
              Compared bin by bin (bin j of region1 with bin j of region2); scored where both bins are confident.
  check       every test region has its halves (step 48 check table present for every person, both arrays in the
              haplotype's file, 896 bins; the step fails otherwise)
Outputs: genomewide/normal/test_pairs.tsv (region1, region2, individual, hap, fold); dataset metadata.v4.0.0.json
(metadata.v3.0.0.json + release 4.0.0 and a "normal_halves" section), README.md and dataset_utils.py;
results/49_release4_summary.tsv (per person: regions, fibers, reads).
Usage: python 49_release4.py
"""
import json
import shutil

import numpy as np
import pandas as pd

import dx2

OUT = dx2.NORMAL


def main():
    T = pd.read_csv(OUT / "test_sample.tsv", sep="\t")
    nb = dx2.NORMAL_TILES * dx2.TILE // dx2.BIN
    checks = []
    for ind in dx2.PEOPLE:
        f = OUT / "halves" / f"{ind}.check.tsv"
        if not f.exists():
            raise RuntimeError(f"{ind}: no step 48 check table")
        checks.append(pd.read_csv(f, sep="\t").assign(individual=ind))
    Ck = pd.concat(checks, ignore_index=True)
    if set(Ck.region) != set(T.region):
        raise RuntimeError(f"halves for {Ck.region.nunique()} regions, test sample has {T.region.nunique()}")
    for hap, g in T.groupby("hap"):
        z = np.load(OUT / "halves" / f"{hap.replace('#', '_').replace('/', '_')}.npz")
        for r in g.region:
            q, full = z[f"{r}|q"], z[f"{r}|full"]
            if q.shape != (dx2.N_SPLITS, 4, 4, nb) or full.shape != (4, nb):
                raise RuntimeError(f"{r}: halves of shape {q.shape} / {full.shape}")
    rows = []
    for g, ((hap, fold), d) in enumerate(T.sort_values(["hap", "fold", "region"]).groupby(["hap", "fold"], sort=True)):
        r = d.region.to_numpy()[np.random.default_rng([dx2.NORMAL_SEED, g]).permutation(len(d))]
        ind = d.individual.iloc[0]
        rows += [dict(region1=a, region2=b, individual=ind, hap=hap, fold=int(fold)) for a, b in zip(r[0::2], r[1::2])]
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "test_pairs.tsv", sep="\t", index=False)
    S = Ck.groupby("individual").agg(regions=("region", "size"), fibers=("fibers", "sum"), reads=("reads", "sum"))
    S.to_csv(dx2.RES / "49_release4_summary.tsv", sep="\t")
    meta = json.loads((dx2.OUT / f"metadata.v{dx2.NORMAL_RELEASE}.json").read_text())
    meta.update(dataset_version=dx2.HALVES_RELEASE, previous_release=dx2.NORMAL_RELEASE)
    meta["normal_halves"] = dict(
        definition="fiber pseudo-replicates of the normal test regions (step 48): CRAM re-read over each region, "
                   "fibers kept as steps 17 / 40, per 128 bp bin covered bp, FIRE bp, methylated and all CpG calls "
                   "at full depth and per split x quarter (halves = quarters {0,1} vs {2,3}); full-depth sums equal "
                   "the tracks in every bin",
        parameters=dict(n_splits=dx2.N_SPLITS, seed=f"[{dx2.SEED}, region number in test_sample.tsv]"),
        regions=len(Ck), fibers=int(Ck.fibers.sum()),
        test_pairs=dict(definition="two different test regions of one haplotype and fold, compared bin by bin",
                        seed=dx2.NORMAL_SEED, pairs=len(P)))
    (dx2.OUT / f"metadata.v{dx2.HALVES_RELEASE}.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(dx2.PROJ / "scripts" / "dataset_utils.py", dx2.OUT / "dataset_utils.py")
    shutil.copy(dx2.PROJ / "DATASET.md", dx2.OUT / "README.md")
    print(S.to_string(), f"\n{len(Ck)} regions with halves, {len(P)} test pairs", flush=True)


if __name__ == "__main__":
    main()
