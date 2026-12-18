# 2_first_test: are PHRs predicted worse than other DNA?

The code behind the slide **"PHRs are predicted like other duplications"**.

Enformer and Borzoi get CHM13 sequence and their predictions are compared with Fiber-seq measured
in CHM13 cells (FIRE, % of fibers accessible), so the sequence and the measurement come from the
same genome. Four classes of CHM13 regions are scored:

| Class | Regions | What it is |
|---|---|---|
| `ordinary` | 145 | DNA with <= 5% segmental duplication, >= 1 Mb from chromosome ends |
| `subtelomere` | 144 | the last 500 kb of chromosome arms, outside every PHR |
| `segdup` | 145 | windows >= 50% covered by segmental duplications at >= 95% identity |
| `PH` | 29 | the non-acrocentric CHM13 PHRs (5-500 kb), from the PHR repository's table |

Every control has exactly the length of the PHR it was picked for (5 per PHR per class, nearest on
GC, repeats, genes and, per class, duplication, mappability or distance to the telomere).

Neither model has a Fiber-seq output. The measured signal is therefore predicted from the model's
own DNase and ATAC output tracks by a linear probe: ridge regression on log1p of the tracks,
fitted on 200 windows of ordinary DNA that are never scored, penalty chosen by 5-fold
cross-validation with whole windows held out. Each region is scored by the Pearson r between
prediction and measurement over its 128 bp bins. The slide shows the median r of each class.

## Run

```bash
bash run.sh        # all steps
bash run.sh 4      # from step 4: no GPU needed when the predictions exist
```

| Step | Script | Env | GPU | Reads | Writes |
|---|---|---|---|---|---|
| 1 | `01_build_regions.py` | `phr_bench` | no | CHM13 2bit, SEDEF duplications, RefSeq genes, k50/k100 mappability (`P.PUBLIC`); PHR BEDs, cytobands (`P.PHRS`) | `regions/regions.tsv`, `regions/cache/` |
| 2 | `02_make_windows.py` | `phr_bench` | no | `regions/regions.tsv`, `regions/cache/` | `regions/regions_all.tsv` (463 regions + 200 probe windows), `<model>/tiles.tsv` |
| 3 | `03_predict_enformer.py` | `phr_enformer` | **yes**, 1 GPU, ~20 min | tiles, CHM13 2bit, Enformer SavedModel | `enformer/pred/<region>.npy` (bins x 684 tracks), `pred/tracks.tsv` |
| 3 | `03_predict_borzoi.py` | `phr_borzoi` | **yes**, one worker per GPU, ~1 h on two | tiles, CHM13 2bit, Borzoi weights (4 replicates) | `borzoi/pred/<region>.npy` (bins x 906 tracks), `pred/tracks.tsv` |
| 4 | `04_extract_truth.py` | `phr_bench` | no | `regions/regions_all.tsv`, the Fiber-seq bigWig | `truth/<region>.npy` |
| 5 | `05_fit_probe.py --model M` | `phr_<M>` | no | `<M>/pred/`, `truth/` of the probe windows | `<M>/probe/fiberseq.npz`, `probe_cv.tsv` |
| 6 | `06_score_regions.py --model M` | `phr_<M>` | no | `<M>/pred/`, `<M>/probe/`, `truth/` | `results/tables/first_test/region_scores_<M>.tsv` |
| 7 | `07_class_summary.py` | `phr_bench` | no | the two score tables | `results/tables/first_test/class_summary.tsv` |

Paths in the "Reads" and "Writes" columns are relative to `P.FIRST` (the `first_test/` data
folder) unless they start with `results/`. `ft_config.py` holds every path (all derived from
`../paths.py`) and every parameter; `ft_common.py` holds the shared helpers. Logs go to
`P.FIRST/logs/`. Temporary files go to `P.TMP`.

Step 3 does nothing when every per-region prediction exists (they do, in `P.FIRST`), and
`--check` prints its inputs and what exists without loading the model. The stored predictions are
the DNase and ATAC tracks only, the ones the probe reads.

## The slide's numbers

`results/tables/first_test/class_summary.tsv`, column `median` (`ci_lo`, `ci_hi`: 95% bootstrap
interval of the median; subtelomere controls resampled by chromosome arm):

| Model | ordinary | subtelomere | segdup | PH |
|---|---|---|---|---|
| Enformer | 0.60 | 0.52 | 0.46 | 0.45 |
| Borzoi | 0.60 | 0.53 | 0.44 | 0.46 |

## Environments

`../envs/phr_bench.yml`, `phr_enformer.yml` (TensorFlow 2.17) and `phr_borzoi.yml` (Python 3.10,
TensorFlow 2.15) are exports of the environments that were used. `phr_borzoi` also holds
baskerville, Borzoi's model code, which is not on PyPI under the version the export lists. To
rebuild that environment, remove the two `pip` lines at the end of `phr_borzoi.yml`, create the
environment, then install baskerville from its pinned commit without its dependency pins:

```bash
conda run -n phr_borzoi pip install --no-deps \
  "git+https://github.com/calico/baskerville.git@2e72644f77416e24a4d88cf952f67df8ec056435"
```

Steps 5 and 6 run in the model's own environment because `phr_bench` has no scikit-learn.

## Where this comes from, and what was checked

This is the track-probe pipeline of the original benchmark (its region, Enformer and Borzoi
stages), reduced to the Fiber-seq result of the slide. Left out: the other measurements (DNase,
CAGE, RNA-seq, PRO-seq, ChIP), the matched-pair and copy-pair experiments, the mappability
strata, the other probe variants, HG002, and the model sanity checks. The per-region predictions
in `P.FIRST` are the DNase and ATAC columns of the original run's arrays.

Checked on 2026-12-18 by running the code of this folder on the data in `P.FIRST`:

- Step 1 from the public inputs: `regions.tsv` and the covariate cache are identical to the
  original ones. Step 2: regions, probe windows and tiles of both models are identical.
- Step 4: the measured signal of all 663 regions is identical to the original.
- Step 5: the fitted probes (coefficients, intercept, penalty 100) are bit-identical to the
  original ones for both models.
- Step 6: all 463 per-region Pearson r of both models are identical to the original tables.
- Step 7: the eight medians and their intervals equal the original class summaries to all 5
  written decimals (Enformer 0.60050 / 0.51585 / 0.46118 / 0.44908; Borzoi 0.59954 / 0.53119 /
  0.43537 / 0.45746).
- Step 3 was not rerun (GPU). Its `--check` confirms that every input exists and that the tracks
  it keeps are the stored columns, and the stored arrays equal the tile averaging applied to the
  original tile predictions (all Enformer regions, 120 Borzoi regions).

The probe fit is sensitive at the fifth decimal to the memory layout of the feature matrix
(float32 sums), which is why steps 5 and 6 index the feature columns exactly as the original did.
