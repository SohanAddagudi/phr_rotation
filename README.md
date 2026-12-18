# Can sequence-to-function models annotate PHRs?

Code and result tables of a rotation project on **pseudo-homologous regions (PHRs)**: the stretches at chromosome
ends, starting at the telomere, that align at 95% identity or more to the end of another chromosome. Short reads
cannot be placed inside such near-identical copies, so their function is largely unmeasured. The project asks whether
models that predict function from sequence (Enformer, Borzoi, AlphaGenome) could annotate them, using long-read data
(Fiber-seq accessibility and long-read RNA) measured in each person's own assembled genome as the truth.

The repository holds exactly what the rotation's exit talk shows: for every data figure and number on the slides,
the code that produced it, the result table it is read from, and the figure.

Short answers:
1. PHRs are predicted worse than ordinary DNA, but about as well as other segmental duplications.
2. The sharper test is whether a model can tell two copies of a duplication apart. On a benchmark of copy pairs in
   25 people, every model predicts the difference between two copies far worse than the difference between two
   matched normal regions (accessibility: r 0.42 against 0.88 for AlphaGenome). Fine-tuning and other training
   targets did not close the gap.
3. Why: the models pick the more active copy when the difference is large, but for duplicated copies much of the
   prediction comes from the surroundings, not from the copy's own sequence; inside the model the effect of a copy's
   sequence and of its place simply add; AlphaGenome's own outputs carry a short-read blind spot for duplicated DNA
   (which a readout trained on long reads ignores); and a person's PHRs are often not where the reference genome
   has them.

## Layout

| Folder | Part of the talk | What it does |
|---|---|---|
| `1_phr_overview/` | What are PHRs | counts and lengths of PHRs in 465 assemblies, from the PHR repository's table |
| `2_first_test/` | Can models annotate PHRs: a first test | Enformer and Borzoi on CHM13: PHRs against three kinds of control DNA |
| `3_benchmark/` | The copy-pair benchmark; is the data reliable | the dataset (`a_dataset`), the benchmark subset with matched normal pairs (`b_subset`), labels pooled over people (`c_pooled`) |
| `4_models/` | Results; more modeling | embeddings, the readouts and their scores, LoRA fine-tuning, training-target variants |
| `5_why/` | Why do the models do worse | direction of the predictions, identity, examples, the swap experiment, input length, the swap in latent space, the short-read blind spot, the reference genome |
| `figures/` | | `make_figures.py`: every slide figure, drawn from the result tables |
| `lib/` | | shared modules: benchmark loader, folds, scoring statistics, model inputs |
| `results/tables/`, `results/figures/` | | every result table and figure (in git) |
| `envs/` | | conda environments |
| `paths.py` | | every path of the project |

Each folder has a `README.md` (or, for the small ones, a docstring at the top of each script) and a `run.sh`.

## Slide by slide

| Slide | Figure (`results/figures/`) | Table (`results/tables/`) | Code |
|---|---|---|---|
| Most chromosome ends carry a PHR; what the PHR data look like | | `phr/phr_summary.tsv`, `phr_chm13_examples.tsv` | `1_phr_overview/phr_summary.py` |
| Where PHRs are, and how long they are | `phr_arms`, `phr_lengths` | PHR repository table | `figures/make_figures.py` |
| Why short reads cannot see inside near-identical copies | `read_placement` | (a calculation: identity ^ read length) | `figures/make_figures.py` |
| PHRs are predicted like other duplications | `phr_controls` | `first_test/class_summary.tsv` | `2_first_test/` |
| The dataset: every copy measured in its own genome | `pair_places` | `why/pair_kinds.tsv`, `dataset/` | `3_benchmark/a_dataset/`, `5_why/06_pair_kinds.py` |
| Matched normal pairs as a control | `matching` | `benchmark/normal_match_balance.tsv` | `3_benchmark/b_subset/06_matched_normal_pairs.py` |
| Train/test splits; folds, leakage check and scoring | `folds` | `dataset/21_folds_id95_2kb.tsv`, `24_leakage_by_setting.tsv` | `3_benchmark/a_dataset/scripts/20_graph.py`, `21_folds.py`, `22_leakage.py`; `4_models/c_readouts/score.py` |
| Pseudo-replicate test | `rep_single` | `benchmark/replicate_r.tsv` | `3_benchmark/c_pooled/05_check.py` |
| Pooling across individuals | `pooling` | `why/variance_budget.tsv` | `5_why/02_variance.py` |
| Pooled labels make the difference measurable | `rep_pooled` | `benchmark/replicate_r.tsv` | `3_benchmark/c_pooled/` |
| Copies are predicted far worse than matched normal pairs; expression is similar | `model_kinds`, `model_kinds_rna` | `models/iter6_v6_lcl/scores_test.tsv` | `4_models/c_readouts/` |
| More modeling did not close the gap | `more_finetune`, `more_loss` | `models/iter6_v6_lcl/scores_test.tsv`, `scores_val_f0.tsv`; `models/iter4_v6_lcl/loss_variants_scores.tsv` | `4_models/b_enformer_lora/`, `d_alphagenome_lora/`, `e_loss_variants/` |
| More identical copies: smaller real differences, less predicted | `identity_scaling` | `why/identity_scaling.tsv` | `5_why/07_identity_scaling.py` |
| What the predictions look like | `examples/` | `why/examples.tsv` | `5_why/10` - `13` |
| Right direction | `direction` | `why/model_differential.tsv` | `5_why/04_differential.py`, `05_predictions.py` |
| What are model predictions driven by; much of the prediction comes from outside the copy | `swap`, `swap_share` | `why/swap_summary.tsv` | `5_why/20` - `22` |
| The surroundings that matter are nearby | `context_length` | `why/context_scores.tsv` | `5_why/23`, `24` |
| Latent space swap analysis | `ww_design`, `ww_split` | `why/transplant_split.tsv` | `5_why/30` - `33` |
| The short-read blind spot; one direction carries it | `steer_design`, `steer_ratio` | `why/steer_scores.tsv` | `5_why/40`, `41` |
| The long-read regression model already ignores the blind spot | `steer_readout` | `why/steer_readout.tsv` | `5_why/42_steer_readout.py` |
| A person's PHRs are often not where the reference has them | `ref_where` | `why/reference_status_haplotypes.tsv` | `5_why/50`, `51` |

The diagrams of the talk (chromosome ends, how a PHR is called, the probe, the unit, folds, fibres, pooling, the swap)
are drawn by `figures/make_figures.py` as well.

## Data

Everything the code reads or writes outside this repository is under one root, set in `paths.py`
(`/pollard/data/projects/subtelomere_rotation/data`; override with the environment variable `PHR_ROTATION_DATA`).
`python check_data.py` lists every file the code expects there and says whether it is present.

| Folder under the data root | Contents | Written by |
|---|---|---|
| `phrs/` | the PHR repository's tables ([pangenome/phrs](https://github.com/pangenome/phrs), commit `cc7921d`): PHR position and partner arms per chromosome end of 465 assemblies; CHM13 PHRs | (public) |
| `public/` | CHM13 genome and annotation, hg38, CHM13 Fiber-seq track, Enformer / Borzoi / AlphaGenome weights | (public) |
| `genomes/` | the two assembled haplotypes of the 25 cell lines (2bit) and their chains to CHM13 | `3_benchmark/a_dataset` (downloads) |
| `dataset_v6/` | dataset 6.0.0: the bin tables, the library of locus representatives, per-base Fiber-seq tracks, normal regions | `3_benchmark/a_dataset` |
| `benchmark/` | `iter4_v6_lcl` (one-person labels), `iter6_v6_lcl` (pooled labels; the final benchmark), `pooling/`, `locus/` | `3_benchmark/b_subset`, `c_pooled` |
| `features/` | frozen embeddings of every benchmark copy (6,538,052 rows): AlphaGenome 512 PCs and all 3,072 dimensions, Enformer 512 PCs, LoRA-adapted Enformer per fold | `4_models/a_features`, `b_enformer_lora` |
| `runs/` | predictions and weights of every run shown in the talk | `4_models` |
| `first_test/` | CHM13 regions, model predictions and Fiber-seq truth of the first test | `2_first_test` |
| `analysis/` | intermediates of `5_why` (per-unit tables, AlphaGenome embeddings of the swap, context and transplant inputs, the hg38 placement) | `5_why` |

Only finished products were kept after the rotation. Large intermediates that a step can regenerate were removed:
the raw embedding passes behind `features/` (and the 373 GB Enformer block-9 cache that LoRA training reads), and
every build intermediate of dataset 6.0.0 (Fiber-seq read slices, per-split truth, self-alignments). The stage READMEs
say for each step whether it runs from the kept data or first needs such an intermediate rebuilt. All raw inputs are
public (HPRC assemblies, Fiber-seq and long-read RNA of the 25 cell lines, CHM13 tracks); nothing was measured here.

Manifest and config files inside the data folders (`manifest.json`, `metadata.v6.0.0.json`, run `config.*`) are records
written when the data were made: paths in them name the rotation's working folders, which no longer exist.

## Environments

`envs/*.yml` are exports of the conda environments the code ran in (`conda env create -f envs/<name>.yml`).

| Environment | Used by |
|---|---|
| `mp_torch` | readouts, scoring, most analysis steps (PyTorch) |
| `hw_core` | figures and the analysis steps that need scikit-learn / matplotlib |
| `dx2` | dataset build, subset build, minimap2 / bigWig / 2bit steps |
| `hw_alphagenome` | every AlphaGenome run (JAX; `alphagenome_research` pinned to a commit) |
| `mt_enformer` | Enformer embeddings and LoRA (PyTorch) |
| `phr_bench`, `phr_enformer`, `phr_borzoi` | the first test (TensorFlow models) |
| `hw_fiber`, `dx_dl`, `dx_shortread` | dataset build only (fibertools, downloads, short-read aligners) |

## Running

Every stage runs on its own from the data root, in the order of the folders:

```bash
bash 1_phr_overview/run.sh
bash 2_first_test/run.sh 4          # from the stored predictions (no GPU)
bash 3_benchmark/c_pooled/run.sh    # the pooled benchmark from the dataset and the one-person subset
bash 4_models/c_readouts/run.sh 0   # the four readouts on GPU 0, then the score table
bash 4_models/e_loss_variants/run.sh
bash 5_why/run.sh                   # every CPU analysis step
conda run -n hw_core python figures/make_figures.py
```

Scratch files go to `<data>/tmp`, never to `/tmp`.

## What was checked after the code was consolidated

The code was assembled from the rotation's working folders into this repository and then re-run where that is
possible without repeating the GPU passes. Re-running reproduced the stored results:

- `2_first_test`: steps 4-7 reproduce the eight medians of the slide and every per-region r.
- `3_benchmark/b_subset`: the family draw (step 1) and the matched normal pairs (step 6) reproduce the stored subset
  files exactly. `c_pooled`: all steps reproduce the stored pooled benchmark exactly (identical checksums).
- `4_models/c_readouts`: the scorer reproduces the stored score table exactly; retraining fold 0 of the AlphaGenome
  probe and refitting fold 0 of the depth-aware readout give predictions identical to the stored runs.
- `5_why`: every CPU step was re-run; all tables are identical to the stored ones, or agree to the last printed
  digit. The three AlphaGenome scripts were checked on sample inputs: recomputed embeddings match the stored ones
  (r = 1.000).
- Not re-run: the GPU passes and long builds. For the embedding passes and the two LoRA fine-tunings
  (`4_models/a_features`, `b_enformer_lora`, `d_alphagenome_lora`) the parts that run on a CPU were checked against
  the stored files (job tables, feature rows, PCA, head weights, adapter outputs, training tables and the merged
  predictions all reproduce; details in their READMEs). The build of dataset 6.0.0 (`3_benchmark/a_dataset`) and
  steps 2-4 of `b_subset` were checked statically only (they compile, import and resolve their paths). Also not
  re-run: the Enformer / Borzoi predictions of `2_first_test`, and the full AlphaGenome runs and the minimap2
  alignments to hg38 of `5_why` (steps 21, 23, 32, and the `anchors` / `map` parts of step 50; its `place` part was
  re-run and reproduces the stored table).
