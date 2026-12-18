# 5_why: what the predictions look like, and what drives them

The analyses behind the last part of the talk ("why do the models do worse than on normal regions"). Nothing is
trained here. The stored held-out predictions and readout weights of `4_models` are analysed, and the frozen
AlphaGenome is run on edited inputs.

"The benchmark's readout" in these steps is the depth-aware readout of the full AlphaGenome embedding
(run `ag-glm-nb`, `4_models/c_readouts/glm_readout.py`): the best model of the project, each locus scored with the
weights of the fold that held its family out.

```bash
bash run.sh            # every CPU step, in order (uses the stored AlphaGenome outputs)
bash run.sh 20 22      # chosen steps
bash run.sh gpu        # also the AlphaGenome runs (steps 21, 23, 32; two GPUs, ~6 h in all; resumable)
bash run.sh map        # also step 50 (minimap2 against hg38, ~1 h with 54 threads)
```

| Step | Script | Slide | What it does | Main output (`results/tables/why/`) |
|---|---|---|---|---|
| 1 | `01_people.py` | pooling | per-person counts behind every pooled label; one row per pooled unit | `$DATA/people.parquet`, `units.parquet` |
| 2 | `02_variance.py` | pooling across individuals | real (noise-free) size of the difference between two copies, two people, two haplotypes, from products of independent replicates; how much of a copy difference is shared between people | `variance_budget.tsv` |
| 3 | `03_annotate.py` | | gene context of every copy (CHM13 RefSeq) | `$DATA/annot_units.parquet` |
| 4 | `04_differential.py` | right direction | peaks that differ in accessibility and gene pairs that differ in expression between two copies, people as replicates (paired t-test, 5% FDR, minimum effect) | `differential_peaks.tsv`, `differential_genes.tsv` |
| 5 | `05_predictions.py` | right direction | held-out predictions per unit; does the model pick the more active copy | `model_differential.tsv` |
| 6 | `06_pair_kinds.py` | the dataset | where the two copies of a pair lie | `pair_kinds.tsv` |
| 7 | `07_identity_scaling.py` | more identical copies | real difference and prediction accuracy by identity of the copies | `identity_scaling.tsv` |
| 10-13 | `1x_examples_*.py` | what the predictions look like | example tracks: a well-predicted matched normal pair beside the copy pair it was matched to (one-person labels, frozen Enformer readout), picked by rule | `examples.tsv`, `results/figures/examples/` |
| 20 | `20_swap_select.py` | what are predictions driven by | 1,100 loci and the 2 x 2 inputs: the copy's shared stretch pasted into the other copy's surroundings | `$DATA/swap/loci.parquet`, `jobs.parquet` |
| 21 | `21_swap_ag.py` (GPU) | | frozen AlphaGenome on the 10,716 inputs | `$DATA/swap/emb.f16.npy` |
| 22 | `22_swap_analyze.py` | much of the prediction comes from outside the copy | share of the predicted difference that moves with the copy's own sequence | `swap_summary.tsv` |
| 23 | `23_context_ag.py` (GPU) | | the natural inputs again with 16, 131 and 524 kb of sequence | `$DATA/context/short_<L>.f16.npy` |
| 24 | `24_context_score.py` | the surroundings that matter are nearby | r of the copy difference by input length | `context_scores.tsv` |
| 30 | `30_blocks.py` | latent space swap | 2 kb blocks present at two places, with their stored embeddings | `$DATA/whatwhere/tiles.parquet` |
| 31 | `31_transplant_select.py` | | 772 pairs of places, two blocks each, four inputs per block | `$DATA/whatwhere/tp_jobs.parquet` |
| 32 | `32_transplant_ag.py` (GPU) | | frozen AlphaGenome on the transplant inputs | `$DATA/whatwhere/tp_emb.f16.npy` |
| 33 | `33_transplant.py` | latent space swap; models don't contextualize | what / where / left-over shares of the embedding difference | `transplant_split.tsv` |
| 40 | `40_sample.py` | short-read blind spot | random sample of PHR, SD and unique bins with their embeddings | `$DATA/latent/region_copies.parquet` |
| 41 | `41_steer.py` | one direction carries the blind spot | probe for duplicated vs unique; AlphaGenome's own DNase / ATAC signal in duplicated DNA before and after steering | `steer_scores.tsv` |
| 42 | `42_steer_readout.py` | the long-read model already ignores the blind spot | the benchmark's readout with the steering vector added | `steer_readout.tsv` |
| 50 | `50_reference_map.py` | reference genome | place of every sampled bin on hg38 (unique anchors beside it fix where it belongs) | `$DATA/refgenome/copies_ref.parquet` |
| 51 | `51_reference_status.py` | a person's PHRs are often not where the reference has them | share of bins hg38 holds in place, only elsewhere, or not at all, per haplotype | `reference_status_haplotypes.tsv` |

`$DATA` = `paths.ANA` (`<data>/analysis`). `why_config.py` holds every path and threshold, `ilib.py` the shared
helpers (family bootstrap, the readout's weights), `examples_config.py` the rules of the example figure.

Conventions used throughout:
- A **unit** is one 128 bp bin of copy A paired with its aligned bin of copy B, pooled over the people who carry the
  pair (at least 5). Scores weight every family equally; intervals come from resampling whole families 1,000 times.
- Real differences are estimated without a noise model, from products of independent measurements (fibre halves of
  one person, or different people): the measurement errors are independent, so they average out.
- No group is selected on the measurement that is then scored, unless the step says so.
- `OMP_NUM_THREADS` is fixed in `run.sh` so that tables reproduce to the last printed digit.
