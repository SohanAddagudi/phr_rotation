# 4_models: embeddings, readouts and fine-tuning

How well do sequence-to-function models predict the difference between two copies? Every model predicts each copy on
its own (the copy's own sequence in, one level per 128 bp bin out); the predicted difference is copy A minus copy B.

| Folder | What | Runs it produced |
|---|---|---|
| `a_features/` | frozen Enformer and AlphaGenome embeddings of every benchmark copy (GPU passes), AlphaGenome's own head weights | `<data>/features/` |
| `b_enformer_lora/` | LoRA fine-tuning of Enformer (rank 8, last two transformer blocks) and the adapted embeddings | `<data>/features/enformer_lora/` |
| `c_readouts/` | the standard readout ("main model" of the talk), the depth-aware readout, and the scorer | `enformer-probe`, `enformer-lora-probe`, `ag-probe`, `ag-glm-nb` |
| `d_alphagenome_lora/` | LoRA fine-tuning of AlphaGenome's transformer tower under the readout's count models (one fold) | `ft-xfit` |
| `e_loss_variants/` | scores of four training targets of the Enformer readout on one-person labels | `i4_enf`, `i4_enf_combo`, `i4_enf_rloss`, `i4_enfdiff_rloss` |

## c_readouts

```bash
bash c_readouts/run.sh 0        # the four runs on GPU 0, then the score table
```

- `train.py configs/probe.yaml` : the standard readout. Input: the embedding of a bin reduced to 512 principal
  components. Model: a linear layer plus a small network (512 and 256 hidden units). Loss: squared error on each
  copy's standardised log level, plus for each assay a weight times (1 - correlation of the predicted with the
  measured copy difference). Gradient descent, the epoch with the lowest nested-validation loss is kept, one seed.
- `glm_readout.py` : the depth-aware readout `ag-glm-nb`: a linear readout of all 3,072 embedding dimensions fitted
  to the counts themselves (open fibres out of all fibres: beta-binomial quasi-likelihood; reads: negative-binomial),
  solved by iteratively reweighted ridge steps. No seed. It is the readout the analyses of `5_why` use.
- `score.py` : Pearson r of predicted vs measured copy difference on held-out families (five test folds pooled, every
  family equal), beside the replicate r of the measurement, family-bootstrap intervals, paired differences.
  Output: `results/tables/models/iter6_v6_lcl/scores_test.tsv`.

Folds: whole families go to one of five folds; train on three, tune on the fourth, test on the fifth (`lib/folds.py`).

Test r of the copy difference, held-out families (`scores_test.tsv`; accessibility: pooled labels, bins open in a
copy; expression: all paralog bins):

| Run | accessibility, copies | accessibility, matched normal pairs | expression, copies | expression, matched normal pairs |
|---|---|---|---|---|
| `enformer-probe` | 0.32 | 0.83 | 0.37 | 0.47 |
| `enformer-lora-probe` | 0.33 | 0.84 | 0.33 | 0.60 |
| `ag-probe` | 0.42 | 0.88 | 0.57 | 0.74 |
| `ag-glm-nb` | 0.49 | 0.91 | 0.61 | 0.74 |

## e_loss_variants

`score.py` scores the stored test predictions of four Enformer readouts trained on one person's labels
(`<data>/runs/iter4_v6_lcl/`): each copy's level, level plus a difference term, difference only, and difference of the
two embeddings as input. Output: `results/tables/models/iter4_v6_lcl/loss_variants_scores.tsv`.

The trainer of these four runs was a five-seed version of the readout in `c_readouts` and is not part of this
repository: it was removed during the rotation, before this consolidation. The settings of each run are in its
`config.json` (`lam_lvl`, `lam_d`, `dloss`, `diff_only`). The first two variants correspond to
`PHR_SUBSET=iter4_v6_lcl python c_readouts/train.py configs/probe.yaml data.features=enformer model.lam=0` (level) and
`model.lam=1` (level + difference term), with one seed instead of five.

## What was checked after consolidation

- `c_readouts/score.py` reproduces the stored score table exactly (all 120 rows, every column).
- Retraining fold 0 of `ag-probe` with `train.py` and refitting fold 0 of `ag-glm-nb` with `glm_readout.py` give
  predictions identical to the stored runs.
- `e_loss_variants/score.py` reproduces the eight numbers of the slide.
- The GPU passes of `a_features`, `b_enformer_lora` and `d_alphagenome_lora` were not re-run (see their READMEs).
