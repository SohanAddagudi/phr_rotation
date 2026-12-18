# 4_models/d_alphagenome_lora: AlphaGenome with a trainable trunk

LoRA on AlphaGenome's transformer tower, trained on the benchmark under the likelihoods of the depth-aware exact
readout `ag-glm-nb`, starting exactly at that model. The run of the talk is `ft-xfit` (fold 0, nested validation
only). Result: on the benchmark it is the same model as the frozen one (validation r 0.520 vs 0.521 accessibility,
0.797 vs 0.796 expression).

**Status: consolidated from the rotation's working folders; these GPU steps were not re-run after consolidation;
their outputs are the stored files in `<data>/runs/iter6_v6_lcl/unfreeze`, `<data>/runs/iter6_v6_lcl/ft-xfit` and the
`f<k>_eta*.npy`, `f<k>_xfit*` files of `<data>/runs/iter6_v6_lcl/ag-glm-nb`** (`paths.RUNS6`).

## Steps

| step | script | env | GPU | reads | writes |
|---|---|---|---|---|---|
| cross-fitted heads | `glm_xfit.py base=ag-glm-nb folds=0` | mp_torch | 1, ~8 min per fold | `ag-glm-nb/config.yaml`, `f0_model.pt`, `f0_history.tsv`, `agraw.f16.npy` | `ag-glm-nb/f0_eta.npy`, `f0_eta_in.npy`, `f0_xfit.json`, `f0_xfit_heads.npz` |
| tables | `01_tables.py folds=0` | mp_torch | no | the files above, `alphagenome/jobs.tsv`, `agpca.npz`, subset tables | `unfreeze/rows_map.npz`, `unfreeze/f0_tables.npz` |
| train | `02_train.py name=ft-xfit fold=0` | hw_alphagenome | 1 (24 GB), 9.5 h | tables, `ag-glm-nb/f0_eta_in.npy`, genomes, checkpoint | `unfreeze/ft-xfit/` (`config.json`, `history.tsv`, `ckpt_<windows>.npz`, `best.npz`, `state.pkl`) |
| predict | `03_predict.py name=ft-xfit fold=0 ckpt=best part=<k>/<m>` | hw_alphagenome | 1 per worker, 3.4 h on two | tables, checkpoint of the run | `unfreeze/ft-xfit/pred/best_s<shift>_p<k>of<m>.npz` |
| merge | `04_score.py name=ft-xfit fold=0` | mp_torch | no | `pred/`, tables | `ft-xfit/f0_val.parquet`, `config.yaml` |
| score | `../c_readouts/score.py split=val folds=0 ft-xfit vs ag-glm-nb ag-probe` | mp_torch | no | the runs' `f0_val.parquet` | `results/tables/models/iter6_v6_lcl/scores_val_f0.tsv`, `sig_val_f0.tsv` |

`bash run.sh prep | train | predict | score` runs them (its header lists the commands of the stored run).
`agft.py` holds the split forward pass, the LoRA and the window geometry.

## Settings of the stored run `ft-xfit`

- Forward pass split in three: sequence encoder (frozen), 9-layer transformer tower on 8,192 bins (LoRA), output
  embedder (frozen). LoRA rank 16 on every linear map of the tower's sequence stream (attention q, k, v, output; MLP
  in, out): 2,626,560 trainable parameters; B = 0 at the start.
- Loss: the readout's own likelihoods on its own rows and weights (accessibility: beta-binomial quasi-deviance with
  the readout's fibre correlation 0.0013; expression: negative-binomial deviance with dispersion 3.16), each assay
  divided by the frozen readout's training loss.
- Cross-fitted heads (4 parts): the readout is frozen, and the rows of a family are scored by a readout refitted
  without that family.
- One step = one 1 Mb window (copy region x window shift, random strand); 8 windows per update; Adam, learning rate
  2e-4 with 50 warm-up updates and cosine decay to 2e-5; gradient clip 1; seed 0; 16,000 windows (0.38 of the 42,214
  training windows of fold 0).
- Monitor every 2,000 windows on 40 validation families; `best.npz` = lowest sum of the two validation loss ratios
  = the checkpoint at 4,000 windows.
- Prediction: all validation pair rows of fold 0, 2 window shifts x 2 strands, the stored readout of `ag-glm-nb`.

## What differs from the code that made the stored files

- Only the options of `ft-xfit` are kept: the in-sample-head ablation, the trainable head and the one-assay controls
  are gone from `02_train.py` and `03_predict.py`. `03_predict.py` still takes `ckpt=frozen` (no adapters), the
  pipeline check whose outputs are in `pred/frozen_*`.
- `glm_xfit.py` and `01_tables.py` read the readout through `../c_readouts/glm_readout.py` and `lib/bench.py`. The
  stored run names the expression count model `rna_nb` in `f<k>_history.tsv` and `f<k>_xfit.json`; the scripts read
  both that name and `rna`, and keep writing the stored key names.
- `f0_tables.npz` as stored holds the evaluation categories that existed when it was made; a rebuilt table also holds
  the categories added to `lib/bench.py` later (they only add columns to the training monitor).
- Re-running `glm_xfit.py` overwrites the `f<k>_eta*.npy` and `f<k>_xfit*` files of `ag-glm-nb`.

## Checked after consolidation (CPU only, nothing written to the data folders)

- `01_tables.py`: the rebuilt `rows_map.npz` is identical to the stored one, and its features agree with the stored
  feature matrix (600 rows, r 1.00000). All 71 arrays of the stored `f0_tables.npz` are rebuilt identically.
- `02_train.py`, everything before the model is built: 42,214 training windows, 25,835 monitor pair rows in 450
  windows, and the frozen readout's training losses equal the stored `config.json` to the last digit.
- `03_predict.py` on one validation window, on CPU: without adapters it gives the stored `pred/frozen_*` values
  (largest difference 0.002 on the link scale); with the stored `best.npz` it gives the stored `pred/best_*` values
  (largest difference 0.001; the adapters move these rows by 0.10). The 54 adapted maps of `agft.lora_targets` are
  the modules of the stored checkpoint (2,626,560 parameters).
- `04_score.py` on the stored predictions writes a `f0_val.parquet` identical to the stored one.
- Not checked: `glm_xfit.py` (needs a GPU and would overwrite the stored files) and a training run.
