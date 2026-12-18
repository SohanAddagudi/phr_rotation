# 4_models/b_enformer_lora: Enformer with LoRA adapters

Enformer's last two transformer blocks are adapted to the benchmark with LoRA, one model per outer fold, and the
adapted embedding of every copy row is stored. The standard readout is then trained on it
(`../c_readouts/train.py`, features `enformer_lora`): the run `enformer-lora-probe` of the talk.

**Status: consolidated from the rotation's working folders; these GPU steps were not re-run after consolidation;
their outputs are the stored files in `<data>/features/enformer_lora`** (`paths.FEAT_LORA`).

## Steps

| step | script | env | GPU | reads | writes |
|---|---|---|---|---|---|
| block-9 cache | `../a_features/enformer_embed.py embed` | mt_enformer | yes | see `../a_features` | `enformer/work/cache9/cache_s<shard>.f16.npy` |
| fine-tune + export | `finetune.py [<fold> ...]` | mt_enformer | 1, ~3.5 h for 5 folds | block-9 cache, `enformer/jobs.tsv`, `enformer/pca.npz`, subset tables (`PHR_SUBSET=iter4_v6_lcl`) | `enformer_lora/z_f<k>.f16.npy` (6,538,052 rows x 512), `adapters_f<k>.pt`; `enformer/work/rowmap.npz` |
| readout | `../c_readouts/train.py configs/probe.yaml name=enformer-lora-probe data.features=enformer_lora` | mp_torch | 1 | `z_f<k>.f16.npy` | `<runs>/<subset>/enformer-lora-probe/` |

`bash run.sh <gpu> [<fold> ...]` runs the fine-tuning. `subset_block.py` computes the last block only at the tokens
the readout needs (exact; `python subset_block.py` checks it on one cached window).

## Settings of the stored result

- LoRA rank 8, scale 16 / rank, on the attention output projection and the second feed-forward linear of transformer
  blocks 9 and 10 (122,880 parameters); everything else frozen.
- Loss: family-weighted squared error of each training copy's standardised level, accessibility and expression,
  pair copies and normal bins. Labels: one person per row (`iter4_v6_lcl`).
- 3 epochs over the fold's training windows, 4 windows per step, one random strand per window. AdamW: adapters
  learning rate 1e-4 without weight decay, readout 3e-4 with weight decay 0.01. Seed 7. No early stopping.
- Export: every copy row through the fold's adapted blocks, mean of both strands, projected on the frozen
  embedding's PCA basis (`enformer/pca.npz`) -> 512 values per row.
- Five folds; fold k's model never saw the families of fold k.

## What differs from the code that made the stored files

The original script trained several model variants side by side (frozen control, masked local / context inputs,
position features, pair batches, difference losses, a second backbone). Only the variant that made the stored files
is kept. The order of random draws is the same: the unused second readout of the original is still drawn, so a re-run
on the same cache starts from the same initial weights. The block-9 cache (373 GB) was deleted; re-running needs the
Enformer pass of `../a_features` first.

## Checked after consolidation (CPU only, nothing written to the data folders)

- The copy row -> window map (`finetune.make_window_map`) is identical to the one the stored run used.
- Built with the run's seed, the network has the same initial weights as the original code's network (every
  adapter and readout tensor identical), and the same list of trainable adapter parameters (122,880).
- The stored `adapters_f0.pt` loads into the new network; with it, the adapted embedding and the readout output of a
  test input are identical between the original and the new code, for both strands.
- Not checked: a training run. Same data and seed should give the stored `z_f<k>` up to GPU rounding.
