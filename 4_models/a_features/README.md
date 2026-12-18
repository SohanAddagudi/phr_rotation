# 4_models/a_features: the model inputs

Frozen embeddings of every benchmark copy, per 128 bp bin, from Enformer and AlphaGenome, and AlphaGenome's own
128 bp head weights. Every readout of `../c_readouts` and both fine-tunings read these files.

**Status: consolidated from the rotation's working folders; these GPU steps were not re-run after consolidation;
their outputs are the stored files in `<data>/features/enformer` and `<data>/features/alphagenome`**
(`paths.FEAT_ENF`, `paths.FEAT_AG`). What was checked after consolidation is listed at the end.

## Idea

Each copy gets its embedding from a window centred on its own region ("registered" windows), so the two copies of a
pair sit at the same place in their inputs. A region is the merged extent of the aligned bins of a pair copy on its
haplotype assembly, or a normal region; regions longer than 64 kb are split. A copy bin is not on the window's 128 bp
grid in general: its feature is the overlap-weighted mean of the (up to 3) grid bins it overlaps.

Row order of every feature matrix (6,538,052 rows): copy A of every pair row (2,597,026), copy B (2,597,026), normal
bins (1,344,000). The rows and their coordinates are the same in `iter4_v6_lcl` and `iter6_v6_lcl`, so one set of
features serves both subsets.

## Steps

| step | script | env | GPU | reads | writes |
|---|---|---|---|---|---|
| Enformer windows | `enformer_embed.py jobs` | dx2 | no | subset `intervals.tsv`, `normal_regions.tsv` | `enformer/jobs.tsv` (38,311 jobs) |
| Enformer pass | `enformer_embed.py embed <shard> 2` | mt_enformer | 1 per shard, ~1.7 h each | `jobs.tsv`, genomes, Hugging Face cache | `enformer/work/emb_s<shard>.f16.npy`, `work/cache9/cache_s<shard>.f16.npy` (373 GB) |
| Enformer features | `enformer_embed.py features` | mt_enformer | projection only | `work/emb_s*`, subset `bins.parquet`, `normal.parquet` | `enformer/pca.npz`, `views.f16.npy` (rows x 2 strands x 512) |
| AlphaGenome windows | `alphagenome_embed.py jobs` | dx2 | no | as Enformer windows | `alphagenome/jobs.tsv` (76,622 jobs) |
| AlphaGenome pass | `alphagenome_embed.py embed <shard> 6` | hw_alphagenome | 1 per shard, ~7 h each | `jobs.tsv`, genomes, checkpoint | `alphagenome/work/emb_s<shard>.f16.npy` |
| AlphaGenome per-copy features | `alphagenome_embed.py features` | dx2 | no (~100 GB RAM) | `work/emb_s*`, subset tables | `alphagenome/work/feat_{A,B,N}.f16.npy` |
| AlphaGenome PCs | `alphagenome_features.py pcs` | mp_torch | no | `work/feat_*` | `alphagenome/agpca.npz`, `agpc.f16.npy` (rows x 512) |
| AlphaGenome full embedding | `alphagenome_features.py raw` | mp_torch | no | `work/feat_*`, `agpca.npz` | `alphagenome/agraw.f16.npy` (rows x 3,072) |
| AlphaGenome head weights | `alphagenome_heads.py` | hw_alphagenome | no | checkpoint | `alphagenome/ag_heads128.npz`, `ag_heads128_tracks.tsv` |

`bash run.sh enformer | alphagenome | heads` runs the steps in order. `feat_config.py` holds every constant,
`windows.py` the regions and the map from copies to stored bins. Everything under `work/` is a regenerable
intermediate: the raw passes and the block-9 cache of the stored files were not kept.

## Settings of the stored files

- Enformer: PyTorch port, Hugging Face `EleutherAI/enformer-official-rough` (enformer_pytorch 0.8.12), offline from
  `paths.HF_HOME`. Input 196,608 bp, 896 output bins, one window per region (no shift), forward strand and reverse
  complement kept as two views. Embedding = trunk output (final pointwise layer, 3,072 per bin), bfloat16 autocast.
  PCA: mean, sd and the top 512 whitened components of the strand-mean embedding of 40,000 random copies per side
  (seed 0). The readouts average the two strands (`lib/bench.py load_x`).
- The same Enformer pass stores the residual stream at the input of transformer block 9 (the block-9 cache), which
  `../b_enformer_lora` trains on.
- AlphaGenome: all-folds checkpoint (`paths.ALPHAGENOME_CKPT`), `alphagenome_research` at commit `8112c2b`
  (`envs/hw_alphagenome.yml`). Input 1,048,576 bp centred on the region, two window shifts (-16,384 bp and
  +16,448 bp), strand mean, `embeddings_128bp` (3,072 per bin), params float32 / compute bfloat16.
  `agpc`: mean, sd and top 512 whitened components of a 200,000-row sample (seed 0). `agraw`: all 3,072 dimensions
  standardised with the same mean and sd.
- Head weights: one linear layer per head at 128 bp, human tracks of ATAC, DNase, PRO-cap, CAGE, RNA-seq, ChIP-TF and
  ChIP-histone: W (3,072 x 4,992), b, scale.

## What differs from the code that made the stored files

- The stored AlphaGenome pass also ran the decoder and four GM12878 1 bp heads and wrote their tracks. Nothing of the
  talk reads the tracks, so `alphagenome_embed.py` runs the trunk only. The embedding is read before the decoder, so
  it is the same computation; values can differ in the last bits of bfloat16 between GPU runs.
- The Enformer pass was written as two scripts for one- and two-phase windows; only the one-phase, fused pass
  (embedding + block-9 cache) that made the stored files is kept.
- Options and backbones that the stored files did not use (Borzoi, ChromBPNet, masked inputs, earlier layers,
  per-shift AlphaGenome views) are not here.

## Checked after consolidation (CPU only, nothing written to the data folders)

- `jobs`: both job tables rebuilt in memory are identical to the stored `jobs.tsv` files.
- Enformer pass, two windows on CPU: the split forward pass (layers below block 9, then blocks 9-10) equals the
  model's own forward pass exactly, and agrees with the raw pass that made the stored files (r 0.9999; CPU float32
  against GPU bfloat16).
- Enformer features, 4,500 rows: rebuilt from that raw pass with the stored PCA, 99.6% of the values equal the stored
  `views.f16.npy` exactly, the rest differ by one float16 step.
- AlphaGenome pass: on a 131 kb test input on CPU, the trunk-only forward pass gives exactly the embedding of the
  original pass (trunk + decoder + heads).
- AlphaGenome features, 4,500 rows: rebuilt from the raw pass, identical to the per-copy features the stored files
  were made from and to the stored `agraw.f16.npy`; `agpc.f16.npy` within 0.002.
- Head weights: recomputed from the checkpoint into a scratch folder, identical to the stored files.
- AlphaGenome PCA refit from the per-copy features (`alphagenome_features.fit_pca`): mean, sd and singular values
  identical to the stored `agpca.npz`, components equal to 1e-9.
- Not checked: the full GPU passes, and refitting the Enformer PCA from scratch.
