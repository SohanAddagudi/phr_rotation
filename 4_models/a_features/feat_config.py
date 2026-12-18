"""Named constants of the model inputs (4_models/a_features) and of the Enformer LoRA (4_models/b_enformer_lora).

Every benchmark copy (copy A and copy B of every pair row, every normal bin) gets its embedding from a window that is
centred on the copy's own region ("registered" windows: the two copies of a pair sit at the same place in their
inputs). The same regions are used for Enformer and AlphaGenome. Paths come from paths.py; nothing else holds one.

Regenerable intermediates (raw embedding passes, the Enformer block-9 cache, per-copy feature parts) are written under
a work/ subfolder of the feature folder; the final products sit in the feature folder itself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402

BIN = 128                          # bp per bin of the benchmark and of both models' embeddings
NPC = 512                          # whitened principal components kept per backbone
CHUNK = 65_536                     # a copy region longer than this is split into equal chunks, one window each
SEED = 20261025                    # base seed of the trained models (fold k of a run with seed s: SEED + 1000 k + s)

# ---------------------------------------------------------------- Enformer (PyTorch port, env mt_enformer)
ENF_HF = "EleutherAI/enformer-official-rough"    # Hugging Face model id (enformer_pytorch), read offline from P.HF_HOME
ENF_IN = 196_608                   # input length
ENF_OUT_BINS = 896                 # 128 bp output bins (the centre 114,688 bp)
ENF_KEEP = ENF_OUT_BINS * BIN
ENF_FLANK = (ENF_IN - ENF_KEEP) // 2
ENF_NTOK = ENF_IN // BIN           # 1,536 transformer tokens per window
ENF_CROP = (ENF_NTOK - ENF_OUT_BINS) // 2   # first token of the output grid
ENF_DIM = 3072                     # trunk output per bin (final pointwise layer; the input of Enformer's heads)
ENF_STREAM = 1536                  # width of the transformer's residual stream
ENF_PHASE = 0                      # one window per region, centred (no sub-bin shift); views = the two strands
ENF_CUT = 9                        # the residual stream at the input of transformer block 9 (of 0..10) is cached;
                                   # the LoRA adapters sit in blocks 9 and 10
ENF_SHARDS = 2                     # the pass was run as 2 shards (one per GPU): job j is in shard j % 2
ENF_WORK = P.FEAT_ENF / "work"     # emb_s<shard>.f16.npy, done_s<shard>.npy, rowmap.npz
ENF_CACHE9 = ENF_WORK / "cache9"   # cache_s<shard>.f16.npy (jobs x 2 strands x 1,536 tokens x 1,536; 373 GB)

# ---------------------------------------------------------------- AlphaGenome (JAX, env hw_alphagenome)
AG_IN = 1_048_576                  # input length (1 Mb), centred on the output window
AG_OUT_BINS = 1024                 # 128 bp bins of the output window: the central 131,072 bp
AG_KEEP = AG_OUT_BINS * BIN
AG_FLANK = (AG_IN - AG_KEEP) // 2  # 458,752 bp
AG_C0 = AG_FLANK // BIN            # first trunk bin of the output window
AG_NBIN_IN = AG_IN // BIN          # 8,192 trunk bins per input
AG_DIM = 3072                      # embeddings_128bp: the trunk output that feeds the 128 bp heads
AG_SHIFTS = [-16_384, 16_384 + 64]  # window offsets, bp (+64 = half a bin: the other grid phase)
AG_MARGIN = 32                     # trunk bins read out on each side of a job's kept bins
AG_CROP_STEP = 64                  # read-out lengths rounded up to this many bins (few compiled shapes)
AG_SHARDS = 6                      # the pass was run as 6 shards: job j is in shard j % 6
AG_WORK = P.FEAT_AG / "work"       # emb_s<shard>.f16.npy, done_s<shard>.npy, feat_{A,B,N}.f16.npy
