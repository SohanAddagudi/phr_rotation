"""AlphaGenome with a trainable trunk: the pieces shared by the scripts of this folder (env hw_alphagenome, JAX; the
tables part also imports in mp_torch).

The frozen pipeline (../a_features): every copy region has its own 1 Mb AlphaGenome input (a `job`: region x window
shift); the 128 bp output embedding e128 of the bins covering the region is stored, a copy row's feature is the
overlap-weighted mean of the grid bins it overlaps, and the depth-aware exact readout `ag-glm-nb`
(../c_readouts/glm_readout.py) is linear in the standardised feature on the link scale: eta = c + w . (x - mu) / sd.

Here the same forward pass is split so that the transformer tower can be trained:
    x0   = SequenceEncoder(DNA) + organism              frozen (convolutions; no gradient is taken through it)
    x9   = TransformerTower(x0; theta + LoRA)           9 layers on 8,192 bins; low-rank updates on every linear map
                                                        of the sequence stream (attention q, k, v, output; MLP in, out)
    e128 = OutputEmbedder(x9)                           frozen, pointwise
LoRA: W_eff = W + (scale / rank) A B, A ~ N(0, 1 / rank), B = 0 at the start, so the start is EXACTLY the frozen
model. The tower is rematerialised layer by layer in the backward pass (hk.remat): one layer's attention maps
(8 heads x 8,192 x 8,192) in memory at a time, which is what lets a 1 Mb backward pass fit on a 24 GB card.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")       # one arena (the 1 bp convolutions need 12 GB in one piece); the rest is for CUDA kernels
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a_features"))
import paths as P  # noqa: E402
import feat_config as C  # noqa: E402
import windows as W  # noqa: E402

BIN, KEEP, FLANK, C0 = C.BIN, C.AG_KEEP, C.AG_FLANK, C.AG_C0
NBIN_IN = C.AG_NBIN_IN                                          # 8,192 trunk bins per 1 Mb input
JOBS = P.FEAT_AG / "jobs.tsv"                                   # the frozen pass's jobs (alphagenome_embed.py jobs)
OUT = P.RUNS6 / "unfreeze"                                      # tables, and one folder per trained trunk
BASE = P.RUNS6 / "ag-glm-nb"                                    # the frozen model: the depth-aware exact readout
LCROP = 576                                                     # trunk bins read out per job (>= every job's kept bins)
TARGETS = ("q_layer", "k_layer", "v_layer", "linear_embedding", "mlp_block")   # module-name parts that get LoRA


def jobs():
    """The frozen pass's jobs with their shard (job % 6) and the row of their first stored bin in that shard's file."""
    J = pd.read_csv(JOBS, sep="\t")
    assert int((J.g1 - J.g0).max()) <= LCROP
    J["shard"] = J.job % C.AG_SHARDS
    nb_ = J.g1 - J.g0
    J["local0"] = nb_.groupby(J.shard).cumsum() - nb_           # row of the job's first stored bin in its shard file
    return J


def one_hot(j, rc=False):
    """(1 Mb, 4) one-hot input of job j (forward, or its reverse complement)."""
    x = W.one_hot(j.hap, j.contig, int(j.out_start) - FLANK, int(j.out_start) + KEEP + FLANK)
    return np.ascontiguousarray(x[::-1, ::-1]) if rc else x


def crop(j, rc=False):
    """(a, off, nk): the LCROP trunk bins [a, a + LCROP) read out for job j and where its nk kept bins sit in them.
    Forward: kept bin i is crop bin off + i. Reverse complement: kept bin i is crop bin off + nk - 1 - i."""
    k0, k1 = C0 + int(j.g0), C0 + int(j.g1)
    nk = k1 - k0
    a_f = min(k0, NBIN_IN - LCROP)
    if not rc:
        return a_f, k0 - a_f, nk
    a_r = NBIN_IN - (a_f + LCROP)                               # the same bins in the reverse-complement input
    return a_r, LCROP - (k0 - a_f) - nk, nk


def build(remat=True):
    """Returns (model, encode, embed): encode(params, state, seq (1, S, 4)) -> x0 (1, 8192, 1536) bfloat16;
    embed(params, state, x0, a) -> e128 of the trunk bins [a, a + LCROP), (LCROP, 3072) float32. Neither is jitted."""
    import haiku as hk
    import jax
    import jax.numpy as jnp
    import jmp
    from alphagenome.models import dna_model as dm
    from alphagenome_research.model import dna_model as ag
    from alphagenome_research.model import embeddings as emb_module
    from alphagenome_research.model import model as ag_model

    settings = {o: ag.OrganismSettings() for o in (dm.Organism.HOMO_SAPIENS, dm.Organism.MUS_MUSCULUS)}
    model = ag.create(str(P.ALPHAGENOME_CKPT), organism_settings=settings)
    policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")

    class FT(ag_model.AlphaGenome):
        @hk.name_like("__call__")
        def enc(self, seq, org):
            trunk, _ = ag_model.SequenceEncoder()(seq, is_training=False)
            return trunk + emb_module.create_default_embedding(self._num_organisms, trunk.shape[-1])(org)[:, None, :]

        @hk.name_like("__call__")
        def tow(self, x0, org, a):
            trunk, _ = ag_model.TransformerTower()(x0, is_training=False, remat=remat)
            tc = jax.lax.dynamic_slice_in_dim(trunk, a, LCROP, axis=1)       # the embedder is pointwise: crop first
            return emb_module.OutputEmbedder(self._num_organisms)(tc, org, is_training=False)

    def mk(method):
        @hk.transform_with_state
        def f(*args):
            with hk.mixed_precision.push_policy(ag_model.AlphaGenome, policy):
                m = FT(model._metadata, num_splice_sites=ag_model.DEFAULT_NUM_SPLICE_SITES,
                       splice_site_threshold=ag_model.DEFAULT_SPLICE_SITE_THRESHOLD)
                return getattr(m, method)(*args)
        return f

    f_enc, f_tow = mk("enc"), mk("tow")
    org = jnp.zeros((1,), jnp.int32)

    def encode(params, state, seq):
        return f_enc.apply(params, state, None, seq, org)[0]

    def embed(params, state, x0, a):
        return f_tow.apply(params, state, None, x0, org, a)[0][0].astype(jnp.float32)

    return model, encode, embed


def lora_targets(params):
    """The (module, 'w') weight matrices of the tower's sequence stream that get a low-rank update."""
    out = []
    for mod, d in params.items():
        if "transformer_tower" not in mod or "w" not in d or d["w"].ndim != 2:
            continue
        if any(t in mod for t in TARGETS) and "pair" not in mod:
            out.append(mod)
    return sorted(out)


def lora_init(params, rank, seed=0):
    rng = np.random.default_rng(seed)
    lo = {}
    for mod in lora_targets(params):
        i, o = params[mod]["w"].shape
        lo[mod] = {"A": (rng.standard_normal((i, rank)) / np.sqrt(rank)).astype(np.float32), "B": np.zeros((rank, o), np.float32)}
    return lo


def merge(params, lora, scale=1.0):
    """params with W + scale / rank * A B on the LoRA targets (a new dict; other entries shared)."""
    out = dict(params)
    for mod, ab in lora.items():
        d = dict(params[mod])
        d["w"] = d["w"] + (scale / ab["A"].shape[1]) * (ab["A"] @ ab["B"])
        out[mod] = d
    return out
