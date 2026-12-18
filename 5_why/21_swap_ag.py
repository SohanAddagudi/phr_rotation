"""Step 21 (env hw_alphagenome, 1 GPU per worker; ~2 s per input, ~3 h for all inputs on two GPUs): the frozen
AlphaGenome trunk on every input of the copy-versus-context experiment (20_swap_select.py).

Every input is 1,048,576 bp with the target bin on output bin 4,096 exactly (the centre of the model's 8,192 bins of
128 bp); forward and reverse-complement strands are averaged, as in the pass that made the benchmark's features.
Stored: AlphaGenome's 128 bp embedding (3,072 dims) of the target bin and 4 bins on each side.

  python 21_swap_ag.py check                      10 natural inputs: recomputed embedding against the stored feature rows
  CUDA_VISIBLE_DEVICES=g python 21_swap_ag.py run k/m     worker k of m (jobs[k::m]); resumable
Outputs ($DATA/swap/): emb.f16.npy (inputs x 9 x 3072), done_p<k>of<m>.npy
A chimeric input is asserted to carry the donor's target bin at its centre.
"""
import sys
import time

import numpy as np
import pandas as pd

import why_config as C  # noqa: E402

P = C.P
from lib import subset as dev  # noqa: E402

OUT = C.DATA / "swap"
NIN, BIN = 1_048_576, 128         # AlphaGenome input (bp), output bin
HALF = NIN // 2                          # the target bin starts here: output bin 4,096
NBIN = NIN // BIN
CROP, A0 = 64, NBIN // 2 - 32            # crop [4064, 4128): the target is crop bin 32
KEEP = np.arange(28, 37)                 # stored: target +- 4 bins
COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp(s):
    return s.translate(COMP)[::-1]


def build_input(j):
    """The 1 Mb input of one job and the 128 bp at its centre."""
    if j.don_hap == "":
        s = dev.sequence(j.ctx_hap, j.ctx_contig, int(j.cut_lo) - HALF, int(j.cut_lo) + HALF)
    else:
        blk = dev.sequence(j.don_hap, j.don_contig, int(j.don_lo), int(j.don_hi))
        blk = revcomp(blk) if j.don_rc else blk
        left = dev.sequence(j.ctx_hap, j.ctx_contig, int(j.cut_lo) - HALF, int(j.cut_lo))
        right = dev.sequence(j.ctx_hap, j.ctx_contig, int(j.cut_hi), int(j.cut_hi) + HALF + BIN)
        full = left + blk + right
        ts = len(left) + int(j.t_off)
        s = full[ts - HALF: ts + HALF]
        s = "N" * (NIN - len(s)) + s if ts - HALF < 0 else s + "N" * (NIN - len(s))
    assert len(s) == NIN, len(s)
    return s


def build_model():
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

    class Emb(ag_model.AlphaGenome):
        @hk.name_like("__call__")
        def emb(self, seq, org):
            trunk, _ = ag_model.SequenceEncoder()(seq, is_training=False)
            trunk += emb_module.create_default_embedding(self._num_organisms, trunk.shape[-1])(org)[:, None, :]
            trunk, _ = ag_model.TransformerTower()(trunk, is_training=False)
            e128 = emb_module.OutputEmbedder(self._num_organisms)(trunk, org, is_training=False)
            return e128[:, A0:A0 + CROP]

    @hk.transform_with_state
    def _forward(seq, org):
        with hk.mixed_precision.push_policy(ag_model.AlphaGenome, policy):
            return Emb(model._metadata, num_splice_sites=ag_model.DEFAULT_NUM_SPLICE_SITES,
                       splice_site_threshold=ag_model.DEFAULT_SPLICE_SITE_THRESHOLD).emb(seq, org)

    @jax.jit
    def run(params, state, x):
        e, _ = _forward.apply(params, state, None, x, jnp.zeros((1,), jnp.int32))
        return e[0].astype(jnp.float32)

    lut = np.full(256, 4, dtype=np.int64)
    for i, ch in enumerate(b"ACGT"):
        lut[ch] = i
    eye = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), dtype=np.float32)])

    def embed(s):
        """(9, 3072): embedding of the target bin +- 4 bins, mean of both strands."""
        x = eye[lut[np.frombuffer(s.encode(), np.uint8)]]
        ef = np.asarray(jax.device_get(run(model._params, model._state, jnp.asarray(x[None]))))
        er = np.asarray(jax.device_get(run(model._params, model._state, jnp.asarray(x[::-1, ::-1][None].copy()))))
        # reverse strand: output bin b of the forward input is bin NBIN - 1 - b; the crop [A0, A0 + CROP) maps onto
        # itself shifted by one bin (A0 + CROP = NBIN - A0), so forward crop bin c is reverse crop bin CROP - 1 - c
        return ((ef + er[::-1]) / 2)[KEEP]

    return embed


def target_seq(J, j):
    """What the centre of a chimeric input must be: the donor's own target bin (in the context's orientation)."""
    nat = J[(J.locus == j.locus) & (J.cond == ("BB" if j.cond.startswith("BA") else "AA"))].iloc[0]
    s = dev.sequence(nat.ctx_hap, nat.ctx_contig, int(nat.cut_lo), int(nat.cut_lo) + BIN)
    return revcomp(s) if j.don_rc else s


def check(n=10):
    """Natural inputs against the benchmark's stored feature rows (mean of two window shifts; here one centred window)."""
    embed = build_model()
    J = pd.read_parquet(OUT / "jobs.parquet")
    Lc = pd.read_parquet(OUT / "loci.parquet").set_index("locus")
    pz = np.load(C.FEAT_AG / "agpca.npz")
    X = np.load(C.FEAT_AG / "agraw.f16.npy", mmap_mode="r")
    nA = (len(X) - 1_344_000) // 2
    NP = pd.read_parquet(C.SUB6 / "normal_pairs.parquet", columns=["i1", "i2"])
    nat = J[J.cond.isin(["AA", "BB"])]
    for q in np.linspace(0, len(nat) - 1, n).astype(int):
        j = nat.iloc[q]
        lc = Lc.loc[j.locus]
        if lc.irow >= 0:
            xr = lc.irow + (0 if j.cond == "AA" else nA)
        else:
            xr = 2 * nA + int(NP.loc[lc.inp, "i1" if j.cond == "AA" else "i2"])
        t0 = time.time()
        e = embed(build_input(j))
        z = (e[4] - pz["mu"]) / pz["sd"]
        ref = np.asarray(X[xr], np.float32)
        print(f"job {int(j.job)} ({lc.cls}, {j.cond}): r(recomputed, stored feature row) {np.corrcoef(z, ref)[0, 1]:.4f}; "
              f"neighbour bins r {np.corrcoef((e[3] - pz['mu']) / pz['sd'], ref)[0, 1]:.4f} / "
              f"{np.corrcoef((e[5] - pz['mu']) / pz['sd'], ref)[0, 1]:.4f}; {time.time() - t0:.1f} s", flush=True)


def run(k, m):
    embed = build_model()
    J = pd.read_parquet(OUT / "jobs.parquet")
    f = OUT / "emb.f16.npy"
    if not f.exists():
        np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(J), len(KEEP), 3072)).flush()
    E = np.lib.format.open_memmap(f, mode="r+")
    assert len(E) == len(J)
    mine = np.arange(len(J))[k::m]
    df = OUT / f"done_p{k}of{m}.npy"
    done = np.load(df) if df.exists() else np.zeros(len(mine), bool)
    todo = np.flatnonzero(~done)
    print(f"worker {k}/{m}: {len(todo)} of {len(mine)} inputs", flush=True)
    t0 = time.time()
    for n, q in enumerate(todo):
        j = J.iloc[mine[q]]
        s = build_input(j)
        if j.don_hap != "":
            want = target_seq(J, j)
            assert s[HALF:HALF + BIN] == want, f"job {int(j.job)}: the chimera's centre is not the donor's target bin"
        E[mine[q]] = np.clip(embed(s), -65000, 65000).astype(np.float16)
        done[q] = True
        if n % 25 == 0 or n == len(todo) - 1:
            E.flush()
            np.save(df, done)
            print(f"  {done.sum()}/{len(mine)} inputs, {(time.time() - t0) / (n + 1):.2f} s/input", flush=True)
    print(f"worker {k}/{m} done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        k, m = (int(v) for v in sys.argv[2].split("/"))
        run(k, m)
