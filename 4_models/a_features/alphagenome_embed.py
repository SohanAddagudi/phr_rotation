"""Frozen AlphaGenome embedding of every benchmark copy, per 128 bp bin (env hw_alphagenome for `embed`, dx2 for the rest).

Every copy region (windows.regions(): the merged extent of the aligned 128 bp bins of every pair copy on its haplotype
assembly, in chunks of at most 64 kb, + the normal regions) gets its OWN 1 Mb AlphaGenome input centred on it, so the
two copies of a pair sit at the same place in their inputs instead of wherever a tiled window happens to put them.
Model: the published all-folds checkpoint (paths.ALPHAGENOME_CKPT; JAX, alphagenome_research). Embedding:
embeddings_128bp (3,072 per bin: the trunk output that feeds AlphaGenome's 128 bp heads), averaged over the forward
and reverse-complement strands; one job per (region, window shift), 2 shifts (-16,384 bp and +16,448 bp: the second
also moves the 128 bp grid by half a bin). Each job keeps only the output bins covering its region (+- 1 bin).

  python alphagenome_embed.py jobs                                     one job per (region, shift) (CPU, seconds)
  CUDA_VISIBLE_DEVICES=g python alphagenome_embed.py embed <shard> 6   one GPU per shard; resumable. The stored pass
                                                                       took 2.0 s per job on an A30 (12,770 jobs per
                                                                       shard: ~7 h per shard, ~43 GPU hours in all)
  python alphagenome_embed.py features                                 per copy row: overlap-weighted bins, mean over
                                                                       the shifts (CPU, ~1.3 h, ~100 GB RAM)

The stored pass also ran AlphaGenome's decoder and four GM12878 1 bp heads on the kept bins and wrote their tracks next
to the embedding; nothing of the talk reads those tracks, so that part is left out here. The embedding does not depend
on it: it is read from the trunk before the decoder.

Reads:  the subset's intervals.tsv, normal_regions.tsv, bins.parquet, normal.parquet; genomes/<hap>/genome.2bit
Writes: <features>/alphagenome/jobs.tsv; work/emb_s<shard>.f16.npy (stored bins x 3,072), work/done_s<shard>.npy,
        work/feat_{A,B,N}.f16.npy (copy rows x 3,072: the input of alphagenome_features.py). work/ is regenerable;
        02_train.py / 03_predict.py of ../d_alphagenome_lora do not need it.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402
import feat_config as C  # noqa: E402
import windows as W  # noqa: E402

NB, BIN, KEEP, FLANK, C0 = C.AG_OUT_BINS, C.BIN, C.AG_KEEP, C.AG_FLANK, C.AG_C0
SHIFTS, MARGIN, CROP_STEP = C.AG_SHIFTS, C.AG_MARGIN, C.AG_CROP_STEP
OUT, WORK = P.FEAT_AG, C.AG_WORK


# ------------------------------------------------------------------------------------------- jobs
def make_jobs():
    R = W.regions()
    rows = []
    for rid, x in enumerate(R.itertuples()):
        c = (x.start + x.end) // 2
        for s in SHIFTS:
            o = c + s - KEEP // 2
            # kept grid bins: those overlapping [start - BIN, end + BIN) in this window's grid
            g0 = max(0, (x.start - BIN - o) // BIN)
            g1 = min(NB, -(-(x.end + BIN - o) // BIN))
            rows.append((rid, x.part, x.hap, x.contig, x.start, x.end, s, o, g0, g1))
    J = pd.DataFrame(rows, columns=["region", "part", "hap", "contig", "start", "end", "shift", "out_start", "g0", "g1"])
    J.insert(0, "job", np.arange(len(J)))
    J["row0"] = np.r_[0, np.cumsum(J.g1 - J.g0)[:-1]]
    return J


def jobs():
    J = make_jobs()
    OUT.mkdir(parents=True, exist_ok=True)
    J.to_csv(OUT / "jobs.tsv", sep="\t", index=False)
    print(f"{J.region.nunique()} regions, {len(J)} jobs, {int((J.g1 - J.g0).sum()):,} stored bins", flush=True)


# ------------------------------------------------------------------------------------------- embed (AlphaGenome)
def build():
    """Returns (model, run): run(params, state, x (1, 1 Mb, 4), a, L) -> the 128 bp output embedding of the trunk bins
    [a, a + L) (L static), (L, 3072) float32. The trunk (sequence encoder + transformer tower) sees the whole 1 Mb."""
    from functools import partial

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

    class CropModel(ag_model.AlphaGenome):
        @hk.name_like("__call__")
        def crop(self, seq, org, a, L):
            """a: first kept trunk bin (traced), L: kept bins + 2 MARGIN (static)."""
            trunk, _ = ag_model.SequenceEncoder()(seq, is_training=False)
            trunk += emb_module.create_default_embedding(self._num_organisms, trunk.shape[-1])(org)[:, None, :]
            trunk, _ = ag_model.TransformerTower()(trunk, is_training=False)
            e128 = emb_module.OutputEmbedder(self._num_organisms)(trunk, org, is_training=False)
            return jax.lax.dynamic_slice_in_dim(e128, a, L, axis=1)

    @hk.transform_with_state
    def _forward(seq, org, a, L):
        with hk.mixed_precision.push_policy(ag_model.AlphaGenome, policy):
            return CropModel(model._metadata, num_splice_sites=ag_model.DEFAULT_NUM_SPLICE_SITES,
                             splice_site_threshold=ag_model.DEFAULT_SPLICE_SITE_THRESHOLD).crop(seq, org, a, L)

    @partial(jax.jit, static_argnums=(4,))
    def run(params, state, x, a, L):
        ec, _ = _forward.apply(params, state, None, x, jnp.zeros((1,), jnp.int32), a, L)
        return ec[0].astype(jnp.float32)

    return model, run


def embed(si, sn):
    """One AlphaGenome pass per job and strand; the two strands' embeddings of the kept bins are averaged."""
    import jax
    import jax.numpy as jnp
    model, run = build()
    J = pd.read_csv(OUT / "jobs.tsv", sep="\t")
    J = J[J.job % sn == si]
    n_rows = int((J.g1 - J.g0).sum())
    WORK.mkdir(parents=True, exist_ok=True)
    f, df = WORK / f"emb_s{si}.f16.npy", WORK / f"done_s{si}.npy"
    emb = (np.lib.format.open_memmap(f, mode="r+") if f.exists() else
           np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(n_rows, C.AG_DIM)))
    done = np.load(df) if df.exists() else np.zeros(len(J), bool)
    local0 = np.r_[0, np.cumsum((J.g1 - J.g0).to_numpy())[:-1]]
    params, state = model._params, model._state
    t0 = time.time()
    todo = np.flatnonzero(~done)
    print(f"shard {si}/{sn}: {len(todo)} of {len(J)} jobs", flush=True)
    for n, i in enumerate(todo):
        j = J.iloc[i]
        x = W.one_hot(j.hap, j.contig, int(j.out_start) - FLANK, int(j.out_start) + KEEP + FLANK)
        k0, k1 = C0 + int(j.g0), C0 + int(j.g1)             # kept trunk bins (forward orientation)
        L = -(-(k1 - k0 + 2 * MARGIN) // CROP_STEP) * CROP_STEP
        a_f = k0 - MARGIN                                      # crop [a_f, a_f + L) holds [k0, k1) at offset MARGIN
        a_r = C.AG_NBIN_IN - (a_f + L)                         # the same bins in the reverse-complement input
        ef = jax.device_get(run(params, state, jnp.asarray(x[None]), a_f, L))
        er = jax.device_get(run(params, state, jnp.asarray(x[::-1, ::-1][None].copy()), a_r, L))
        er = np.asarray(er)[::-1]
        nk = k1 - k0
        emb[local0[i]:local0[i] + nk] = ((np.asarray(ef)[MARGIN:MARGIN + nk] + er[MARGIN:MARGIN + nk]) / 2).astype(np.float16)
        done[i] = True
        if n % 25 == 0:
            emb.flush()
            np.save(df, done)
            print(f"  {done.sum()}/{len(J)} jobs, {(time.time() - t0) / (n + 1):.2f} s/job", flush=True)
    emb.flush()
    np.save(df, done)
    print(f"shard {si} done: {done.sum()}/{len(J)}", flush=True)


# ------------------------------------------------------------------------------------------- per-copy features
def load_emb():
    """Jobs, the row of every job's first stored bin in the concatenated shards, and the shards (memory-mapped)."""
    J = pd.read_csv(OUT / "jobs.tsv", sep="\t")
    sn = len(sorted(WORK.glob("emb_s*.f16.npy")))
    rows = np.empty(len(J), np.int64)
    base = 0
    arrs = []
    for si in range(sn):
        Js = J[J.job % sn == si]
        assert np.load(WORK / f"done_s{si}.npy").all(), f"shard {si} unfinished"
        rows[Js.index] = base + np.r_[0, np.cumsum((Js.g1 - Js.g0).to_numpy())[:-1]]
        a = np.load(WORK / f"emb_s{si}.f16.npy", mmap_mode="r")
        arrs.append(a)
        base += len(a)
    return J, rows, arrs


def gather_rows(arrs, rows):
    """rows of the concatenated shards -> float32."""
    lens = np.cumsum([0] + [len(a) for a in arrs])
    out = np.empty((len(rows), arrs[0].shape[1]), np.float32)
    for si, a in enumerate(arrs):
        m = (rows >= lens[si]) & (rows < lens[si + 1])
        if m.any():
            r = rows[m] - lens[si]
            o = np.argsort(r)
            tmp = np.asarray(a[r[o]], np.float32)
            out[np.flatnonzero(m)[o]] = tmp
    return out


def side_features(J, jrow, arrs, side_tab):
    """One side's copy rows -> (rows, 3,072) float32: the mean over the shifts of the overlap-weighted grid bins of
    the row's region's job."""
    side, part, hap, contig, s, e = side_tab
    shifts = sorted(J["shift"].unique())
    acc = np.zeros((len(s), C.AG_DIM), np.float32)
    cnt = np.zeros(len(s))
    for sh in shifts:
        R, Wt = W.copy_map(J, jrow, part, hap, contig, s, e, sh)
        idx = np.flatnonzero((R >= 0).any(1))
        for a in range(0, len(idx), 50_000):
            ii = idx[a:a + 50_000]
            for q in range(3):
                m = R[ii, q] >= 0
                if m.any():
                    acc[ii[m]] += Wt[ii[m], q, None] * gather_rows(arrs, R[ii[m], q])
        cnt[idx] += 1
    assert (cnt == len(shifts)).all(), f"{side}: {(cnt < len(shifts)).sum()} copy bins not covered by every shift"
    return acc / cnt[:, None]


def features():
    """work/feat_<side>.f16.npy for the sides A, B, N (windows.copy_tables())."""
    J, jrow, arrs = load_emb()
    for tab in W.copy_tables():
        np.save(WORK / f"feat_{tab[0]}.f16.npy", side_features(J, jrow, arrs, tab).astype(np.float16))
        print(f"{tab[0]}: {len(tab[4]):,} copy bins x {J['shift'].nunique()} shifts", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        jobs()
    elif cmd == "embed":
        embed(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "features":
        features()
    else:
        raise SystemExit(f"unknown command {cmd}")
