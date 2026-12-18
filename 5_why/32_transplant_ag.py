"""Step 32 (env hw_alphagenome, 1 GPU per worker; ~1.7 h on two GPUs): the frozen AlphaGenome trunk on the
block-transplant inputs of step 31.

One input = 1,048,576 bp: the surroundings of the context copy with the interval [cut_lo, cut_hi) replaced by the
donor block (the context's own block for a natural input). The block starts at input position 523,264 (output bin
4,088). Stored per input: the final 128 bp embedding (3,072; mean of both strands) of output bins 4,064 - 4,127, so
of the block (bins 24 ... of the 64) and of 3 kb on each side of it.

  python 32_transplant_ag.py check                              natural inputs against the stored features of step 30
  CUDA_VISIBLE_DEVICES=g python 32_transplant_ag.py run k/m     worker k of m; resumable
Reads $DATA/whatwhere/tp_jobs.parquet, writes tp_emb.f16.npy (inputs x 64 x 3072) and done_tp_p<k>of<m>.npy
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd

import why_config as C

spec = importlib.util.spec_from_file_location("swap_ag", C.HOME / "21_swap_ag.py")
S21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S21)                 # build_model, revcomp, dev (sequence access)
dev = S21.dev

WW = C.DATA / "whatwhere"
NIN, BIN, HALF, CROP = S21.NIN, S21.BIN, S21.HALF, S21.CROP
P0 = HALF - 8 * BIN                         # the block starts here: output bin 4,088 = bin 24 of the stored 64
B0 = 24


def seq(hap, contig, lo, hi):
    return dev.sequence(hap, contig, int(lo), int(hi))


def build(j):
    """The 1 Mb input of one job and the number of whole output bins the block covers."""
    blk = seq(j.don_hap, j.don_contig, j.don_lo, j.don_hi)
    blk = S21.revcomp(blk) if j.don_rc else blk
    left = seq(j.ctx_hap, j.ctx_contig, int(j.cut_lo) - P0, int(j.cut_lo))
    right = seq(j.ctx_hap, j.ctx_contig, int(j.cut_hi), int(j.cut_hi) + NIN - P0 - len(blk))
    s = left + blk + right
    assert len(s) == NIN and s[P0:P0 + len(blk)] == blk, (len(s), int(j.job))
    return s, len(blk) // BIN


def model():
    S21.KEEP = np.arange(CROP)              # keep the whole crop [4064, 4128) instead of the read-out bin +- 4
    return S21.build_model()


def check():
    embed = model()
    J = pd.read_parquet(WW / "tp_jobs.parquet")
    S = pd.read_parquet(WW / "tp_inst.parquet").set_index("block")
    E = np.load(WW / "tiles_emb.f16.npy", mmap_mode="r")
    pz = np.load(C.FEAT_AG / "agpca.npz")
    nat = J[(J.cond == "AA") & (S.tid.reindex(J.block).to_numpy() >= 0)]
    for q in np.linspace(0, len(nat) - 1, 6).astype(int):
        j = nat.iloc[q]
        t0 = time.time()
        s, nb = build(j)
        assert s == seq(j.ctx_hap, j.ctx_contig, int(j.cut_lo) - P0, int(j.cut_lo) - P0 + NIN)
        e = embed(s)
        z = ((e[B0:B0 + nb] - pz["mu"]) / pz["sd"]).mean(0)
        ref = np.asarray(E[int(S.tid[j.block]), 0], np.float32)
        print(f"job {int(j.job)} ({S.grp[j.block]}): block pooled over {nb} bins against the stored features of the same 16 bins: "
              f"r {np.corrcoef(z, ref)[0, 1]:.4f}, rms difference {np.sqrt(((z - ref) ** 2).mean()):.3f} "
              f"(rms of the embedding {np.sqrt((ref ** 2).mean()):.3f}); {time.time() - t0:.1f} s", flush=True)


def run(k, m):
    embed = model()
    J = pd.read_parquet(WW / "tp_jobs.parquet")
    f = WW / "tp_emb.f16.npy"
    if not f.exists():
        np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(J), CROP, 3072)).flush()
    E = np.lib.format.open_memmap(f, mode="r+")
    assert len(E) == len(J)
    mine = np.arange(len(J))[k::m]
    df = WW / f"done_tp_p{k}of{m}.npy"
    done = np.load(df) if df.exists() else np.zeros(len(mine), bool)
    todo = np.flatnonzero(~done)
    print(f"worker {k}/{m}: {len(todo)} of {len(mine)} inputs", flush=True)
    t0 = time.time()
    for n, q in enumerate(todo):
        s, _ = build(J.iloc[mine[q]])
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
