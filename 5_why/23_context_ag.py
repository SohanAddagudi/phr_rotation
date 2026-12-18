"""Step 23 (env hw_alphagenome, 1 GPU; ~1 h for the three lengths): the frozen AlphaGenome trunk on the same copies
with LESS sequence around them.

Every model of this project gives AlphaGenome its full 1,048,576 bp input. AlphaGenome also accepts inputs of
16,384, 131,072 and 524,288 bp. Does the copy difference get predicted worse when the model sees less of the
surroundings?

Loci: the 1,100 loci of the copy-versus-context experiment (20_swap_select.py; all from held-out test rows). Only the
two NATURAL inputs of each locus are run (copy A in its own surroundings, copy B in its own): 2,200 inputs per length,
each an input of L bp centred on the target bin (the target bin is output bin L / 256). The 1 Mb results are those of
step 21 ($DATA/swap/emb.f16.npy, same loci, same protocol). Both strands are averaged. Stored: the embedding of the
target bin and 4 bins on each side.

  CUDA_VISIBLE_DEVICES=g python 23_context_ag.py check        10 inputs at 1 Mb against step 21's stored embedding
  CUDA_VISIBLE_DEVICES=g python 23_context_ag.py 131072       (resumable; also 16384, 524288)
Outputs ($DATA/context/): short_<L>.f16.npy (2,200 x 9 x 3072; row order of jobs.parquet), jobs.parquet (the natural
inputs of step 20 with their row in step 21's array), done_short_<L>.npy
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd

import why_config as C

spec = importlib.util.spec_from_file_location("swap_ag", C.HOME / "21_swap_ag.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)                                           # build_model, build_input, dev (sequence access)

OUT = C.DATA / "context"
FULL, BIN = 1_048_576, 128
LENGTHS = [16_384, 131_072, 524_288]


def set_length(L):
    """Point step 21's model code at an input of L bp: the stored crop is the 64 bins around the centre."""
    S.NIN, S.HALF, S.NBIN = L, L // 2, L // BIN
    S.A0 = S.NBIN // 2 - 32


def jobs():
    f = OUT / "jobs.parquet"
    if not f.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        J = pd.read_parquet(C.DATA / "swap" / "jobs.parquet")
        J = J[J.cond.isin(["AA", "BB"])].rename(columns={"job": "swap_job"}).reset_index(drop=True)
        assert (J.don_hap == "").all()
        J.to_parquet(f, index=False)
    return pd.read_parquet(f)


def sequence(j, L):
    """The input of one natural job: L bp around the target bin."""
    lo = int(j.cut_lo)
    return S.dev.sequence(j.ctx_hap, j.ctx_contig, lo - L // 2, lo + L // 2)


def check(n=10):
    """The 1 Mb input through this script's path against step 21's stored embedding of the same job."""
    set_length(FULL)
    embed = S.build_model()
    J = jobs()
    E = np.load(C.DATA / "swap" / "emb.f16.npy", mmap_mode="r")
    for q in np.linspace(0, len(J) - 1, n).astype(int):
        j = J.iloc[q]
        e = embed(sequence(j, FULL))
        ref = np.asarray(E[int(j.swap_job)], np.float32)
        print(f"job {q} ({j.cond}): r with step 21 {np.corrcoef(e.ravel(), ref.ravel())[0, 1]:.5f}, "
              f"largest absolute difference {np.abs(e - ref).max():.3f}", flush=True)


def run(L):
    assert L in LENGTHS
    mode = "short"
    set_length(L)
    embed = S.build_model()
    J = jobs()
    f, df = OUT / f"{mode}_{L}.f16.npy", OUT / f"done_{mode}_{L}.npy"
    if not f.exists():
        np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(J), len(S.KEEP), 3072)).flush()
    E = np.lib.format.open_memmap(f, mode="r+")
    done = np.load(df) if df.exists() else np.zeros(len(J), bool)
    todo = np.flatnonzero(~done)
    print(f"{mode} {L:,} bp: {len(todo)} of {len(J)} inputs", flush=True)
    t0 = time.time()
    for n, q in enumerate(todo):
        j = J.iloc[q]
        s = sequence(j, L)
        assert len(s) == S.NIN, (len(s), S.NIN)
        E[q] = np.clip(embed(s), -65000, 65000).astype(np.float16)
        done[q] = True
        if n % 100 == 0 or n == len(todo) - 1:
            E.flush()
            np.save(df, done)
            print(f"  {done.sum()}/{len(J)} inputs, {(time.time() - t0) / (n + 1):.2f} s/input", flush=True)
    print(f"{mode} {L:,} bp done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        run(int(sys.argv[1]))
