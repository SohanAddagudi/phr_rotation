"""Link-scale predictions of the validation pair rows from a trained tower (env hw_alphagenome, 1 GPU per worker;
6,231 validation windows x 2 shifts x 2 strands of fold 0 = 3.4 h on two A30).

For every validation pair row (copy A and copy B) of outer fold k: eta = (FIRE logit p, RNA log reads per million)
from the stored readout of `ag-glm-nb` on the embedding of the adapted trunk, mean of the forward and
reverse-complement strand and of the window shifts asked for -- the frozen pass's views (2 shifts x 2 strands), so
ckpt=frozen (no adapters) reproduces `ag-glm-nb`'s own validation predictions (the pipeline check of the stored run:
r 1.00000 on both link scales on 12,411 rows; its outputs are pred/frozen_*).
Resumable; several workers split the windows (part=k/m).

Reads:  <runs>/iter6_v6_lcl/unfreeze/f<fold>_tables.npz, rows_map.npz, <name>/best.npz or ckpt_<windows>.npz;
        <features>/alphagenome/jobs.tsv; genomes; the AlphaGenome checkpoint
Writes: <runs>/iter6_v6_lcl/unfreeze/<name>/pred/<ckpt>_s<shift>_p<k>of<m>.npz (done mask over the worker's
        windows, eta sum per row)
Usage:  CUDA_VISIBLE_DEVICES=g python 03_predict.py name=<run> fold=0 [ckpt=best|frozen|<windows>] [shifts=0,1] [part=0/1]
"""
import sys
import time

import numpy as np

import agft as A

a_ = dict(s.split("=", 1) for s in sys.argv[1:])
NAME, FOLD, CK = a_["name"], int(a_.get("fold", 0)), a_.get("ckpt", "best")
SHIFTS = [int(v) for v in a_.get("shifts", "0,1").split(",")]
K, M = (int(v) for v in a_.get("part", "0/1").split("/"))
RUN = A.OUT / NAME
(RUN / "pred").mkdir(parents=True, exist_ok=True)
log = lambda s: print(f"[{NAME} predict {CK} {K}/{M}] {s}", flush=True)  # noqa: E731

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

T = dict(np.load(A.OUT / f"f{FOLD}_tables.npz"))
RM = np.load(A.OUT / "rows_map.npz")
JOB, GB, WT = RM["job"], RM["G"], RM["Wt"]
J = A.jobs()
nvp = len(T["va_pair"])
rows = T["va_row"][:2 * nvp]                                   # copy A rows, then copy B rows
model, encode, embed = A.build(remat=False)
P, S = model._params, model._state
W, c = T["W"][-1], T["c"][-1]                                  # the stored readout (all training families)
lora = {}
if CK != "frozen":
    z = np.load(RUN / ("best.npz" if CK == "best" else f"ckpt_{CK}.npz"))
    for key in z.files:
        if "|" in key:
            mod, nm = key.split("|")
            lora.setdefault(mod, {})[nm] = jnp.asarray(z[key])
PM = A.merge(P, lora) if lora else P
MU, SD, Wj, cj = jnp.asarray(T["mu"]), jnp.asarray(T["sd"]), jnp.asarray(W), jnp.asarray(c)


@jax.jit
def bins_eta(seq, a):
    """(LCROP, 2): the readout on every read-out trunk bin of one input."""
    e = embed(PM, S, encode(P, S, seq), a)
    return jnp.einsum("ld,cd->lc", (e - MU) / SD, Wj) + cj


for v in SHIFTS:
    jb = JOB[rows, v]
    o = np.argsort(jb, kind="stable")
    u, st, cnt = np.unique(jb[o], return_index=True, return_counts=True)
    mine = np.arange(len(u))[K::M]
    f = RUN / "pred" / f"{CK}_s{v}_p{K}of{M}.npz"
    if f.exists():
        z = np.load(f)
        done, eta = z["done"], z["eta"]
    else:
        done, eta = np.zeros(len(mine), bool), np.zeros((len(rows), 2), np.float32)
    todo = np.flatnonzero(~done)
    log(f"shift {v}: {len(todo):,} of {len(mine):,} windows to do ({len(u):,} in all)")
    t0 = time.time()
    for n, q in enumerate(todo):
        w = mine[q]
        ix = o[st[w]:st[w] + cnt[w]]
        j = J.iloc[int(u[w])]
        acc = np.zeros((len(ix), 2), np.float32)
        for rc in (False, True):
            a, off, nk = A.crop(j, rc)
            zb = np.asarray(bins_eta(jnp.asarray(A.one_hot(j, rc)[None]), a))
            g = GB[rows[ix], v].astype(np.int64)
            gi = off + (nk - 1 - g if rc else g)
            acc += 0.5 * (WT[rows[ix], v][..., None] * zb[gi]).sum(1)
        eta[ix] = acc
        done[q] = True
        if n % 200 == 0 or n == len(todo) - 1:
            np.savez(f, done=done, eta=eta, windows=u[mine])
            log(f"  shift {v}: {int(done.sum()):,}/{len(mine):,} windows, {(time.time() - t0) / (n + 1):.2f} s/window")
log("done")
