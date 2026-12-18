"""Train AlphaGenome's transformer tower (LoRA) on the benchmark under the readout's own likelihoods: the run
`ft-xfit` (env hw_alphagenome, 1 GPU with 24 GB; 2.1 s per window, 16,000 windows = 9.5 h on one A30).

Start: the frozen trunk and the depth-aware exact readout `ag-glm-nb` (LoRA B = 0: the start is exactly that model).
One step = one 1 Mb window (a job: copy region x window shift; forward strand or reverse complement at random):
    x0 = encoder(DNA)                         frozen, no gradient
    e  = OutputEmbedder(tower(x0; LoRA))      the 128 bp embedding of the region's bins
    eta_i = c_h + w_h . (x_i - mu) / sd       x_i: overlap-weighted bins of training row i; h: the row's readout head
    loss  = FIRE: effective-depth binomial deviance / 2 (rho of the readout: beta-binomial quasi-likelihood)
            RNA:  negative-binomial deviance / 2 (theta of the readout), reads = reads per million x 15
            each assay divided by the frozen readout's own mean training loss, so both start at 1
Rows and weights are the readout's (glm_readout.units: pair copies and normal bins, family-equal). A window is drawn
with probability proportional to the weight of its rows, and its loss is the weighted mean over its rows, so the
expected step is the gradient of the readout's objective.

Cross-fitted heads: the readouts are FROZEN, and the rows of a family are scored by the readout that was refitted
    WITHOUT that family (J cross-fitting parts, glm_xfit.py). The trunk is trained on the readout's out-of-family
    errors: what it is asked to learn is the embedding from which a readout fitted on other families predicts this
    one, which is the situation at validation and test (the stored readout never saw those families).
Monitor (every val_every windows): the validation pair rows of val_fams random validation families, window shift 0,
forward strand, the stored readout: validation loss per assay relative to the frozen trunk on the same rows, and the
copy-difference r of the benchmark's categories (few families: a trend, not a score). The checkpoint with the lowest
sum of the two loss ratios is `best.npz`. Full validation scores: 03_predict.py + 04_score.py.

Reads:  <runs>/iter6_v6_lcl/unfreeze/f<fold>_tables.npz, rows_map.npz (01_tables.py); <runs>/iter6_v6_lcl/ag-glm-nb/
        f<fold>_eta_in.npy (glm_xfit.py); <features>/alphagenome/jobs.tsv; genomes; the AlphaGenome checkpoint
Writes: <runs>/iter6_v6_lcl/unfreeze/<name>/: config.json, history.tsv, ckpt_<windows>.npz (LoRA A and B of every
        adapted map), best.npz (link to the best checkpoint), state.pkl (resume)
Usage:  CUDA_VISIBLE_DEVICES=g python 02_train.py name=<run> fold=0 [rank=16] [lr=2e-4] [windows=16000] [acc=8]
        [clip=1] [val_every=2000] [val_fams=40] [seed=0] [resume=1]          (the defaults are the stored run ft-xfit)
"""
import json
import pickle
import queue
import sys
import threading
import time

import numpy as np

import agft as A

a_ = dict(s.split("=", 1) for s in sys.argv[1:])
NAME, FOLD = a_["name"], int(a_.get("fold", 0))
RANK, LR, WINDOWS, ACC = int(a_.get("rank", 16)), float(a_.get("lr", 2e-4)), int(a_.get("windows", 16000)), int(a_.get("acc", 8))
CLIP, VAL_EVERY, VAL_FAMS, SEED = float(a_.get("clip", 1.0)), int(a_.get("val_every", 2000)), int(a_.get("val_fams", 40)), int(a_.get("seed", 0))
RESUME = bool(int(a_.get("resume", 1)))
LIB, EPS = 15.0, 1e-5
RUN = A.OUT / NAME
RUN.mkdir(parents=True, exist_ok=True)
log = lambda s: print(f"[{NAME}] {s}", flush=True)  # noqa: E731

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

# ------------------------------------------------------------------------------------------- data
T = dict(np.load(A.OUT / f"f{FOLD}_tables.npz"))
RM = np.load(A.OUT / "rows_map.npz")
JOB, GB, WT = RM["job"], RM["G"], RM["Wt"]
J = A.jobs()
NH = len(T["W"])                                               # J cross-fitted heads + the stored one (last)
rho, theta = float(T["rho"]), float(T["theta"])


def np_loss(etaF, etaR, qF, nF, qR):
    """Per-row losses (numpy, float64): FIRE effective-depth binomial deviance / 2, RNA NB deviance / 2."""
    p = np.clip(1 / (1 + np.exp(-etaF.astype(np.float64))), EPS, 1 - EPS)
    q = qF.astype(np.float64)
    m = nF / (1 + (nF - 1) * rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = m * (np.where(q > 0, q * np.log(q / p), 0) + np.where(q < 1, (1 - q) * np.log((1 - q) / (1 - p)), 0))
        k, mu, r = qR.astype(np.float64) * LIB, np.exp(np.clip(etaR.astype(np.float64), -12, 12)) * LIB, 1 / theta
        lr_ = np.where(k > 0, k * np.log(k / mu), 0) - (k + r) * np.log((k + r) / (mu + r))
    return lf, lr_


# the frozen readout's mean training loss per assay (in sample: its stored link-scale predictions of every X row)
eta_in = np.load(A.BASE / f"f{FOLD}_eta_in.npy", mmap_mode="r")
e0 = np.asarray(eta_in[np.sort(T["tr_row"])])[np.argsort(np.argsort(T["tr_row"]))]
lf0, lr0 = np_loss(e0[:, 0], e0[:, 1], T["tr_qF"], T["tr_nF"], T["tr_qR"])
vF, vR = T["tr_vF"] / T["tr_vF"].sum(), T["tr_vR"] / T["tr_vR"].sum()
D0F, D0R = float((vF * lf0).sum()), float((vR * lr0).sum())
aF, aR = (vF / D0F).astype(np.float64), (vR / D0R).astype(np.float64)
hid_tr = T["tr_part"].astype(np.int32)                         # every training row is scored by its cross-fitted head
# training windows: (shift, job) -> its rows; drawn with probability proportional to the weight of its rows
share = (vF + vR) / 2
order, jstart, jid, prob = [], [], [], []
for v in range(2):
    jb = JOB[T["tr_row"], v]
    o = np.argsort(jb, kind="stable")
    u, st, cnt = np.unique(jb[o], return_index=True, return_counts=True)
    for jj, s0, c in zip(u, st, cnt):
        ix = o[s0:s0 + c]
        order.append(ix)
        jid.append((v, int(jj)))
        prob.append(share[ix].sum())
prob = np.array(prob) / np.sum(prob)
maxrows = max(len(o) for o in order)
RB = [0]                                                       # padded rows per window: ONE compiled shape (set below)
log(f"fold {FOLD}: {len(T['tr_row']):,} training rows in {len(order):,} windows (2 shifts), rows per window median "
    f"{int(np.median([len(o) for o in order]))} max {maxrows}; frozen readout's training loss FIRE {D0F:.5f} RNA {D0R:.5f}; "
    f"rho {rho:.4f} theta {theta:.3f}; cross-fitted heads (frozen)")


def window_arrays(v, jj, rows_ix, rc, hid, qF, nF, wF, qR, wR, rows):
    """Padded per-row arrays of one window: crop bin and weight of up to 3 bins, head, labels, weights."""
    j = J.iloc[jj]
    a, off, nk = A.crop(j, rc)
    g = GB[rows, v].astype(np.int32)
    gi = off + (nk - 1 - g if rc else g)
    R = next(r for r in RB if r >= len(rows))
    pad = lambda x, dt: np.concatenate([x, np.zeros((R - len(x),) + x.shape[1:], x.dtype)]).astype(dt)  # noqa: E731
    q, k, r = qF.astype(np.float64), qR.astype(np.float64) * LIB, 1 / theta
    with np.errstate(divide="ignore", invalid="ignore"):       # label-only terms of the two deviances (no gradient)
        cF = np.where(q > 0, q * np.log(q), 0) + np.where(q < 1, (1 - q) * np.log(1 - q), 0)
        cR = np.where(k > 0, k * np.log(k), 0) - (k + r) * np.log(k + r)
    return j, a, dict(gi=pad(gi, np.int32), wt=pad(WT[rows, v], np.float32), hid=pad(hid, np.int32), qF=pad(qF, np.float32),
                      mF=pad(nF / (1 + (nF - 1) * rho), np.float32), aF=pad(wF, np.float32), kR=pad(k, np.float32), aR=pad(wR, np.float32),
                      cF=pad(cF, np.float32), cR=pad(cR, np.float32))


def train_window(w, rc):
    v, jj = jid[w]
    ix = order[w]
    sc = 1 / (2 * prob[w])                                      # importance weight: the step is unbiased for the objective
    return window_arrays(v, jj, ix, rc, hid_tr[ix], T["tr_qF"][ix], T["tr_nF"][ix], aF[ix] * sc, T["tr_qR"][ix], aR[ix] * sc, T["tr_row"][ix])


# monitor: validation pair rows (both copies) of VAL_FAMS validation families, shift 0, forward strand, stored head
rngv = np.random.default_rng(1000 + FOLD)
fams = rngv.choice(np.unique(T["va_fam"]), min(VAL_FAMS, len(np.unique(T["va_fam"]))), replace=False)
pm = np.isin(T["va_fam"], fams)                                 # over the validation pair rows
nvp = len(T["va_pair"])
vsel = np.r_[np.flatnonzero(pm), nvp + np.flatnonzero(pm)]      # copy A rows, copy B rows in the validation row list
mon_rows = T["va_row"][vsel]
mon = dict(qF=T["va_qF"][vsel], nF=T["va_nF"][vsel], vF=T["va_vF"][vsel], qR=T["va_qR"][vsel], vR=T["va_vR"][vsel])
mjb = JOB[mon_rows, 0]
mo = np.argsort(mjb, kind="stable")
mu_, mst, mcnt = np.unique(mjb[mo], return_index=True, return_counts=True)
mon_w = [(int(jj), mo[s0:s0 + c]) for jj, s0, c in zip(mu_, mst, mcnt)]
unit_side = np.r_[T["va_unit"][pm] * 2, T["va_unit"][pm] * 2 + 1]
_, mon_inv = np.unique(unit_side, return_inverse=True)
npm = int(pm.sum())
EV = {}
for kk in T:
    if kk.startswith("ev_") and kk.endswith("_m"):
        tn, c = kk[3:-2].split("_", 1)
        m = T[kk]                                               # mask over the validation pair rows
        idx = np.flatnonzero(m)
        keep = pm[idx]
        if keep.sum() >= 20:
            pos = np.cumsum(pm) - 1                             # validation pair row -> row of the monitored subset
            EV[(tn, c)] = (pos[idx[keep]], T[f"ev_{tn}_{c}_y"][keep], T[f"ev_{tn}_{c}_w"][keep])
RB[0] = int(2 ** np.ceil(np.log2(max(maxrows, max(len(ix) for _, ix in mon_w)))))
log(f"monitor: {len(fams)} validation families, {npm:,} pair rows, {len(mon_w):,} windows; categories "
    + ", ".join(f"{tn}_{c} {len(v[0]):,}" for (tn, c), v in EV.items()))

# ------------------------------------------------------------------------------------------- model
model, encode, embed = A.build(remat=True)
P, S = model._params, model._state
MU, SD = jnp.asarray(T["mu"]), jnp.asarray(T["sd"])
enc = jax.jit(encode)


def row_eta(tr, x0, a, gi, wt, hid):
    e = embed(A.merge(P, tr["lora"]), S, x0, a)                 # (LCROP, 3072)
    z = jnp.einsum("ld,hcd->lhc", (e - MU) / SD, tr["W"]) + tr["c"]            # (LCROP, heads, 2)
    return (wt[..., None] * z[gi, hid[:, None]]).sum(1)         # (rows, 2): FIRE logit p, RNA log reads per million


def loss_fn(tr, fixed, x0, a, gi, wt, hid, qF, mF, aF, kR, aR, cF, cR):
    """Deviance / 2 of both assays, written without 0 log 0 (cF, cR: the label-only terms), so that rows with no
    FIRE fibre or no read have a finite gradient."""
    tr = {**fixed, **tr}
    eta = row_eta(tr, x0, a, gi, wt, hid)
    p = jnp.clip(jax.nn.sigmoid(eta[:, 0]), EPS, 1 - EPS)
    lf = mF * (cF - qF * jnp.log(p) - (1 - qF) * jnp.log1p(-p))
    lmu, r = jnp.clip(eta[:, 1], -12, 12) + np.log(LIB), 1 / theta
    lr_ = cR - kR * lmu + (kR + r) * jnp.log(jnp.exp(lmu) + r)
    LF, LR_ = (aF * lf).sum(), (aR * lr_).sum()
    return LF + LR_, (LF, LR_)


grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
eta_fn = jax.jit(row_eta)

trainable = {"lora": A.lora_init(P, RANK, SEED)}
fixed = {"W": jnp.asarray(T["W"]), "c": jnp.asarray(T["c"])}   # the readout heads stay frozen
updates_total = WINDOWS // ACC
sched = optax.warmup_cosine_decay_schedule(0.0, LR, min(50, updates_total // 10), updates_total, LR * 0.1)
opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(sched))
opt_state = opt.init(trainable)
apply = jax.jit(lambda g, s, p: (lambda u, s2: (optax.apply_updates(p, u), s2))(*opt.update(g, s, p)))
tree_add = jax.jit(lambda x, y: jax.tree_util.tree_map(jnp.add, x, y))
tree_scale = jax.jit(lambda x, s: jax.tree_util.tree_map(lambda v: v * s, x))
gnorm = jax.jit(optax.global_norm)

done, hist, best = 0, [], (np.inf, -1)
rng = np.random.default_rng(SEED + 1000 * FOLD)
if RESUME and (RUN / "state.pkl").exists():
    st = pickle.load(open(RUN / "state.pkl", "rb"))
    trainable, opt_state, done, hist, best = st["trainable"], st["opt_state"], st["done"], st["hist"], st["best"]
    rng.bit_generator.state = st["rng"]
    log(f"resumed at {done:,} windows")
json.dump(dict(name=NAME, fold=FOLD, heads="xfit", head="frozen", rank=RANK, lr=LR, windows=WINDOWS, acc=ACC, clip=CLIP, val_every=VAL_EVERY,
               val_fams=VAL_FAMS, seed=SEED, rho=rho, theta=theta, D0F=D0F, D0R=D0R, targets=list(A.TARGETS),
               trainable_parameters=int(sum(np.size(v) for v in jax.tree_util.tree_leaves(trainable)))), open(RUN / "config.json", "w"), indent=1)


def wcorr(x, y, w):
    w = w / w.sum()
    xm, ym = x - (w * x).sum(), y - (w * y).sum()
    return float((w * xm * ym).sum() / np.sqrt((w * xm ** 2).sum() * (w * ym ** 2).sum() + 1e-30))


def monitor():
    tr = {**fixed, **trainable}
    eta = np.zeros((len(mon_rows), 2), np.float64)
    for jj, ix in mon_w:
        j, a, d = window_arrays(0, jj, ix, False, np.full(len(ix), NH - 1, np.int32), mon["qF"][ix], mon["nF"][ix], mon["vF"][ix],
                                mon["qR"][ix], mon["vR"][ix], mon_rows[ix])
        with SEQ_LOCK:
            x = A.one_hot(j)
        x0 = enc(P, S, jnp.asarray(x[None]))
        eta[ix] = np.asarray(eta_fn(tr, x0, a, d["gi"], d["wt"], d["hid"]))[:len(ix)]
    lf, lr_ = np_loss(eta[:, 0], eta[:, 1], mon["qF"], mon["nF"], mon["qR"])
    out = dict(val_loss_fire=float((mon["vF"] * lf).sum() / mon["vF"].sum()), val_loss_rna=float((mon["vR"] * lr_).sum() / mon["vR"].sum()))
    pooled = (np.bincount(mon_inv, eta[:, 0]) / np.bincount(mon_inv))[mon_inv], (np.bincount(mon_inv, eta[:, 1]) / np.bincount(mon_inv))[mon_inv]
    lab = {"fire": np.log1p(100 / (1 + np.exp(-pooled[0]))), "rna": np.log1p(np.exp(np.clip(pooled[1], -12, 12)))}
    for (tn, c), (pos, y, w) in EV.items():
        out[f"val_r_{tn}_{c}"] = wcorr(lab[tn][pos] - lab[tn][npm + pos], y, w)
    return out


def checkpoint(row):
    global best
    np.savez(RUN / f"ckpt_{done}.npz", **{f"{m}|{k}": np.asarray(v) for m, d in trainable["lora"].items() for k, v in d.items()})
    crit = row["val_ratio_fire"] + row["val_ratio_rna"]
    if crit < best[0]:
        best = (crit, done)
        (RUN / "best.npz").unlink(missing_ok=True)
        (RUN / "best.npz").symlink_to(f"ckpt_{done}.npz")
    row.update(best_windows=best[1])
    hist.append(row)
    import pandas as pd
    pd.DataFrame(hist).to_csv(RUN / "history.tsv", sep="\t", index=False)
    pickle.dump(dict(trainable=jax.device_get(trainable), opt_state=jax.device_get(opt_state), done=done, hist=hist, best=best,
                     rng=rng.bit_generator.state), open(RUN / "state.pkl", "wb"))


def report(row):
    mf, mr = T["main_fire"].item(), T["main_rna"].item()
    log(f"{row['windows']:6d} windows | train {row.get('train_loss', float('nan')):.4f} (FIRE {row.get('train_fire', float('nan')):.4f} RNA "
        f"{row.get('train_rna', float('nan')):.4f}) | val loss ratio FIRE {row['val_ratio_fire']:.4f} RNA {row['val_ratio_rna']:.4f} | val r FIRE "
        f"{row.get('val_r_fire_' + mf, float('nan')):.3f} RNA {row.get('val_r_rna_' + mr, float('nan')):.3f} noIG "
        f"{row.get('val_r_rna_paralog_noIG', float('nan')):.3f} | best {row['best_windows']} | {row['hours']:.2f} h")


SEQ_LOCK = threading.Lock()                                    # the 2bit readers are shared by the feeder and the monitor
# every program is compiled and loaded BEFORE the encoder first runs: its convolutions take GPU memory outside JAX's
# arena, and a program loaded after that can fail with CUDA_ERROR_OUT_OF_MEMORY
_j, _a, _d = train_window(0, False)
_x0 = jnp.zeros((1, A.NBIN_IN, 1536), jnp.bfloat16)
grad_fn(trainable, fixed, _x0, _a, _d["gi"], _d["wt"], _d["hid"], _d["qF"], _d["mF"], _d["aF"], _d["kR"], _d["aR"], _d["cF"], _d["cR"])[0][0].block_until_ready()
eta_fn({**fixed, **trainable}, _x0, _a, _d["gi"], _d["wt"], _d["hid"]).block_until_ready()
apply(jax.tree_util.tree_map(jnp.zeros_like, trainable), opt_state, trainable)
del _x0
log("compiled")
t_start = time.time()
hours0 = hist[-1]["hours"] if hist else 0.0
if done == 0:
    m0 = monitor()
    ref = dict(val_loss_fire=m0["val_loss_fire"], val_loss_rna=m0["val_loss_rna"])
    row = dict(windows=0, **m0, val_ratio_fire=1.0, val_ratio_rna=1.0, hours=(time.time() - t_start) / 3600)
    checkpoint(row)
    report(row)
ref = dict(val_loss_fire=hist[0]["val_loss_fire"], val_loss_rna=hist[0]["val_loss_rna"])

# sequences are read ahead by one thread (the 2bit read is 0.1 - 1 s)
Q = queue.Queue(maxsize=6)


def feeder(draws, rcs):
    for w, rc in zip(draws, rcs):
        j, a, d = train_window(int(w), bool(rc))
        with SEQ_LOCK:
            x = A.one_hot(j, bool(rc))
        Q.put((a, d, x))
    Q.put(None)


draws = rng.choice(len(order), WINDOWS - done, p=prob)
rcs = rng.integers(0, 2, WINDOWS - done)
threading.Thread(target=feeder, args=(draws, rcs), daemon=True).start()
acc_g, acc_n, run = None, 0, dict(loss=0.0, fire=0.0, rna=0.0, gn=0.0, n=0, upd=0)
while True:
    item = Q.get()
    if item is None:
        break
    a, d, x = item
    x0 = enc(P, S, jnp.asarray(x[None]))
    (l, (LF, LR_)), g = grad_fn(trainable, fixed, x0, a, d["gi"], d["wt"], d["hid"], d["qF"], d["mF"], d["aF"], d["kR"], d["aR"], d["cF"], d["cR"])
    l = float(l)
    if not np.isfinite(l):
        log(f"non-finite loss at window {done}: skipped")
        done += 1
        continue
    acc_g = g if acc_g is None else tree_add(acc_g, g)
    acc_n += 1
    run["loss"] += l
    run["fire"] += float(LF)
    run["rna"] += float(LR_)
    run["n"] += 1
    done += 1
    if acc_n == ACC:
        g_ = tree_scale(acc_g, 1.0 / ACC)
        gn = float(gnorm(g_))
        if np.isfinite(gn):
            run["gn"] += gn
            run["upd"] += 1
            trainable, opt_state = apply(g_, opt_state, trainable)
        else:
            log(f"non-finite gradient at window {done}: update skipped")
        acc_g, acc_n = None, 0
    if done % 200 == 0:
        log(f"  {done:6d} windows, train loss {run['loss'] / max(run['n'], 1):.4f}, |grad| {run['gn'] / max(run['upd'], 1):.3f}, "
            f"{(time.time() - t_start) / 3600:.2f} h")
    if done % VAL_EVERY == 0 or done == WINDOWS:
        m = monitor()
        row = dict(windows=done, **m, val_ratio_fire=m["val_loss_fire"] / ref["val_loss_fire"], val_ratio_rna=m["val_loss_rna"] / ref["val_loss_rna"],
                   train_loss=run["loss"] / max(run["n"], 1), train_fire=run["fire"] / max(run["n"], 1), train_rna=run["rna"] / max(run["n"], 1),
                   grad_norm=run["gn"] / max(run["upd"], 1), hours=hours0 + (time.time() - t_start) / 3600)
        checkpoint(row)
        report(row)
        run = dict(loss=0.0, fire=0.0, rna=0.0, gn=0.0, n=0, upd=0)
log(f"RESULT {NAME} fold {FOLD}: best checkpoint {best[1]} windows (sum of the two validation loss ratios {best[0]:.4f}; frozen = 2)")
