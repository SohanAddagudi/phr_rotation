"""Tables for training AlphaGenome's tower on the benchmark (env mp_torch, CPU): everything the JAX side needs, as .npz.

rows_map.npz (fold-independent): for every X row (copy A of the pair rows, copy B, normal bins; the row order of
every feature matrix) and window shift v = 0, 1: its job (the 1 Mb input of its region at that shift) and up to 3
(kept bin of the job, overlap weight) -- the row's feature is the overlap-weighted mean of those bins' embeddings (as
in the frozen pass). Check, when the frozen pass's raw embeddings are still in <features>/alphagenome/work/: features
rebuilt this way from them == the stored feature matrix (agraw).

f<k>_tables.npz, outer fold k (training = 3/5 of the families, validation = fold k + 1; test rows are not written):
  training rows (the rows and weights of glm_readout.units): tr_row, tr_qF (fraction of FIRE fibres), tr_nF (fibres),
      tr_vF, tr_qR (reads per million), tr_vR (weights; family-equal as the readout), tr_part (the cross-fitting part
      of the row's family / normal region: glm_xfit.py)
  validation rows (glm_readout.val_qnv): va_row, va_qF, va_nF, va_vF, va_qR, va_vR; the validation pair rows
      va_pair (index into the pair table), their family code va_fam and unit va_unit, and the evaluation sets
      ev_<assay>_<category>_{m,y,w} (mask over va_pair, measured copy difference, weight)
  heads: W (J + 1, 2, 3072), c (J + 1, 2): the J cross-fitted readouts, then the stored readout of `base` (all
      training families); rho (FIRE fibre correlation), theta (RNA dispersion); mu, sd (feature standardisation)
Reads:  <features>/alphagenome/jobs.tsv, agpca.npz (and agraw.f16.npy, work/emb_s*.f16.npy for the check);
        <runs>/<subset>/<base>/f<k>_xfit_heads.npz, f<k>_model.pt, f<k>_history.tsv; the subset's tables
Writes: <runs>/iter6_v6_lcl/unfreeze/rows_map.npz (kept when it exists), f<k>_tables.npz
Usage:  CUDA_VISIBLE_DEVICES= python 01_tables.py [base=ag-glm-nb] [folds=0]          (PHR_SUBSET=iter6_v6_lcl, the default)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c_readouts"))
import paths as P  # noqa: E402
from lib import bench as L  # noqa: E402
import glm_readout as G  # noqa: E402
import agft as A  # noqa: E402
import glm_xfit as XF  # noqa: E402

OUT = A.OUT
BIN = A.BIN


def copy_map(Jp, start, end, hap, contig):
    """For each copy bin: its job and up to 3 (grid bin of the job, overlap weight); job -1 when no region holds it."""
    job = np.full(len(start), -1, np.int64)
    Gb = np.full((len(start), 3), -1, np.int64)
    Wt = np.zeros((len(start), 3), np.float32)
    key = pd.DataFrame({"hap": hap, "contig": contig})
    for (h, c), ix in key.groupby(["hap", "contig"]).indices.items():
        g = Jp[(Jp.hap == h) & (Jp.contig == c)].sort_values("start")
        if not len(g):
            continue
        s, e = start[ix], end[ix]
        mid = (s + e) // 2
        k = np.searchsorted(g.start.to_numpy(), mid, side="right") - 1
        ok = (k >= 0) & (mid < g.end.to_numpy()[np.maximum(k, 0)])
        k = np.maximum(k, 0)
        o, g0, g1 = g.out_start.to_numpy()[k], g.g0.to_numpy()[k], g.g1.to_numpy()[k]
        job[ix[ok]] = g.job.to_numpy()[k[ok]]
        for q in range(3):
            gb = (s - o) // BIN + q
            ov = np.minimum(e, o + (gb + 1) * BIN) - np.maximum(s, o + gb * BIN)
            use = ok & (ov > 0) & (gb >= g0) & (gb < g1)
            Gb[ix[use], q] = (gb - g0)[use]
            Wt[ix[use], q] = ov[use]
    tot = Wt.sum(1, keepdims=True)
    return job, Gb, np.divide(Wt, tot, out=np.zeros_like(Wt), where=tot > 0)


def make_rows_map(b, nb, log):
    J = A.jobs()
    nA = len(b)
    sides = [("paired", b.hap_a.to_numpy(), b.a_contig.astype(str).to_numpy(), b.a_start.to_numpy(np.int64), b.a_end.to_numpy(np.int64)),
             ("paired", b.hap_b.to_numpy(), b.b_contig.astype(str).to_numpy(), b.b_start.to_numpy(np.int64), b.b_end.to_numpy(np.int64)),
             ("normal", nb.hap.to_numpy(), nb.contig.astype(str).to_numpy(), nb.start.to_numpy(np.int64), nb.end.to_numpy(np.int64))]
    n = 2 * nA + len(nb)
    job, Gm, Wt = np.full((n, 2), -1, np.int32), np.zeros((n, 2, 3), np.int16), np.zeros((n, 2, 3), np.float32)
    for v, sh in enumerate(sorted(J["shift"].unique())):
        base = 0
        for part, hap, contig, s, e in sides:
            jb, g, w = copy_map(J[(J.part == part) & (J["shift"] == sh)], s, e, hap, contig)
            w = np.where(g >= 0, w, 0)
            job[base:base + len(s), v], Gm[base:base + len(s), v], Wt[base:base + len(s), v] = jb, g.clip(0), w
            base += len(s)
        log(f"shift {sh}: rows with a job {int((job[:, v] >= 0).sum()):,} of {n:,}")
    assert (job >= 0).all() and (Wt.sum(2) > 0.99).all(), "uncovered rows"
    return J, dict(job=job, G=Gm, Wt=Wt)


def check_rows_map(J, M, log, work=A.C.AG_WORK):
    """600 random rows: the standardised feature rebuilt from the frozen pass's stored embeddings (mean of the two
    shifts) against the stored feature matrix."""
    job, Gm, Wt = M["job"], M["G"], M["Wt"]
    if not all((work / f"emb_s{si}.f16.npy").exists() for si in range(A.C.AG_SHARDS)):
        log(f"check skipped: the frozen pass's embeddings (emb_s*.f16.npy) are not in {work}")
        return
    pz = np.load(P.FEAT_AG / "agpca.npz")
    emb = {si: np.load(work / f"emb_s{si}.f16.npy", mmap_mode="r") for si in range(A.C.AG_SHARDS)}
    X = np.load(L.FEATS["agraw"], mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(len(job), 600, replace=False))
    sh_, l0 = J.shard.to_numpy(), J.local0.to_numpy()
    x = np.zeros((len(idx), 3072), np.float32)
    for v in range(2):
        for q in range(3):
            for i, r in enumerate(idx):
                if Wt[r, v, q] > 0:
                    x[i] += 0.5 * Wt[r, v, q] * np.asarray(emb[int(sh_[job[r, v]])][l0[job[r, v]] + Gm[r, v, q]], np.float32)
    ref = np.asarray(X[idx], np.float32)
    z = (x - pz["mu"]) / pz["sd"]
    log(f"check, 600 rows: r(rebuilt standardised feature, stored agraw) {np.corrcoef(z.ravel(), ref.ravel())[0, 1]:.5f}, "
        f"max |diff| {np.abs(z - ref).max():.3f}")
    assert np.corrcoef(z.ravel(), ref.ravel())[0, 1] > 0.999


def rows_map(b, nb, log):
    f = OUT / "rows_map.npz"
    if f.exists():
        return dict(np.load(f))
    J, out = make_rows_map(b, nb, log)
    check_rows_map(J, out, log)
    np.savez(f, **out)
    return out


def fold_tables(b, nb, NP, k, base, pz, fam):
    """The arrays of f<k>_tables.npz and a one-line summary."""
    D = L.FoldData(b, nb, NP, k)
    Fd = D.Fd
    H = np.load(L.RUNS / base / f"f{k}_xfit_heads.npz")
    M = torch.load(L.RUNS / base / f"f{k}_model.pt")
    theta = XF.stored_theta(pd.read_csv(L.RUNS / base / f"f{k}_history.tsv", sep="\t"))
    part_u = torch.from_numpy(H["part"]).to(L.DEV)
    assert len(part_u) == D.U
    tr = {}
    for mode, tag in (("fire", "F"), ("rna", "R")):
        rows, q, n, v = (torch.cat(x) for x in zip(*G.units(D, mode)))
        tr[f"q{tag}"], tr[f"v{tag}"] = q.cpu().numpy().astype(np.float32), v.cpu().numpy()
        if tag == "F":
            tr["row"], tr["nF"] = rows.cpu().numpy(), n.cpu().numpy().astype(np.float32)
        else:
            assert (tr["row"] == rows.cpu().numpy()).all()
    parts = []
    for a0 in range(0, D.U, G.CH):                             # the unit of every training row, in units() order
        u = torch.arange(a0, min(a0 + G.CH, D.U), device=L.DEV)
        parts.append(torch.cat([part_u[u], part_u[u[D.is_pair[u]]]]))
    tr["part"] = torch.cat(parts).cpu().numpy().astype(np.int8)
    keep = (tr["vF"] > 0) | (tr["vR"] > 0)
    tr = {f"tr_{kk}": vv[keep] for kk, vv in tr.items()}
    va = dict(va_row=D.vrows.cpu().numpy(), va_pair=Fd.val_p, va_fam=fam[Fd.val_p], va_unit=b.unit.to_numpy()[Fd.val_p])
    for mode, tag in (("fire", "F"), ("rna", "R")):
        q, n, v = G.val_qnv(D, mode)
        va[f"va_q{tag}"], va[f"va_v{tag}"] = q.cpu().numpy().astype(np.float32), v.cpu().numpy()
        if tag == "F":
            va["va_nF"] = n.cpu().numpy().astype(np.float32)
    ev = {}
    for (tn, c), (m, y, w) in D.val_eval.items():
        ev[f"ev_{tn}_{c}_m"], ev[f"ev_{tn}_{c}_y"], ev[f"ev_{tn}_{c}_w"] = m, y, w
    W = np.concatenate([H["W"], np.stack([M["W_fire"].float().numpy(), M["W_rna"].float().numpy()])[None]])
    c = np.concatenate([H["c"], np.array([[float(M["c_fire"]), float(M["c_rna"])]], np.float32)])
    tabs = dict(**tr, **va, **ev, W=W.astype(np.float32), c=c.astype(np.float32), rho=float(M["rho"]),
                theta=theta, mu=pz["mu"], sd=pz["sd"], nA=len(b), nN=len(nb), main_fire=L.MAIN["fire"], main_rna=L.MAIN["rna"])
    msg = (f"fold {k}: training rows {int(keep.sum()):,} (FIRE weight > 0: {int((tr['tr_vF'] > 0).sum()):,}, RNA: "
           f"{int((tr['tr_vR'] > 0).sum()):,}), validation rows {len(va['va_row']):,} ({len(Fd.val_p):,} pair rows, "
           f"{len(np.unique(va['va_fam'])):,} families); heads {W.shape}, rho {float(M['rho']):.4f}, theta {theta:.3f}")
    return tabs, msg


def main():
    a = dict(s.split("=", 1) for s in sys.argv[1:])
    base = a.get("base", "ag-glm-nb")
    folds = [int(k) for k in a.get("folds", "0").split(",")]
    log = lambda s: print(f"[tables] {s}", flush=True)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    b, nb, NP = L.tables()
    rows_map(b, nb, log)
    pz = np.load(P.FEAT_AG / "agpca.npz")
    fam = pd.factorize(b.family_a)[0]
    for k in folds:
        tabs, msg = fold_tables(b, nb, NP, k, base, pz, fam)
        np.savez(OUT / f"f{k}_tables.npz", **tabs)
        log(msg)


if __name__ == "__main__":
    main()
