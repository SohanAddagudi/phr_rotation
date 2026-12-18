"""Step 22 (env mp_torch, CPU, ~2 min): copy sequence or surrounding context? Analysis of the 2 x 2 swap experiment
(20_swap_select.py, 21_swap_ag.py).

For every locus and block size, with f(sequence, context) the model's prediction at the target bin:
    D  = f(A, A) - f(B, B)                                  the predicted difference of the natural copies
    S  = [ (f(A,A) - f(B,A)) + (f(A,B) - f(B,B)) ] / 2      sequence effect: same context, the block exchanged
    Cx = [ (f(A,A) - f(A,B)) + (f(B,A) - f(B,B)) ] / 2      context effect: same block, the surroundings exchanged
    D = S + Cx exactly;  I = f(A,A) - f(B,A) - f(A,B) + f(B,B)  (non-additivity of the two)
Readouts of the same AlphaGenome embedding:
    fire, rna        the benchmark's depth-aware readout (run ag-glm-nb; the weights of the locus's test fold)
Per class (SD, PHR, allelic, normal), readout and block size (families resampled 1,000 times):
    share_seq        sum(S D) / sum(D^2): the share of the predicted difference that travels with the block
                     (1 - share_seq travels with the context)
    r_S, r_Cx        r of each part with D
    with the measured difference y (pooled over people for SD / PHR / normal; one person for allelic):
    r_D_y, r_S_y, r_Cx_y   and   cov_seq = sum(S y) / sum(D y): the share of the model's agreement with the data that
                     comes from the sequence part
A block size that reaches beyond the homologous stretch on both sides is the "full" swap (its values are reused).
The RNA label is used only where the benchmark scores it (RNA-confident, outside the immunoglobulin loci, pooled for
SD / PHR). "Context" is everything outside the swapped stretch: for many pairs it still holds other aligned pieces of
the same pair (the stretch ends at rearrangements and gaps > 5 kb), so 1 - share_seq is an UPPER bound on the effect
of non-homologous surroundings; the strata "no other homology in the input" / "more homology outside the stretch"
(by the pair's own aligned bins within the 1 Mb input) show how much that matters.
Further strata of the paralog classes: identity of the copies (< 98%, 98 - 99.5%, >= 99.5%) and length of the swapped
homologous stretch (< 8, 8 - 32, >= 32 kb). seq_larger = share of loci whose sequence effect is the larger of the two.
Outputs: results/swap_summary.tsv, swap_loci.tsv (per locus and block), swap_checks.txt
Usage: python 22_swap_analyze.py
"""
import sys

import numpy as np
import pandas as pd
import torch

import why_config as C
import ilib as I

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("sel", C.HOME / "20_swap_select.py")
SEL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SEL)
SW = C.DATA / "swap"
BLOCKS = ["m4", "m16", "m64", "m256", "full"]
BLOCK_BP = {"m4": 9 * 128, "m16": 33 * 128, "m64": 129 * 128, "m256": 513 * 128}
READOUTS = ["fire", "rna"]



def main():
    Lc = pd.read_parquet(SW / "loci.parquet")
    J = pd.read_parquet(SW / "jobs.parquet")
    E = np.load(SW / "emb.f16.npy", mmap_mode="r")
    done = np.zeros(len(J), bool)
    for f in SW.glob("done_p*of*.npy"):
        k, m = (int(v) for v in f.stem.replace("done_p", "").split("of"))
        done[np.arange(len(J))[k::m]] = np.load(f)
    full_loc = J.assign(done=done).groupby("locus").done.all()
    Lc = Lc[Lc.locus.map(full_loc)].reset_index(drop=True)
    I.log(f"inputs done {done.sum():,} of {len(J):,}; complete loci {len(Lc):,}: {Lc.cls.value_counts().to_dict()}")
    # ---- labels that can be scored, and whether the pair has more homology in the input than the swapped stretch
    Uu = I.units().set_index("unit")
    lp_ig = pd.read_parquet(C.LOCUS_PAIRS, columns=["ig"]).ig.to_numpy()
    pooled_rna = Lc.unit.map(Uu.tier_rna).eq("pooled").to_numpy()
    ig = np.where(Lc.irow.to_numpy() >= 0, lp_ig[np.clip(Lc.irow.to_numpy(), 0, None)] != "", False)
    # RNA label used only where the benchmark scores it: confident, outside the immunoglobulin loci, and (SD / PHR) pooled
    Lc["y_rna_ok"] = Lc.rna_ok.to_numpy(bool) & ~ig & (pooled_rna | (Lc.cls == "allelic").to_numpy())
    bb = pd.read_parquet(C.SUB6 / "bins.parquet", columns=["pair_uid", "a_bin", "a_start", "b_start", "rc_b"])
    bb["irow"] = np.arange(len(bb))
    bb = bb[bb.pair_uid.isin(set(Lc.pair_uid))].sort_values(["pair_uid", "a_start"], kind="stable").reset_index(drop=True)
    ch = np.zeros(len(bb), np.int64)
    for _, ix in bb.groupby("pair_uid", sort=False).indices.items():
        ch[ix] = SEL.chains(bb.iloc[ix])
    bb["chain"] = ch
    tgt = bb.set_index("irow")
    out_bins = []
    for r in Lc.itertuples():
        if r.irow < 0:
            out_bins.append(0)
            continue
        t = tgt.loc[r.irow]
        g = bb[bb.pair_uid == r.pair_uid]
        out_bins.append(int(((g.chain != t.chain) & ((g.a_start - t.a_start).abs() <= 524_288)).sum()))
    Lc["hom_outside_bins"] = out_bins                                        # aligned bins of the same pair in A's input, outside the stretch
    I.log("loci whose pair has no other aligned bins within the 1 Mb input: " +
          str(Lc[Lc.cls != "normal"].groupby("cls").hom_outside_bins.apply(lambda v: f"{int((v == 0).sum())} of {len(v)}").to_dict()))
    e = np.asarray(E[:, 4], np.float32)                                    # the target bin
    pz = np.load(C.FEAT_AG / "agpca.npz")
    x = (e - pz["mu"]) / pz["sd"]
    fold = J.locus.map(Lc.set_index("locus").fold).to_numpy()
    Wt = {k: torch.load(C.RUNS / C.FINAL / f"f{k}_model.pt", weights_only=False) for k in range(5)}
    P = {r: np.full(len(J), np.nan) for r in READOUTS}
    for k in range(5):
        mk = (fold == k) & done
        if mk.any():
            P["fire"][mk] = np.log1p(100 / (1 + np.exp(-(x[mk] @ Wt[k]["W_fire"].numpy().astype(np.float32) + Wt[k]["c_fire"]))))
            P["rna"][mk] = np.log1p(np.exp(np.clip(x[mk] @ Wt[k]["W_rna"].numpy().astype(np.float32) + Wt[k]["c_rna"], -12, 12)))
    key = pd.Series(np.arange(len(J)), index=pd.MultiIndex.from_arrays([J.locus, J.cond]))

    def val(r, loci, cond):
        idx = key.reindex(pd.MultiIndex.from_arrays([loci, [cond] * len(loci)])).to_numpy()
        out = np.full(len(loci), np.nan)
        ok = np.isfinite(idx)
        out[ok] = P[r][idx[ok].astype(int)]
        return out

    loci = Lc.locus.to_numpy()
    rows = []
    for r in READOUTS:
        fAA, fBB = val(r, loci, "AA"), val(r, loci, "BB")
        fullBA, fullAB = val(r, loci, "BA_full"), val(r, loci, "AB_full")
        for blk in BLOCKS:
            fBA, fAB = val(r, loci, f"BA_{blk}"), val(r, loci, f"AB_{blk}")
            if blk != "full":                                             # a radius beyond the homologous stretch = the full swap
                beyond = (Lc.cls != "normal").to_numpy() & ~np.isfinite(fBA) & (np.maximum(Lc.eL, Lc.eR).to_numpy() <= int(blk[1:]))
                fBA, fAB = np.where(beyond, fullBA, fBA), np.where(beyond, fullAB, fAB)
            D = fAA - fBB
            S = ((fAA - fBA) + (fAB - fBB)) / 2
            Cx = ((fAA - fAB) + (fBA - fBB)) / 2
            rows.append(pd.DataFrame(dict(locus=loci, readout=r, block=blk, fAA=fAA, fBB=fBB, fBA=fBA, fAB=fAB, D=D, S=S, Cx=Cx,
                                          Int=fAA - fBA - fAB + fBB)))
    X = pd.concat(rows, ignore_index=True).merge(Lc[["locus", "cls", "stratum", "kind", "family", "identity", "dT", "dT_rna", "active", "active_rna",
                                                     "rna_ok", "pd_fire", "pd_rna", "eL", "eR", "full_lenA", "same_contig", "dist", "people",
                                                     "y_rna_ok", "hom_outside_bins"]], on="locus")
    X = X[np.isfinite(X.S)]
    X["y"] = np.where(X.readout == "fire", X.dT, np.where(X.y_rna_ok, X.dT_rna, np.nan))
    X["context_kind"] = np.where(X.cls == "normal", "", np.where(X.hom_outside_bins == 0, "no other homology in the input", "more homology outside the stretch"))
    par = X.cls.isin(["SD", "PHR"]).to_numpy()
    X["id_cls"] = np.where(par, pd.cut(X.identity, [0, 0.98, 0.995, 2], labels=["identity < 98%", "identity 98 - 99.5%", "identity >= 99.5%"], right=False).astype(str), "")
    X["len_cls"] = np.where(X.cls != "normal", pd.cut(X.full_lenA, [0, 8_000, 32_000, 10 ** 9], labels=["stretch < 8 kb", "stretch 8 - 32 kb", "stretch >= 32 kb"],
                                                      right=False).astype(str), "")
    X.to_csv(C.RES / "swap_loci.tsv", sep="\t", index=False, float_format="%.5g")

    chk = []
    n0 = X[(X.readout == "fire") & (X.block == "m4")]
    chk.append(f"natural inputs against the benchmark's stored predictions (one centred window here, two shifted windows and pooled "
               f"haplotypes there): r of the recomputed with the stored predicted FIRE difference {np.corrcoef(n0.D, n0.pd_fire)[0, 1]:.3f}; "
               f"RNA {np.corrcoef(*(X[(X.readout == 'rna') & (X.block == 'm4')][['D', 'pd_rna']].dropna().to_numpy().T))[0, 1]:.3f} ({len(n0)} loci)")
    for cls in ("SD", "PHR", "allelic", "normal"):
        q = n0[n0.cls == cls]
        chk.append(f"   {cls}: r {np.corrcoef(q.D, q.pd_fire)[0, 1]:.3f} (n = {len(q)}); r of recomputed D with the measured difference {np.corrcoef(q.D, q.dT)[0, 1]:.3f}, stored {np.corrcoef(q.pd_fire, q.dT)[0, 1]:.3f}")

    S = []
    for (r, cls, blk), q in X.groupby(["readout", "cls", "block"], sort=False):
        extra = [c for col in ("context_kind", "id_cls", "len_cls") for c in sorted(q[col].unique()) if c]
        for stratum in ["all"] + sorted(q.stratum.unique()) + extra:
            g = q if stratum == "all" else q[(q.stratum == stratum) | (q.context_kind == stratum) | (q.id_cls == stratum) | (q.len_cls == stratum)]
            if len(g) < 25:
                continue
            boot = I.Boot(g.family.to_numpy(), seed=I.seed_of("swap", r, cls, blk, stratum))
            w = np.ones(len(g))
            D, Sx, Cx, y = g.D.to_numpy(), g.S.to_numpy(), g.Cx.to_numpy(), g.y.to_numpy(float)
            dd = boot.mean(D * D, w)
            row = dict(readout=r, cls=cls, block=blk, stratum=stratum, loci=len(g), families=boot.G,
                       block_bp_median=float(np.median(g.full_lenA)) if blk == "full" else BLOCK_BP[blk],
                       rms_D=float(np.sqrt(np.mean(D * D))), rms_S=float(np.sqrt(np.mean(Sx * Sx))), rms_Cx=float(np.sqrt(np.mean(Cx * Cx))),
                       seq_larger=float(np.mean(np.abs(Sx) > np.abs(Cx))),
                       **dict(zip(["share_seq", "share_seq_lo", "share_seq_hi"], I.ci(boot.mean(Sx * D, w) / dd))),
                       **dict(zip(["r_S", "r_S_lo", "r_S_hi"], I.ci(boot.corr(Sx, D, w)))),
                       **dict(zip(["r_Cx", "r_Cx_lo", "r_Cx_hi"], I.ci(boot.corr(Cx, D, w)))),
                       **dict(zip(["interaction", "interaction_lo", "interaction_hi"], I.ci(boot.mean(g.Int.to_numpy() ** 2, w) / dd))))
            oky = np.isfinite(y)
            if oky.sum() >= 25:
                wy = oky.astype(float)
                yy = np.where(oky, y, np.nan)
                row.update(n_y=int(oky.sum()),
                           **dict(zip(["r_D_y", "r_D_y_lo", "r_D_y_hi"], I.ci(boot.corr(D, yy, wy)))),
                           **dict(zip(["r_S_y", "r_S_y_lo", "r_S_y_hi"], I.ci(boot.corr(Sx, yy, wy)))),
                           **dict(zip(["r_Cx_y", "r_Cx_y_lo", "r_Cx_y_hi"], I.ci(boot.corr(Cx, yy, wy)))),
                           **dict(zip(["cov_seq", "cov_seq_lo", "cov_seq_hi"], I.ci(boot.mean(Sx * yy, wy) / boot.mean(D * yy, wy)))))
            S.append(row)
    S = pd.DataFrame(S)
    S.to_csv(C.RES / "swap_summary.tsv", sep="\t", index=False, float_format="%.4f")
    (C.RES / "swap_checks.txt").write_text("\n".join(chk) + "\n")
    print("\n".join(chk))
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
    a = S[S.stratum == "all"]
    for r in READOUTS:
        print(f"\n{r}\n", a[a.readout == r][["cls", "block", "loci", "families", "block_bp_median", "rms_D", "rms_S", "rms_Cx", "share_seq", "share_seq_lo", "share_seq_hi",
                                              "interaction", "r_D_y", "r_S_y", "r_Cx_y", "cov_seq"]].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
