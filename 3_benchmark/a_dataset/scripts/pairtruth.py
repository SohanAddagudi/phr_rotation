"""Copy-B truth over exact intervals, memory-light (v2 replacement for homologous_worse 03_truth step 4).

Same quantities, fibers, filters and split assignment as homologous_worse step 4 (identical output, checked
by 17_fiber.py --check on v1 data): for each pair and each bin-map row, copy B's raw sums over [b_lo, b_hi) --
covered bp, FIRE bp, methylated CpG calls, all CpG calls -- at full depth and for each of 20 splits x 4 quarters.
homologous_worse builds (81 tracks x 4 x region length) per-base arrays per copy-B region, which does not fit
multi-Mb duplicated blocks. Here each sum is a closed form over sorted fiber intervals:
  covered bp of [lo, hi) = G(hi) - G(lo), G(x) = sum_i clip(x - s_i, 0, e_i - s_i)
                         = (#s_i < x) x - sum_{s_i < x} s_i - [(#e_i < x) x - sum_{e_i < x} e_i]
  CpG calls in [lo, hi)  = #positions in [lo, hi) (searchsorted).
"""
import numpy as np


def _G(s_sorted, s_cum, e_sorted, e_cum, x):
    ns = np.searchsorted(s_sorted, x, side="left")
    ne = np.searchsorted(e_sorted, x, side="left")
    return ns * x - s_cum[ns] - (ne * x - e_cum[ne])


def _interval_sums(starts, ends, lo, hi):
    s, e = np.sort(starts), np.sort(ends)
    sc, ec = np.r_[0, np.cumsum(s)], np.r_[0, np.cumsum(e)]
    return _G(s, sc, e, ec, hi) - _G(s, sc, e, ec, lo)


def _point_counts(pos_sorted, lo, hi):
    return np.searchsorted(pos_sorted, hi, side="left") - np.searchsorted(pos_sorted, lo, side="left")


def region_tracks(fibers, sel, assign, r0, L):
    """Per fiber (in sel): clipped covered interval, FIRE intervals, CpG positions / methylated flags (region coords)."""
    cov_s, cov_e, cov_f = [], [], []
    fire_s, fire_e, fire_f = [], [], []
    cp_p, cp_m, cp_f = [], [], []
    for k, i in enumerate(sel):
        f = fibers[i]
        s0, e0 = max(f[1] - r0, 0), min(f[2] - r0, L)
        if e0 > s0:
            cov_s.append(s0)
            cov_e.append(e0)
            cov_f.append(k)
        fs = np.maximum(f[3] - r0, 0)
        fe = np.minimum(f[4] - r0, L)
        ok = fe > fs
        fire_s.append(fs[ok])
        fire_e.append(fe[ok])
        fire_f.append(np.full(int(ok.sum()), k))
        cp = f[5] - r0
        ok = (cp >= 0) & (cp < L)
        cp_p.append(cp[ok])
        cp_m.append(f[6][ok] >= 128)
        cp_f.append(np.full(int(ok.sum()), k))
    cat = lambda x, dt: np.concatenate(x).astype(dt) if len(x) else np.zeros(0, dt)  # noqa: E731
    return (np.array(cov_s, np.int64), np.array(cov_e, np.int64), np.array(cov_f, np.int64),
            cat(fire_s, np.int64), cat(fire_e, np.int64), cat(fire_f, np.int64),
            cat(cp_p, np.int64), cat(cp_m, bool), cat(cp_f, np.int64))


def pair_sums(tracks, assign_sel, lo, hi, n_splits, cpg_min_ml=128):
    """(1 + n_splits*4, 4 sums, n rows) raw sums over [lo, hi). assign_sel: (n_splits, n_fibers_in_region)."""
    cs, ce, cf, fs, fe, ff, pp, pm, pf = tracks
    n = len(lo)
    out = np.zeros((1 + n_splits * 4, 4, n))
    # track membership per fiber: 0 = all; 1 + s*4 + q
    def sums(mask_cov, mask_fire, mask_cp):
        o = np.zeros((4, n))
        if mask_cov.any():
            o[0] = _interval_sums(cs[mask_cov], ce[mask_cov], lo, hi)
        if mask_fire.any():
            o[1] = _interval_sums(fs[mask_fire], fe[mask_fire], lo, hi)
        if mask_cp.any():
            p = pp[mask_cp]
            m = pm[mask_cp]
            ps = np.sort(p)
            o[3] = _point_counts(ps, lo, hi)
            pms = np.sort(p[m])
            o[2] = _point_counts(pms, lo, hi)
        return o
    out[0] = sums(np.ones(len(cs), bool), np.ones(len(fs), bool), np.ones(len(pp), bool))
    for s in range(n_splits):
        a = assign_sel[s]
        for q in range(4):
            out[1 + s * 4 + q] = sums(a[cf] == q, a[ff] == q, a[pf] == q)
    return out
