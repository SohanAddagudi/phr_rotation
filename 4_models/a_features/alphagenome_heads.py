"""AlphaGenome's own 128 bp output heads, human, from the frozen checkpoint (env hw_alphagenome, CPU, ~2 min).

Every genome-track head of AlphaGenome (ATAC, DNase, PRO-cap, CAGE, RNA-seq, ChIP-TF, ChIP-histone) predicts its
tracks at 128 bp from the 3,072-d `embeddings_128bp` with ONE linear layer:
    prediction = softplus(e W + b) x softplus(scale)        (heads.GenomeTracksHead._predict, resolution_128)
This script saves W (3,072 x tracks), b, scale and the track metadata. No sequence, no labels.

Reads:  the checkpoint paths.ALPHAGENOME_CKPT
Writes: <features>/alphagenome/ag_heads128.npz (W, b, scale), ag_heads128_tracks.tsv (one row per track, in column order)
Usage:  python alphagenome_heads.py [-v]        (-v also prints the parameter names and shapes of the heads)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths as P  # noqa: E402

HEADS = ["atac", "dnase", "procap", "cage", "rna_seq", "chip_tf", "chip_histone"]


def head_weights(verbose=False):
    """(W, b, scale, tracks table) of the human tracks of every head in HEADS, concatenated in that order."""
    import jax
    from alphagenome.models import dna_model as dm
    from alphagenome_research.model import dna_model as ag

    settings = {o: ag.OrganismSettings() for o in (dm.Organism.HOMO_SAPIENS, dm.Organism.MUS_MUSCULUS)}
    model = ag.create(str(P.ALPHAGENOME_CKPT), organism_settings=settings, device=jax.devices("cpu")[0])
    p = model._params
    if verbose:
        for k in p:
            if "head" in k.lower():
                print(k, {kk: tuple(v.shape) for kk, v in p[k].items()})
    meta = model._metadata[dm.Organism.HOMO_SAPIENS]
    W, B, S, rows = [], [], [], []
    for h in HEADS:
        lin = [k for k in p if f"head/{h}/" in k and "resolution_128" in k and "multi_organism_linear" in k]
        sc = [k for k in p if f"head/{h}/" in k and "resolution_128" in k and "learnt_scale" in p[k]]
        assert len(lin) == 1 and len(sc) == 1, (h, lin, sc)
        w, b, s = np.asarray(p[lin[0]]["w"][0], np.float32), np.asarray(p[lin[0]]["b"][0], np.float32), np.asarray(p[sc[0]]["learnt_scale"][0], np.float32)
        df = getattr(meta, h).reset_index(drop=True)
        n = len(df)                               # human tracks: the first n channels (the rest is padding to the organism maximum)
        print(f"{h}: weight {w.shape}, {n} human tracks", flush=True)
        W.append(w[:, :n])
        B.append(b[:n])
        S.append(s[:n])
        df.insert(0, "head", h)
        rows.append(df)
    return np.concatenate(W, 1), np.concatenate(B), np.concatenate(S), pd.concat(rows, ignore_index=True)


def main(out=P.FEAT_AG):
    W, B, S, T = head_weights("-v" in sys.argv)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ag_heads128.npz", W=W, b=B, scale=S)
    T.to_csv(out / "ag_heads128_tracks.tsv", sep="\t", index=False)
    print(f"saved {W.shape} head matrix, {len(T)} tracks; columns {list(T.columns)[:12]}")
    print(T.groupby("head").size().to_string())


if __name__ == "__main__":
    main()
