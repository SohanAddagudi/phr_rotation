"""Shared v2 loaders (no homologous_worse stage config imported, so any step can use them)."""
import pandas as pd

import dx2


def regions_all(ind):
    """Duplicated regions (step 11) plus unique allelic loci (step 16) of one person."""
    d = pd.read_csv(dx2.DATA / "regions" / ind / "regions.tsv", sep="\t")
    f = dx2.DATA / "allelic" / f"{ind}.regions.tsv"
    if f.exists():
        d = pd.concat([d, pd.read_csv(f, sep="\t")], ignore_index=True)
    return d


def pairs_all(ind, bm_columns=None):
    """Paralogous (step 12) and allelic (step 16) pairs and bin maps of one person."""
    p = [pd.read_csv(dx2.DATA / "regions" / ind / "pairs.tsv", sep="\t")]
    b = [pd.read_parquet(dx2.DATA / "regions" / ind / "binmaps.parquet", columns=bm_columns)]
    if (dx2.DATA / "allelic" / f"{ind}.pairs.tsv").exists():
        p.append(pd.read_csv(dx2.DATA / "allelic" / f"{ind}.pairs.tsv", sep="\t"))
        b.append(pd.read_parquet(dx2.DATA / "allelic" / f"{ind}.binmaps.parquet", columns=bm_columns))
    return pd.concat(p, ignore_index=True), pd.concat(b, ignore_index=True)
