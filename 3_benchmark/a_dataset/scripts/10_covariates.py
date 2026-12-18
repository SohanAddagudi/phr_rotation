"""Step 10b: 100 bp covariate tracks (base composition, repeats, genes, SDs) of every haplotype of the build.

Runs homologous_worse stage 2 step 2 unchanged, writing to $DATA/covariates/<hap>/. Region selection only needs
N content, satellite fraction and the SD tracks, so the genmap mappability masks are not computed. Tracks that already
exist are skipped (by the stage 2 code).
As run for release 6.0.0 the default was the 4 ONT people only: the six original people's tracks had been made by
homologous_worse itself (this same stage 2 code, there with its mappability masks, which the build does not use) and
the 16 newer people's by the 22-person build (this script), and both sets were linked. Those builds are not kept, so
the default here is everyone.
Usage: python 10_covariates.py [<hap> ...]   (default: every haplotype of dx2.PEOPLE)
"""
import importlib
import sys

import dx2

dx2.use_hw("02_regions")
S = importlib.import_module("02_covariates")

if __name__ == "__main__":
    for hid in sys.argv[1:] or [h for i in dx2.PEOPLE for h in dx2.haps(i)]:
        S.run(hid)
