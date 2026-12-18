"""Step 10: data-root layout and read-only links to inputs (assemblies, CRAM indexes, the CHM13 CRAM).

Links point at the assemblies (dx2.GENOMES) and at the homologous_worse stage 1 downloads in dx2.HW_DATA (never
copying or writing there): CRAM indexes, the CHM13 CRAM, and any diploid decoding reference (dsa.fa*) already there.
Decoding references that are missing are built by step 17a, covariate tracks by 10_covariates.py.
As run for release 6.0.0 this step also linked inputs that earlier runs had made and that do not depend on who else
is in the build: the six original people's covariate tracks and decoding references from homologous_worse, the 16
newer people's from the 22-person build (releases 2.0.0-5.0.0), and that build's hg38.2bit. Those builds are not
kept, so here the same code makes them in this build (10_covariates.py, step 17a), and step 23 reads the hg38 FASTA.
Usage: python 10_setup.py
"""
import dx2


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


def main():
    H = dx2.HW_DATA
    for d in ["regions", "fiberseq", "truth", "noise", "selfaln", "synteny", "library", "families", "leakage",
              "allelic", "bins", "dataset", "covariates"]:
        (dx2.DATA / d).mkdir(parents=True, exist_ok=True)
    link(dx2.GENOMES, dx2.DATA / "genomes")
    for ind in dx2.PEOPLE:
        src_root = H / "fiberseq" / ind
        for p in sorted(src_root.glob("*.crai")) + sorted(src_root.glob("dsa.fa*")) + sorted(src_root.glob("*.cram")):
            link(p.resolve(), dx2.DATA / "fiberseq" / ind / p.name)
    print({p.name: sorted(x.name for x in p.iterdir()) for p in sorted((dx2.DATA / "fiberseq").iterdir())})


if __name__ == "__main__":
    main()
