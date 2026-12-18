"""Step 41: align the library and the unique allelic loci to each whole haplotype assembly (phase D leakage).

Step 15 aligned only each haplotype's duplicated regions to the library. A genome-wide training table built from the
assemblies (step 44) can contain held-out sequence anywhere, so, as step 23 does for hg38 and CHM13, the library
(step 14) and the unique allelic loci (CHM13 sequence +- WIN/2, step 23 al_fasta) are aligned to every haplotype's
contigs assigned to chr1-22/X (dx2.chrom_contigs, as the tracks of step 40; minimap2 LIB_ALN: asm10, up to 50 hits).
Step 42 turns the alignments into exclusion intervals.
Outputs ($DATA/v2/genomewide/align/): <hap>.library.paf.gz, <hap>.al.paf.gz
Usage: python 41_hapmap.py <individual> [threads]
"""
import importlib
import subprocess
import sys

import dx2

dx2.use_hw()
import genomes as G  # noqa: E402

S23 = importlib.import_module("23_genomewide")
OUT = dx2.GWT / "align"


def run(ind, threads=16):
    OUT.mkdir(parents=True, exist_ok=True)
    queries = {"library": dx2.DATA / "library" / "library.fa", "al": S23.al_fasta()}
    for hid in dx2.haps(ind):
        outs = {q: OUT / f"{hid}.{q}.paf.gz" for q in queries}
        if all(o.exists() for o in outs.values()):
            continue
        h = G.Hap(hid)
        contigs = dx2.chrom_contigs(h)
        fa, idx, lst = dx2.TMP / f"hapmap_{hid}.fa", dx2.TMP / f"hapmap_{hid}.mmi", dx2.TMP / f"hapmap_{hid}.lst"
        lst.write_text("\n".join(contigs) + "\n")
        subprocess.run(["twoBitToFa", f"-seqList={lst}", str(h.twobit), str(fa)], check=True)
        subprocess.run(f"minimap2 -x asm10 -t {threads} -d {idx} {fa} 2> {OUT / hid}.mmi.log", shell=True, check=True)
        for q, o in outs.items():
            if not o.exists():
                subprocess.run(f"minimap2 {' '.join(dx2.LIB_ALN)} -t {threads} {idx} {queries[q]} 2> {o}.log "
                               f"| gzip -1 > {o}.part && mv {o}.part {o}", shell=True, check=True)
        for f in (fa, idx, lst):
            f.unlink()
        print(hid, len(contigs), "contigs aligned", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
