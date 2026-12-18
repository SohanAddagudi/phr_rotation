"""Sequence differences between two aligned copies of one bin: rc() and counts(), used by 19_bins.py.

Taken unchanged from dupli_pred (scripts/02_seqdiff.py, "Step 2: sequence divergence between the two copies at every
homologous bin"), the project that first made per-bin sequence-difference tables. Only these two functions are used by
the dataset build; that module's own run() (its tables for six people, with dupli_pred's config and data paths) is not
part of this repository.
"""
import edlib

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s):
    return s.translate(COMP)[::-1]


def counts(a, b):
    """mismatches, inserted bp (in A), deleted bp (in B), indel events of a global alignment of a vs b."""
    if a == b:
        return 0, 0, 0, 0
    if not a or not b:
        return 0, len(a), len(b), int(bool(a)) + int(bool(b))
    r = edlib.align(a, b, mode="NW", task="path")
    x = i = d = ev = 0
    num = ""
    for ch in r["cigar"]:
        if ch.isdigit():
            num += ch
            continue
        n, num = int(num), ""
        if ch == "X":
            x += n
        elif ch == "I":
            i += n
            ev += 1
        elif ch == "D":
            d += n
            ev += 1
    return x, i, d, ev
