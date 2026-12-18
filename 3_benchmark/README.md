# 3_benchmark: the copy-pair benchmark

Can a model predict how two copies differ? The unit is one 128 bp bin of copy A paired with its aligned bin on copy B,
in the person's own assembly; the target is the measured difference between the copies (percent of fibres open, or
long-read RNA reads per million, on a log scale); the score is the Pearson r of predicted vs measured difference over
held-out families.

| Folder | What it builds | Where |
|---|---|---|
| `a_dataset/` | **dataset 6.0.0**: every duplicated copy pair of 26 genomes, bin by bin; pair classes (SD, PHR, PHR with an SD partner, allelic); families (segments linked when they align over >= 2 kb at >= 95% identity); five folds; the leakage check; fibre-half pseudo-replicates; normal single-copy regions; long-read RNA | `<data>/dataset_v6/` |
| `b_subset/` | **iter4_v6_lcl**: the 25 cell lines, every SD / PHR family with enough data, each family capped to a few people and copies; one-person labels; one **matched normal pair** per test pair of copies | `<data>/benchmark/iter4_v6_lcl/` |
| `c_pooled/` | **iter6_v6_lcl**, the final benchmark: the same rows, labels pooled over every person who carries the copy pair (at least 5); matched normal pairs pooled over the same people; replicate r | `<data>/benchmark/iter6_v6_lcl/` |

## b_subset

- `01_make_dev.py` : families drawn per fold, then people x copies caps (SD: 3 people x 3 copies, PHR: 10 x 6).
- `02_make_normal.py`, `03_halves.py`, `04_modalities.py` : normal regions, fibre halves, long-read RNA of every row.
- `06_matched_normal_pairs.py` : each test pair of copies gets one normal pair: two segments of normal test regions
  of the same haplotype and fold, of the same length, nearest on the pair's mean accessibility, mean expression and
  mean fibre depth, on each segment's GC content and distance to the contig end, and on the distance between the
  two. Only the pair's mean is matched, never each copy's own level, which would match on the difference being
  predicted. Balance table: `results/tables/benchmark/normal_match_balance.tsv`.

Steps 1 and 6 run from the data kept on the NAS (checked: both reproduce the stored files exactly). Steps 2-4 read
build intermediates of dataset 6.0.0 that were removed (see `a_dataset/README.md`); their outputs are stored in the
subset folder.

## c_pooled

One person's accessibility difference between two copies is almost pure noise (replicate r 0.03 with ~16 fibres per
copy). The same pair of copies is carried by many people, so their fibres are added up.

- `01_register.py` : every copy bin of every haplotype is placed on the coordinates of its locus representative
  (identity >= 95% within 1 kb on each side of the bin).
- `02_units.py` : a unit = one cell of copy A's locus paired with one place of copy B's locus; fibres and reads are
  counted within each person, then summed over people; 20 random splits of the people into two halves.
- `03_normal.py` : normal bins found in every haplotype through the chains to CHM13.
- `04_build.py` : writes the subset. A unit with >= 5 people (and >= 2 in each half of every split) gets the pooled
  label (about 320 fibres per copy); other rows keep their one-person label.
- `05_check.py` : checks, and the replicate r of every tier: `results/tables/benchmark/replicate_r.tsv`.
- `06_locus.py` : CHM13 place of every row, immunoglobulin flag, RefSeq exons.

```bash
bash c_pooled/run.sh       # ~40 min, CPU; runs from the data kept on the NAS
```

Checked after consolidation: every step reproduces the stored files exactly (the subset's checksums are identical).

Replicate r of the copy difference (test rows of all folds): accessibility, one person 0.03; accessibility, pooled,
bins open in a copy 0.44; matched normal pairs, one person 0.15, pooled 0.85; expression 0.90.
