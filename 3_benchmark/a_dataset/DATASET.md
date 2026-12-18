# Paralog and allelic copy-difference dataset, v2

**Two builds share this card.**
- `dupli_expand/v2/dataset`: releases 2.0.0-5.0.0 below (22 people).
- `dupli_expand/v6/dataset`: release **6.0.0** (26 people: the 22 plus 4 ONT Fiber-seq LCLs with matched short-read
  ATAC and RNA). Every step was rebuilt in its own folder (`DX_BUILD=v6 bash run_v6.sh`), so its files are named
  `bins.v6.0.0.parquet`, `pairs.v6.0.0.tsv`, `metadata.v6.0.0.json` and `bins_modalities.v6.0.0.parquet`; v2 files are
  never touched. See **Changelog, 6.0.0**.

Release `5.0.0` (built as `2.0.0`, plus phase D and one correction in `2.1.0`, plus normal regions in `3.0.0`, plus
split halves and test pairs of the normal regions in `4.0.0`, plus more modalities in `5.0.0`: see **Changelog**); the
family version (`fam-2.0.0-<setting>`) is in `metadata.json`. Training runs should record both.
`dataset_utils.load_bins()` reads the current table, `bins.v2.1.0.parquet` (unchanged since 2.1.0); `bins.parquet` is
kept as built. `metadata.v5.0.0.json` describes the current release; `metadata.json` is kept as it was for 2.1.0.

This is every duplicated sequence pair of 22 genomes, with the Fiber-seq signal of both copies at 128 bp,
both copies' sequence, read-placement confidence, noise labels, segment-level homology families, leakage-checked
folds and family weights. It also has allelic pairs (the two haplotypes of one person) in unique DNA and in
duplicated regions.

Phase D adds what a hybrid model with a binomial loss and a base-resolution branch needs:
- **Counts, not percentages.** For every bin of both copies: open fibers (k) out of covering fibers (n), summed over
  the bin's bases (`bins_counts.parquet`). FIRE % = 100 k / n, so a closed bin at depth 3 and one at depth 50 are no
  longer the same target.
- **Base resolution.** Per-base k, n, n_q20 and CpG calls for every haplotype, genome-wide (`tracks/`).
- **The genome-wide training table.** 2 kb tiles of all 43 assembled haplotypes with their counts and, per fold, a
  bit saying whether the tile may be used for training (`genomewide/`).

Release 3.0.0 adds **normal regions**: ordinary single-copy DNA, where the task is the level of one copy rather than a
difference between two. 114,688 bp regions of every haplotype, split into folds by whole autosome, with a fixed test
sample (`genomewide/normal/`). Models can now be trained and tested on duplicated pairs and on normal DNA under one set
of folds.

Release 4.0.0 adds **pseudo-replicates of the normal test regions** (the fibers of each region split into two random
halves, 20 times, as the pairs' bins always had), so normal DNA gets the same replicate ceiling and noise-corrected
metrics as the pairs, and **normal test pairs** (two different single-copy regions compared bin by bin), the
single-copy analog of a copy pair (`genomewide/normal/halves/`, `genomewide/normal/test_pairs.tsv`).

Release 5.0.0 adds **more modalities**, copy-resolved like FIRE wherever the data allow (`dataset_utils.MODALITIES`;
`load_modalities()`, row-aligned to the bins; `normal_modality()`):
- **Nucleosome occupancy** (all 22 people): from the same fibers and fiber splits as FIRE.
- **Kinnex long-read RNA** (20 people; not CHM13, HG002): aligned to each person's diploid assembly, read splits.
- **Matched short-read ATAC-seq and RNA-seq** (HG03516: 2 replicates each; HG002: 3): aligned here to each person's
  diploid assembly; real replicates; copy-specific only where reads map uniquely (MAPQ >= 20).

- **Built by:** `~/dupli_expand/v2` (`run_all.sh`).
- **Numbers:** `dataset_summary.txt` and `before_after.md`, in this folder.
- **Loading and splits:** `dataset_utils.py`.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Duplicated sequence | non-overlapping subset of SDs ≥ 95%, ≥ 10 kb (~45–50 Mb per haplotype) | all SD calls ≥ 90%, ≥ 1 kb, overlapping calls merged (~130 Mb per haplotype) |
| Homology unit | whole region | segment: the region cut wherever its set of homologous partners changes |
| Linking | CHM13 hit overlaps (incl. weak secondary hits) + pairs | direct alignment between segments at a set identity over a set length (default chosen by the leakage check) |
| Across genomes | CHM13 sequence hits | synteny: unique flanks on both sides of each copy |
| Giant families | one family held ~76% of confident bins | bridges (cut nodes) masked from train and test |
| Folds | balanced on confident bins | balanced on bins, reliable-difference mass, PHR / hard-pair families, kinds, identity and length tiers; families that touch or share sequence are kept in one fold where balance allows |
| Large families | dominate loss and evaluation | per-pair and per-bin weights: every family counts once |
| Leakage | not checked | every test window checked at 2 kb; leaking windows removed; build fails above 10% of any fold's test bins |
| Short / older SDs | excluded | included, tagged `len_tier` (short < 10 kb) and `id_tier` (core ≥ 95%, older 90–95%) |
| Noise labels | short pairs almost never `hard` (bootstrap SE ≈ 0) | bootstrap blocks scale with pair length (≥ 10 blocks) |
| Allelic pairs | none | unique-DNA loci (10,000 in CHM13 coordinates) + duplicated loci, matched by direct alignment |

## How it is built

1. **Duplicated regions (step 11).**
   - Source: each haplotype's own SD calls, fracMatch ≥ 0.90 and ≥ 1 kb, both copies on chr1–22/X contigs ≥ 5 Mb.
   - Overlapping calls are merged, so every base belongs to one region.
   - PHRs are separate regions.
   - Excluded: acrocentric short arms, and blocks with > 30% satellite or > 1% N.
2. **Per-haplotype duplication graph (step 12).**
   - All regions of a haplotype are aligned all-vs-all (`minimap2 -x asm20 -c --eqx -X -N 50 -p 0.1`).
   - Records used: ≥ 1 kb at ≥ 90% identity (= / columns), copies disjoint, and SD-supported (both ends overlap
     the two copies of one SD call by ≥ 500 bp).
   - Unsupported records are 96% repeat-dominated (mostly L1), compared with 18% of supported ones.
   - Regions are cut at every used record's start and end (cuts < 128 bp apart merged), giving segments: ~35k per
     haplotype, median 1.3 kb, 95% of bases with one partner set end to end.
   - Each record is cut into chunks of L aligned bp, with L = 2 kb and 5 kb. A chunk links the segments it maps
     onto each other and carries its identity.
   - Paralogous pairs are (region, region) with used records, with ≥ 8 homologous 128 bp bins. Copy B is taken
     over the exact bases aligned to each copy-A bin.
3. **Synteny (steps 13–14).**
   - Each region's nearest unique flanks (≥ 3 kb, both sides) are mapped to CHM13. A flank anchors when its hit is
     unique (MAPQ ≥ 30, ≥ 95%).
   - Regions whose anchor intervals coincide are one locus. Person-specific insertions get the interval at their
     insertion point.
   - With no anchor, a region falls back to its own sequence hit; this is flagged.
   - The agreement with the old CHM13-sequence match is in `before_after.md` / `results/14_loci_summary.txt`.
     Disagreements are investigated in `results/20_synteny_disagreements.txt`: where they come from (anchoring
     status, length, identity) and whether the two candidate CHM13 copies share a family anyway.
   - Each locus has one representative copy; the representatives form the library.
4. **Cross-genome correspondence (step 15).**
   - Every haplotype's regions are aligned to the library.
   - A segment is linked to the representative segment of its own locus that it overlaps most (≥ 50% of the
     shorter one).
   - This makes the same place in every genome one node in the family graph.
5. **Families (step 20).**
   - Locus-segments are linked when any haplotype has an alignment chunk of ≥ L bp at ≥ I identity between them.
   - Four settings are compared: (I, L) = (90%, 2 kb), (95%, 2 kb), (95%, 5 kb), (98%, 5 kb).
   - Cut nodes splitting a component that holds > 5% of all bases are masked, most balanced split first, while
     each split leaves ≥ 1% on the smaller side. Masked bases are capped at 5%.
   - Families are the connected components after masking. Each family has one ID and one fold in every genome,
     whatever its copy number in each person.
   - Independent units: families that still share sequence at the leakage criterion (≥ 95% over ≥ 1 kb, e.g.
     an allelic copy that landed in another family, or a core-tier pair spanning two families) count as one unit.
     Settings are compared on units, so splitting near-identical sequence into more families earns nothing.
6. **Folds and weights (step 21).** See the sections below.
7. **Leakage (steps 22–24).**
   - Every held-out 2 kb window (both copies of every test bin) is compared with all training sequence.
   - Training sequence for fold k is everything within 1 kb of a segment of another fold's family.
   - It is located on the library: each representative's own segments, plus every genome's segments projected
     onto their representative through same-locus alignments (≥ 95%). An allelic copy that landed in another
     family is therefore still counted as training sequence of its own fold.
   - A window leaks if ≥ 1 kb matches at ≥ 95%.
   - Leaking windows are removed from the test set.
   - Each leak is attributed to its source: `boundary` (the window lies within 1 kb of a contiguous segment of
     another fold, so it overlaps that segment's training windows by construction), other-locus paralogs, and
     same-locus relatives away from boundaries (allelic copies in another family).
   - A setting fails if > 10% of a fold's confident test bins leak (`LEAK_MAX_FRAC`).
     - The level was first set at 2%. That is unreachable for segment-level families at a 2 kb window: 66% of
       segments are shorter than the window, so many test windows sit next to a segment of another fold.
     - The v1 rules applied to v2 data reach ~1.5% only by putting 64% of all duplicated bases (78% of confident
       bins) into one family and one fold.
     - Affinity-aware folds (below) cut leakage about 3×, e.g. 95% / 2 kb from ~15% to ~5% on the first five
       genomes.
   - The setting is pinned to 95% / 2 kb (`CHOSEN_SETTING` in `scripts/dx2.py`); it must still pass the gate.
     - On the first five genomes, 98% / 5 kb had more independent units but about as many with real signal per
       fold (237 vs 217).
     - It split 38% of confident bins across two families (95% / 2 kb: ~10%) and leaked more (9.9% vs 7.8%).
     - 95% matches the leakage rule's identity.
     - With `CHOSEN_SETTING = None`, step 24 picks the passing setting with the most independent units.
   - The same check runs against genome-wide training data: hg38 and CHM13 exclusion intervals per fold, the
     Enformer/Borzoi training windows to drop (Enformer: its train split; Borzoi: all windows, since every
     Borzoi fold trains some replicate), and the unique allelic loci.
   - The genome-wide table of the assemblies (phase D) gets the same check per haplotype, plus the unique allelic
     test loci (see step 11).
8. **Fiber-seq truth (steps 17–19).**
   - Source: homologous_worse stage 3 unchanged. That is FIRE % accessible and CpG 5mC per 128 bp bin from the
     person's own reads aligned to their diploid assembly, with 20 random fiber split-halves.
   - Copy-B truth over exact intervals is recomputed with a memory-light method, checked identical on v1 data.
9. **Noise labels (step 18).** homologous_worse's model, with bootstrap blocks that scale with pair length, so
   short pairs are labelled on a valid scale. Paralogous and allelic pairs are calibrated separately.
10. **Allelic pairs (step 16).** These follow the rules in `results/allelic_puzzle/report.md`.
    - The haplotype-agreement puzzle does not replicate with 22 genomes: same-person and cross-person agreement
      are both 0.53.
    - Copies are matched by direct hap1 → hap2 alignment, never by ID, with ≥ 1 sequence difference.
    - Tier `allele` means ≥ 99.5% identity and ≥ 90% aligned; anything else is `divergent`.
    - `.1` is paternal and `.2` is maternal throughout.
11. **Per-base counts and the genome-wide table (phase D, steps 40–46).**
    - Source: the same FIRE CRAM per person as step 17 (its ETag is checked against step 17's), every contig of each
      haplotype assigned to chr1–22/X, primary alignments, `ft extract`, and the same fiber filters (≥ 10 MSPs,
      mean MSP length ≥ 10 bp; a fiber covers its first to last MSP / nucleosome).
    - Per base: `n` fibers cover it, `k` of them have a FIRE element over it, `n_q20` come from MAPQ ≥ 20 reads,
      and `mc` of `mn` CpG calls are methylated (ML ≥ 128).
    - Check: summed over each bin, the counts reproduce every bin's `A`, `B`, `depthA` and `depthB` exactly
      in the release table (`results/46_count_checks.tsv`; the build fails otherwise, with no exceptions). Against
      the table as built, 24 bins of one locus differed; they are corrected in step 45 (see **Changelog**).
    - CpG counts can be a few calls higher than step 17's in 0.3% of bins. Per base, every call of a kept fiber
      counts; step 17 dropped calls lying outside a fiber's annotated span when that fiber did not reach the region.
    - Genome-wide leakage (step 42): the library and the unique allelic loci are aligned to every haplotype assembly.
      Fold-k exclusion intervals are every 2 kb window with ≥ 1 kb at ≥ 95% to fold-k held-out family sequence or
      to a fold-k allelic locus, plus the haplotype's own fold-k segments and allelic loci ± 1 kb.
    - The allelic test loci are excluded here but not from the hg38/CHM13 lists. This table trains on the same
      people's Fiber-seq targets, while external models (Enformer/Borzoi) never see them. Adding the ~2,000 loci per
      fold to the hg38 list would drop ~10% more of their 196 kb windows for no gain.
    - Tiles (step 44): 2 kb from position 0 of each contig. A tile is excluded from fold k's training if it overlaps
      fold-k exclusion intervals by ≥ 1 kb (bit k of `exclude_train_folds`).
    - Result: 43 haplotypes, 2,665 contigs, 128.1 Gb, 140.7 M reads (118.1 M fibers kept); 62.6 M tiles. Mean
      fiber depth 13.7–57.0 per haplotype (median 17.7; HG002 highest), ≥ 99.2% of bases covered, FIRE 1.2–1.7% of
      fiber-bases. Exclusions: 46–55 Mb per haplotype and fold (family alignments ~35 Mb, allelic ~14 Mb, own
      sequence ~41 Mb, overlapping), so 1.7–1.8% of tiles are excluded from each fold's training.
12. **Corrections (step 45).** Bins listed in `corrections/bins_<release>.tsv` (with the reason) get the side's
    targets from the counts; what the counts cannot rebuild is set missing (see **Changelog**). The step fails if a
    listed bin matches its counts, if an unlisted bin of that person does not, or if a listed bin was confident.

13. **Normal regions (step 47, release 3.0.0).**
    - Clean tile: a 2 kb tile on chr1–22 with no duplicated (`dup_bp`) or unique-allelic (`al_bp`) bases, no gap
      bases, not an acrocentric short arm, no fold's exclusion bit, and fibers present.
    - Region: 56 consecutive clean tiles (114,688 bp = 896 bins of 128 bp, one Enformer output window) on a grid of
      that size from the contig start, with no duplicated, allelic or excluded tile within ± 100 kb (the dataset's
      100 kb rule for allelic loci; a model's input context also stays clear of held-out families).
    - Folds: whole autosomes, placed largest first (CHM13 lengths) into the fold with the fewest bases. A locus is in
      one fold in every person, and normal regions are single-copy, so no region is a copy of another fold's region.
      Fold 0: chr1, 11, 14, 17; 1: chr2, 8, 15, 19, 22; 2: chr3, 9, 10, 18; 3: chr4, 7, 12, 20, 21; 4: chr5, 6, 13, 16.
    - Test sample: 6 regions per haplotype and fold, drawn at random (seed 20261015): 1,290 regions, 1.16 M bins.
      Every eligible region of fold k is test for fold k; the sample keeps evaluation cost bounded and fixed.
    - Per-bin targets from the tracks (`dataset_utils.normal_bins`): `A` = log1p(100 k / n) and `A_m` (≥ 5 CpG
      calls), as the bins tables. A bin is confident with mean fiber depth ≥ 5.
    - No MAPQ rule, unlike the bins: reads on a diploid assembly get MAPQ 0 where the two haplotypes are identical.
      About 45% of LCL single-copy tiles have < 50% of fiber bases from MAPQ ≥ 20 reads (CHM13, haploid: 3%), so the
      bins' rule would keep mostly heterozygous stretches. There, a haplotype's track holds reads of both haplotypes,
      which carry the same sequence. `q20` is returned for anyone who wants to filter.
    - No fiber halves exist in the tracks (they sum over fibers); release 4.0.0 adds them for the test sample
      (build step 14).
    - Result: 183,008 regions (21.0 Gb over 43 haplotypes; 3,971–4,472 per haplotype; 32,057–43,381 per fold);
      test sample 99.0% of bins confident.

14. **Normal split halves and test pairs (steps 48-49, release 4.0.0).**
    - Step 48 re-reads each person's FIRE CRAM (the one steps 17 and 40 used, checked by URL and ETag) over every
      region of the normal test sample, keeps fibers as steps 17 and 40, and sums per 128 bp bin as step 17: covered
      bp, FIRE bp, methylated and all CpG calls, at full depth and per fiber split x quarter (20 splits; halves =
      quarters {0, 1} vs {2, 3}; one generator per region, seed [SEED, region number]). The full-depth sums must
      equal the tracks in every bin (they do, for all 1,290 regions).
    - Step 49 pairs the test regions: within each haplotype and fold, the 6 regions are shuffled (NORMAL_SEED) and
      paired in turn (3 pairs). A pair is compared bin by bin (same offset from each region's start), where both bins
      are confident. It checks that every test region has its halves and writes the release files.
    - Use: `dataset_utils.normal_halves(hap, mod)` gives {region: (20 splits, 2 halves, 896 bins)} on the targets'
      scale; `dataset_utils.replicate_r(h1, h2, w)` is the pseudo-replicate concordance (the standard replicate
      ceiling beside a model's plain r); `dataset_utils.normal_test_pairs()` the pairs.

15. **Modalities (steps 50-54, release 5.0.0).**
    - Step 50 (nucleosomes): re-cuts step 17's slice, keeps fibers exactly as step 17 and reuses its split
      assignment; per bin covered bp and nucleosome bp, at full depth and per split x quarter, for copy A (step 17's
      regions), copy B (exact aligned intervals, as the pair truth) and the normal test regions (step 48's split).
      The recomputed covered and FIRE bp must equal step 17's and step 48's in every bin, split and quarter (they do),
      so the nucleosome halves share FIRE's fibers. Target: log1p(100 x nucleosome bp / covered bp).
      Exception, HG02717: its re-cut slice has 6 more reads than step 17's (step 17's multi-region iterator missed
      long reads starting far upstream of a region; the 2.1.0 correction). The split runs over all fibers, so its
      nucleosome halves use the re-cut's own split, and the check is on full-depth sums (FIRE's covered and FIRE bp
      equal step 17's except in at most 0.1% of bins, those the extra reads cover; the count is in its check table).
    - Step 51 (Kinnex): the HPRCv2 Kinnex files are aligned to the DIPLOID assembly (the contigs of both haplotypes,
      matched by accession; some files relabel all contigs as #1 or #2), and a person's two files hold the same reads
      (checked), so one file per person is used. Primary reads; aligned blocks (no introns); per bin aligned bp of
      all reads and of MAPQ >= 20 reads, full depth and per read split (blake2b of the read name). Target:
      log1p(1e6 x aligned bp / (128 x primary reads)).
    - Step 53 (short reads): ENA FASTQ (md5-checked); fastp; ATAC bowtie2 --very-sensitive -X 2000 (proper pairs,
      primary, duplicates removed) and RNA STAR (no annotation) against the person's diploid assembly; per bin and
      replicate, Tn5 insertion sites (ATAC; +4 / -5 shift) or aligned bp (RNA), all reads and MAPQ >= 20. Targets:
      log1p(1e6 x insertions / library), log1p(1e6 x bp / (128 x library)).
    - Step 54 compiles bins_modalities.v5.0.0.parquet in bins row order (checked by pair_uid and row; nucleosome
      covered bp checked against FIRE's). Split-half modalities get FIRE's columns (A, B, dT, dd, aa, bb, dh1 ... bh2,
      suffix _nuc / _rna); replicate modalities A, B, dT pooled and per replicate (_atac / _srna, _r<k>).
    - Confidence: nuc uses FIRE's flag (same fibers). rna / atac / srna: a bin is confident when, in each copy, the
      signal is zero (a real zero: no expression or insertions) or at least MAPQ_MIN of it comes from MAPQ >= 20
      reads. Normal regions: no MAPQ rule (as FIRE's normal bins; identical haplotype stretches get MAPQ 0).

## Files

| File | Content |
|---|---|
| `bins.v2.1.0.parquet` | one row per homologous bin of every pair (see columns); the current release |
| `pairs.v2.1.0.tsv` | one row per pair: catalog, tiers, noise model (FIRE and CpG), families, folds, weights; the current release |
| `bins.parquet`, `pairs.tsv` | the same as built (2.0.0), kept unchanged for earlier results (see **Changelog**) |
| `regions.tsv` | every region: coordinates, class (PH / SD / AL), locus, synteny status, offsets into `seq.npy` |
| `segments.parquet` | every segment: region, coordinates, locus-segment node, family, fold, masked, partner-set consistency |
| `families.tsv` | every family: fold and the quantities it was balanced on |
| `dup_graph/<person>.links.parquet` | per-haplotype duplication graphs: segment links with best chunk identity at 2 and 5 kb |
| `leakage/` | `genome_{hg38,chm13}_fold<k>.bed` exclusion intervals; `model_windows.tsv` (Enformer train windows and all Borzoi windows with their Borzoi `split`, `drop_folds` bitmask); `al_loci.tsv`; per-setting leakage tables |
| `seq.npy` | uint8 A,C,G,T,N = 0..4: every region with bins ± 2,048 bp, concatenated |
| `metadata.json` | versions, every threshold and parameter, settings compared, leakage per fold, software versions, inputs; `phase_d`: count definitions, checks, sources |
| `dataset_utils.py` | loading, split rules, weights, noise-corrected and family-averaged metrics; counts, per-base windows, genome-wide tiles; normal regions (`load_normal_regions`, `normal_test_sample`, `normal_split`, `normal_bins`, `normal_folds`) |
| `bins_counts.parquet` | per-bin counts of both copies, row for row with the bins tables (columns below) |
| `tracks/<hap>/` | `k.bw`, `n.bw`, `n_q20.bw` (bigWig, per-base integers, zeros included), `cpg.parquet` (contig, pos, mc, mn: bases with CpG calls), `tiles.parquet` (2 kb sums) |
| `genomewide/tiles/<hap>.parquet` | the genome-wide training table: one row per 2 kb tile (columns below) |
| `genomewide/exclusions/<hap>.parquet` | per-fold exclusion intervals on that assembly (hap, contig, start, end, fold), for windows other than the tiles |
| `genomewide/align/` | library and allelic-locus alignments to every assembly (the evidence behind the exclusions) |
| `genomewide/normal/regions/<hap>.parquet` | release 3.0.0: every eligible normal region (region, individual, hap, contig, chrom, start, end, fold) |
| `genomewide/normal/test_sample.tsv` | the fixed normal test sample (6 regions per haplotype and fold) with each region's share of confident bins |
| `genomewide/normal/folds.tsv` | chromosome → fold of the normal regions |
| `genomewide/normal/halves/<hap>.npz` | release 4.0.0: per test region `<region>\|q` (20 splits x 4 quarters x 4 sums x 896 bins, uint16) and `<region>\|full` (4 sums x 896 bins); sums = covered bp, FIRE bp, methylated CpG calls, CpG calls. `<ind>.check.tsv`: per region fibers, reads and the (zero) difference to the tracks |
| `genomewide/normal/test_pairs.tsv` | release 4.0.0: the normal test pairs (region1, region2, individual, hap, fold) |
| `bins_modalities.v5.0.0.parquet` | release 5.0.0: modality columns per bins row (row-aligned to `bins.v2.1.0.parquet`; `pair_uid`, `row` repeated for checking) |
| `modalities/` | release 5.0.0: per modality (`nuc`, `rna`, `atac`, `srna`) per-region raw sums (`<hap>.npz`), copy-B sums (`pairs_<ind>.npz`), normal test regions (`normal_<hap>.npz`), per-person checks / library sizes (`<ind>.check.tsv` / `.info.tsv`) |
| `metadata.v5.0.0.json` | `metadata.v4.0.0.json` plus `dataset_version` 5.0.0 and a `modalities` section (definitions, coverage) |
| `metadata.v4.0.0.json` | `metadata.v3.0.0.json` plus `dataset_version` 4.0.0 and a `normal_halves` section |
| `metadata.v3.0.0.json` | `metadata.json` plus `dataset_version` 3.0.0 and a `normal` section (definition, parameters, fold map, counts) |

## Bins table columns (`bins.v2.1.0.parquet`; `bins.parquet` has the same)

| Column | Meaning |
|---|---|
| `pair_uid`, `individual`, `hap_a`, `hap_b`, `a`, `b` | pair identity (allelic pairs: `hap_a` = `.1`, `hap_b` = `.2`) |
| `kind` | `PHR`, `PHR_SD`, `SD` (paralogous), `AL_dup` (allelic, duplicated locus), `AL_unique` (allelic, unique DNA) |
| `id_tier`, `len_tier`, `allelic_tier` | `core` (≥ 95%) / `older` (90–95%); `short` (< 10 kb aligned) / `long`; `allele` / `divergent` |
| `row`, `a_bin`, `a_start` | bin-map row, copy-A bin within its region, genomic start |
| `b_lo`, `b_hi`, `b_start`, `b_end`, `rc_b` | exact copy-B interval (region and genomic coordinates), opposite strand |
| `identity`, `pair_identity` | local identity of the bin's aligned bases; of the pair |
| `seg_a`, `seg_b`, `family_a`, `family_b`, `fold_a`, `fold_b` | segments, families and folds of the two copies |
| `masked` | either copy is in a masked bridge segment: never train or test |
| `confident` | FIRE halves present in every split and both copies with ≥ 50% of fiber bases from MAPQ ≥ 20 reads |
| `test_leak`, `max_test_train_identity` | the bin's window has a training relative (≥ 95% over ≥ 1 kb); the best such identity |
| `exclude_test`, `exclude_train_folds` | `masked` or `test_leak`; bitmask of folds whose training must not use the bin |
| `family_n_pairs`, `pair_weight`, `bin_weight` | pairs with confident bins in the family; 1 / that; pair weight / the pair's confident bins in the family |
| `label_fire`, `label_meth` | noise-model label: `hard`, `indistinguishable`, `low_signal`, `too_few_bins` |
| `cA`, `cB`, `win_ok` | centres of the bin's two 2 kb windows in `seq.npy`; both windows inside the store |
| `A`, `B`, `dT` | full-depth FIRE (log1p %) of each copy and A − B |
| `dd`, `aa`, `bb` | mean over 20 fiber splits of half1 × half2 of dT, A, B. Halves share no fibers, so `mean(dd)` estimates the TRUE squared difference |
| `dh1`, `dh2`, `ah1`, `ah2`, `bh1`, `bh2` | split-averaged half values |
| `*_m` | the same for CpG methylation |
| `depthA`, `depthB`, `half_ok` | fibers per base; FIRE halves present in every split |
| `q20A`, `q20B`, `q1A`, `q1B` | fraction of fiber bases from MAPQ ≥ 20 / ≥ 1 reads in each copy |
| `mism`, `ins_bp`, `del_bp`, `indel_ev`, `div`, `div_w*`, `nonhom_w*`, `ident_w*` | sequence differences between the copies, and in ± w-bin windows |

## `bins_counts.parquet` columns

| Column | Meaning |
|---|---|
| `pair_uid`, `row` | join keys (the file is also in the bins tables' row order) |
| `kA`, `nA`, `nqA` | copy A, summed over the bin's bases: fibers with a FIRE element, covering fibers, covering fibers from MAPQ ≥ 20 reads (fiber-bases) |
| `mcA`, `mnA` | copy A: methylated and all CpG calls |
| `lenA`, `a_contig`, `a_end` | bases summed (128, less at a region's end); copy A's contig; bin end |
| `kB`, `nB`, `nqB`, `mcB`, `mnB`, `lenB`, `b_contig` | the same for copy B over `[b_start, b_end)` |

Binomial targets: per bin, `kA` out of `nA` (fiber-bases; mean per base = `kA / lenA` of `nA / lenA`), or per base
from `tracks/` (`dataset_utils.Tracks.pair_windows` returns both copies' 2 kb windows, copy B in copy A's
orientation).

## Genome-wide table (`genomewide/tiles/<hap>.parquet`)

| Column | Meaning |
|---|---|
| `individual`, `hap`, `contig`, `chrom`, `start`, `end` | tile on the haplotype assembly (2 kb; a contig's last tile is shorter) |
| `k`, `n`, `n_q20`, `mc`, `mn`, `cov_bp` | the tile's sums of the per-base counts; bases with ≥ 1 fiber |
| `n_bp` | assembly gap (N) bases |
| `dup_bp`, `al_bp` | bases in this haplotype's duplicated regions / unique allelic loci |
| `acro_p` | in the first 20 Mb of an acrocentric chromosome contig (short arm) |
| `exclude_train_folds` | bit k set: the tile holds or nearly copies fold-k held-out sequence; do not train fold k on it |

Sequence comes from the assembly (`genomes/<hap>/genome.2bit`; CHM13: hs1). `dataset_utils.genomewide_train`
gives the tiles usable for one fold.

## Splits (encoded in `dataset_utils.split`)

- **Test of fold k:** `fold_a == fold_b == k`, not `exclude_test`, and (by default) `confident`.
- **Train of fold k:** `fold_a != k` and `fold_b != k`, not `masked`, bit k of `exclude_train_folds` not set,
  `confident`.
- **Bins whose two copies are in different folds:** pairs spanning two families that landed in different folds
  (mostly older-tier pairs). They are not used on either side for those folds.
- **Person-level test (P1):** `split(bins, k, person=p)` tests person p on fold-k families and trains on other
  people's bins from other folds. Neither the person's genome nor the test families are seen in training.
- **Genome-wide training data:** when fold k is held out, drop windows overlapping
  `leakage/genome_<genome>_fold<k>.bed` by ≥ 1 kb. For Enformer/Borzoi, drop the rows of
  `leakage/model_windows.tsv` with bit k of `drop_folds` set.
- **Genome-wide table of the assemblies:** train fold k only on tiles without bit k of `exclude_train_folds`
  (`dataset_utils.genomewide_train`). Other windows on an assembly: drop those overlapping that haplotype's fold-k
  rows of `genomewide/exclusions/` by ≥ 1 kb (`dataset_utils.exclusion_overlap`). The duplicated pairs in
  the bins tables keep their own split rules above; a tile and a bin can cover the same bases, so do not count a
  test bin's bases as training through the tiles of the same fold (the exclusion bits already prevent this).
- **Normal regions (3.0.0):** `normal_split(regions, k)`: test = regions on fold-k autosomes, train = the rest.
  Score fold k's normal regions only with a model whose training excluded fold-k autosomes' normal regions. A model
  trained on other genome-wide windows of an assembly should also drop windows overlapping fold-k normal test regions
  (they are single-copy, so the exclusion bits do not cover them).
- **Unique allelic loci:** each is its own unit with its own fold. A locus within 100 kb of a duplicated locus
  whose family is in fold k, or near-identical to fold-k family sequence, is kept out of fold-k training.

## Folds

- Whole families go to one of 5 folds, in every genome.
- Families are placed largest first.
- A family with affinity to families already placed joins the fold holding most of that affinity, if that fold
  has room: every measure it carries stays within 10% of the mean fold load (`FOLD_BALANCE_TOL`).
  - Affinity = shared segment boundaries, sequence shared at ≥ 95% over ≥ 1 kb, and pairs spanning two families.
- Otherwise the family goes to the fold furthest below target across all measures, weighted by its composition.
- Refinement passes then move families toward their affinity while every fold stays within ±10% on each measure.
- Measures: confident bins; reliable-difference mass; PHR families; families with a `hard` pair; confident bins
  per kind, identity tier and length tier.
- Measures dominated by one family cannot be balanced. The largest family alone holds ~30% of older-tier bins.
- The per-fold table is `leakage/21_folds_<setting>.tsv`.

## Weights

- **Pair weights.** Every family counts equally: `pair_weight` = 1 / (pairs with confident bins in the
  family, over all people).
- **Bin weights.** `bin_weight` = `pair_weight` / (that pair's confident bins in the family), so each family's
  confident bins sum to 1.
- **Use them in both loss and evaluation.** `dataset_utils.weights` renormalizes within a subset, and
  `dataset_utils.family_averaged` reports family-averaged metrics.
- **What to report.** Report family-averaged, noise-corrected metrics (`noise_corrected_r`: r = 1 means all
  reliable variance explained), with the ≥ 95% (`id_tier == "core"`) families as the headline evaluation, and
  short / older tiers separately.

## Caveats

- **Copies of one locus in different people are one family.** Never split by pair, bin or person alone.
- **`hard` depends on sequencing depth** (HG002 has far more). Prefer the continuous split-half targets, and
  compare labels within one genome. Report allelic results with and without HG002.
- **Leakage at 1–2 kb remains possible across families** (homology shorter than the link length), and test
  windows next to a segment of another fold overlap its training windows. The window check removes both from the
  test set (`test_leak`); `max_test_train_identity` shows the distribution. Test windows near family boundaries
  are therefore under-represented in the test set.
- **Repeat-only homology (young L1s)** is excluded from pairs and family links. If a test window still matches
  such sequence in training, the window check flags it.
- **SD calls come from each assembly's own caller output**, so differences in calling between assemblies are
  inherited.
- **Fiber-seq at 128 bp is noisy** (split-half r ≈ 0.15–0.35). Evaluate with the split-half columns.
- **`n_q20` is not `q20A`.** `n_q20` counts FIRE-filtered fibers over their annotated span; `q20A` / `q20B` (and
  `confident`) use whole read alignments. Both measure read placement; `confident` stays the split rule.
- **Per-base counts have no split halves.** The 20 fiber splits exist only at 128 bp (`dd`, `dh1`, ...). Use them
  to estimate noise; use the counts for the loss.

## Changelog

### 6.0.0 (2026-10-20, separate build: `dupli_expand/v6/dataset`)
- **Added: 4 people with matched short-read ATAC-seq and RNA-seq** (PRJNA1130678, 2 libraries each), all ONT
  Fiber-seq LCLs whose FIRE CRAMs are on their own HPRC release-2 assemblies: HG00621, HG00741, HG01952, HG01978
  (`dx2.ONT_PEOPLE`). They also have Kinnex RNA. Short reads now cover 6 people (HG002, HG03516 and these 4); before,
  only 2. A public search (ENA, SRA, MAGE, Geuvadis, ENCODE, IGVF; 2026-10-20) found no short-read ATAC or RNA for the
  other HPRC Fiber-seq people.
- **First ONT Fiber-seq in the dataset.** The other 22 people are PacBio (HG002 deep PacBio). Same FIRE release
  (v0.1), same fiber filters and noise model; platform is a person-level property, so compare within platform where it
  matters.
- **Rebuilt, not appended.** The library, families, folds, leakage, the genome-wide exclusions and the normal test
  sample depend on everyone in the build, so every step ran again for all 26 people in `dupli_expand/v6`. Families,
  folds and normal test regions therefore differ from 5.0.0, and no row index carries over. Per-person inputs that do
  not depend on the others are read from v2, unchanged: covariate tracks, CRAM decoding references, hg38.2bit and
  HG002 / HG03516 short-read BAMs.
- **Step 17 slices without decoding threads.** On the ONT CRAMs, `samtools view -@ N -M -L` (1.21) dropped
  ultra-long reads that start 40-130 kb before a region, so 0.2-0.5% of those people's bins had 1-2 fibers too few
  (e.g. 37,144 vs 37,152 reads on one contig, same BED). Step 46 caught it. Step 17 now slices each contig with no
  `-@`, 8 contigs at a time, and merges them. After the fix, step 46 matches every FIRE target exactly (90,268,850
  bins). The PacBio slices of 2.0.0-5.0.0 already matched exactly, so they are unaffected.
- **Corrections:** `corrections/bins_6.0.0.tsv` starts as 2.1.0's list (the HG02717 step 17 slice); step 45 checks
  that every listed bin still needs it and that no other bin does.
- **dataset_utils.py:** `CURRENT` is 6.0.0 in the v6 folder and 5.0.0 in the v2 folder; `BINS` / `PAIRS` gain 6.0.0.
- **Not added (no usable public data on 2026-10-20):** GM12878 (raw fibers only on hg38), CHM1, WTC-11 (Fiber-seq and
  Kinnex registered but not public; no assembly), H9 (pileups only), and cancer lines (no own assembly; aneuploid).

### 5.0.0 (2026-10-18)
- **Added: nucleosome occupancy, Kinnex long-read RNA, matched short-read ATAC-seq and RNA-seq** (steps 50-54;
  `bins_modalities.v5.0.0.parquet`, `modalities/`; build step 15). Major version: new targets.
- **Correction to the source inventory:** the Kinnex files are aligned to the diploid assembly (both haplotypes),
  not one haplotype, so Kinnex RNA resolves alleles and allelic pairs get an RNA target.
- **Unchanged:** every earlier file. `load_bins()` / `load_pairs()` read the same files as 2.1.0.
- **dataset_utils.py:** `CURRENT` = 5.0.0; `MODALITIES`, `mod_value`, `load_modalities`, `normal_modality` added.
- **Did any earlier analysis depend on this?** No. `~/model_prelim` dev subset v5 adds these modalities (v4 unchanged).

### 4.0.0 (2026-10-16)
- **Added: split halves of the normal test regions** (step 48; `genomewide/normal/halves/`; build step 14). The
  release 3.0.0 normal bins came from tracks that sum over fibers, so they had no pseudo-replicates and no replicate
  ceiling or noise-corrected metric. The fibers are now split exactly as the pairs' (20 splits x 4 quarters).
  Full-depth sums equal the tracks in every bin of all 1,290 test regions.
- **Added: normal test pairs** (step 49; `genomewide/normal/test_pairs.tsv`): two different test regions of one
  haplotype and fold (645 pairs), to score how well a model tells two different single-copy sequences apart.
- **Unchanged:** every bins, pairs, counts, tracks, tile and normal-region file. `load_bins()` / `load_pairs()` read
  the same files as 2.1.0. `metadata.json` and `metadata.v3.0.0.json` are kept as written.
- **dataset_utils.py:** `CURRENT` = 4.0.0; `normal_halves`, `normal_test_pairs`, `replicate_r` added; nothing else
  changed.
- **Did any earlier analysis depend on this?** No: nothing existing changed. `~/model_prelim` dev subset v4 adds the
  halves and pairs of this release (v3 is unchanged).

### 3.0.0 (2026-10-15)
- **Added: normal regions** (step 47; `genomewide/normal/`, `metadata.v3.0.0.json`; build step 13). Ordinary
  single-copy DNA, scored on one copy's level, with whole-autosome folds and a fixed test sample. Major version: it
  adds a test set and a split rule.
- **Unchanged:** every bins, pairs, counts, tracks and tile file. `load_bins()` / `load_pairs()` read the same files
  as 2.1.0 (`BINS["3.0.0"]` = `bins.v2.1.0.parquet`). `metadata.json` is kept as written for 2.1.0.
- **dataset_utils.py:** `CURRENT` = 3.0.0; normal-region loaders and `normal_bins` added; nothing else changed.
- **Did any earlier analysis depend on this?** No: nothing existing changed. `~/model_prelim` dev subset v1 used
  2.1.0; its v3 adds the normal regions of this release.

### 2.1.0 (2026-10-14)
- **Added:** phase D (`bins_counts.parquet`, `tracks/`, `genomewide/`).
- **Corrected: 24 bins of one allelic pair** (`HG02717|AL00688|AL00688|allelic`, copy A rows 14–37, HG02717.1
  contig JAHAOS020000003.1 at 69,355,985–69,359,057; table rows 57,281,668–57,281,691).
  - Cause: step 17's read slice of this region (homologous_worse stage 3 step 1, `samtools view -M -L` over
    HTTPS) lacked 4 primary reads (MAPQ 38–52) that start 6–13 kb upstream and cover the whole locus; they pass the
    fiber filters. Only 1–2 low-MAPQ reads starting inside the locus were present. The per-contig read of step 40
    has them. No other bin of any person differs.
  - Changed (copy A): `depthA` 0.55–2.0 → 4.55–6.0 (+4 fibers); `A` at 9 bins (e.g. 4.48 → 3.42, 0 → 3.04);
    `A_m` at 13 bins (12 from missing to ~4.5–4.6: enough CpG calls now); `dT`, `dT_m` recomputed. Old and new values per bin:
    `results/45_corrections.tsv`.
  - Set missing (cannot be rebuilt from counts): copy A split-half columns (`dd`, `aa`, `dh1`, `dh2`, `ah1`, `ah2`,
    and `_m`), `q20A`, `q1A`; the pair's `label_fire`, `label_meth` and noise statistics (in `pairs.v2.1.0.tsv`).
  - Unchanged: `half_ok`, `confident` (already False: the old slice gave no split halves and `q20A` = 0), so
    `bin_weight` stays 0, and no fold, family, weight or leakage result changes.
- **Did any earlier analysis use these bins?** No.
  - They were never confident and have `bin_weight` 0. Steps 21 (folds), 22–24 (leakage, setting choice), 31
    (report) and `dataset_utils.split` use confident bins only.
  - Noise labels: the pair contributed to HG02717's null; without its null values every length-band threshold is
    the same and no pair's label changes.
  - `~/model_test` (signal check) read the v1 dataset, not this one, and kept confident bins only.

## Storage note
- The per-person Fiber-seq read slices (`fiberseq/<person>/slice.bam`, `.bai`) and `ft extract` tables
  (`extract.tsv.gz`), about 560 GB in total, were deleted on 2026-10-14 after the build finished. The dataset does
  not need them. Step 17 regenerates them if its `truth/` outputs are removed. Each person's `slice_info.tsv`,
  `regions.bed` and decoding reference are kept.
- Phase D reads each CRAM by region over HTTPS and keeps only the counts (~0.75 GB per person); no reads are stored.
- `bins.parquet` and `bins.v2.1.0.parquet` are both kept (3.9 GB each). Phase D data: tracks 19 GB, genome-wide
  table and alignments 1.2 GB, counts 2.1 GB.
- v1 was deleted on 2026-10-14. Its before/after numbers and data card are in `results/v1_archive/`.
