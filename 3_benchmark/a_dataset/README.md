# Dataset 6.0.0: every duplicated copy pair of 26 genomes, bin by bin

The benchmark behind the talk's benchmark slides starts here. This folder builds **dataset 6.0.0**.

- **Unit.** One 128 bp bin of copy A, paired with the exact bases of copy B that align to it, in a person's own
  assembly. Both copies carry the Fiber-seq signal measured in that person (FIRE % accessible, CpG 5mC) and their
  sequence.
- **Pair classes.** `PHR` (two PHRs), `SD` (two segmental duplications), `PHR_SD` (one of each), and allelic pairs:
  the two haplotypes of one person in duplicated regions (`AL_dup`) and in unique DNA (`AL_unique`).
- **PHR coordinates** come only from the PHR repository's table (`paths.PHR_TABLE`).
- **Families.** Regions are cut into segments wherever their set of partners changes. Two segments are linked when
  they align over >= 2 kb at >= 95% identity (setting `id95_2kb`); connected segments form a family, the same in
  every genome.
- **Five folds.** Whole families go to one fold. A leakage check then looks at every test bin's 2 kb window and
  removes it from the test set if it matches training sequence at >= 95% identity over >= 1 kb.
- **Pseudo-replicates.** Every person's fibers are split at random into halves, 20 times, for split-half
  reliability.
- **Normal regions.** Ordinary single-copy DNA (114,688 bp regions, folds by whole autosome) with the same targets
  and split halves, as the reference point for duplicated DNA.
- **More assays.** Fiber-seq nucleosome occupancy, Kinnex long-read RNA (24 people), matched short-read ATAC and RNA
  (6 people).

`DATASET.md` is the dataset's own data card (every column, every release, every check). Steps 30, 46, 47, 49 and 54
copy it into the release as `README.md`, together with `scripts/dataset_utils.py` (the loader).

## Status

- **What is kept.** After the rotation only the finished release stayed on the NAS:
  - the release folder `paths.DS`: `bins.v6.0.0.parquet`, `bins_counts.parquet`, `bins_modalities.v6.0.0.parquet`,
    `dataset_utils.py`, `families.tsv`, `leakage/`, `metadata.v6.0.0.json`, `pairs.v6.0.0.tsv`, `regions.tsv`,
    `segments.parquet`, `README.md`;
  - `paths.DX/library`, `paths.DX/tracks/<hap>/{k,n}.bw`, `paths.DX/genomewide/normal`,
    `paths.DX/modalities/rna/*.info.tsv`;
  - the assemblies in `paths.GENOMES`.
- **What is gone.** Every other intermediate was deleted. A re-run regenerates them from public data.
- **Not re-run.** The code here was consolidated from two projects (`dupli_expand`, the build, and
  `homologous_worse`, the earlier benchmark whose modules it reuses) and was not run again afterwards. It was checked
  statically only: every script compiles, every module imports, every path resolves under `paths.DATA`.
- **Not identical to the code as run.** The run that made the release read some inputs from two earlier builds.
  Here the same code makes them inside this build. See "What differs from the code as run".

## Run

```bash
bash run.sh [P=6] [FROM=all | C | D | halves | mods | short | release]   # P = people at a time
bash run.sh 6 inputs                                                     # inputs of a build from nothing; then stops
```

- `run.sh` follows the order of the original driver (`run_v6.sh`, with the `run_all.sh` it called merged in).
- The per-phase runners next to it are the originals with their paths fixed; `run.sh` calls them.
- Per-person stages are resumable: a finished person is skipped (locks in `logs/locks/`).
- Logs go to `logs/` (not in git), small result tables to `results/tables/dataset/`.
- Conda environments (`envs/*.yml`, expected in `~/miniforge3`): `dx2` (every step unless noted), `hw_fiber`
  (step 17a; its `ft` is also called by steps 40, 48, 50), `hw_core` (inputs), `dx_dl` (aria2 for steps 51 and 53),
  `dx_shortread` (aligners of step 53).

## Folder

| Path | What |
|---|---|
| `run.sh`, `build_env.sh` | the runner; the paths every runner needs (from `scripts/dx2.py`) |
| `run_phaseA.sh` ... `run_v5_shortread.sh`, `run_queue.sh` | per-phase runners called by `run.sh` |
| `scripts/dx2.py` | every path and parameter of the build; paths come from the repository's `paths.py` |
| `scripts/<step>_*.py` | the steps (table below); numbers and names as in the data card and the metadata |
| `scripts/fastaln.py`, `pairtruth.py`, `v2io.py`, `dataset_utils.py` | CIGAR utilities, copy-B sums, loaders, the release's loader |
| `scripts/hw/` | the `homologous_worse` modules the steps import (`dx2.use_hw()` puts them on the import path) |
| `scripts/dp/02_seqdiff.py` | the two sequence-difference functions of `dupli_pred` that step 19 uses |
| `corrections/bins_6.0.0.tsv` | the bins step 45 corrects (one read slice that missed four reads) |
| `DATASET.md` | the data card |

## Where the data are

Everything is under `paths.DX` (the build root), in the folders the scripts name: `regions/`, `selfaln/`,
`synteny/`, `library/`, `allelic/`, `covariates/`, `truthregions/`, `fiberseq/`, `truth/`, `bins/`, `noise/`,
`families/`, `leakage/`, `dataset/` (the release), `tracks/`, `genomewide/`, `counts/`, `modalities/`,
`shortread/`.

| Old location | Here |
|---|---|
| the build's data root (`dupli_expand/v6`) | `paths.DX` |
| `homologous_worse`'s own data root (stage 1 downloads: CRAM indexes, CHM13 CRAM, hg38 masks; CHM13 genmap mask) | `paths.DX/hw` (`dx2.HW_DATA`) |
| assemblies (`homologous_worse/genomes`) | `paths.GENOMES` (`paths.DX/genomes` links to it) |
| public reference data (`public_data`) | `paths.PUBLIC` |
| PHR repository tables (`phrs/data/<file>`) | `paths.PHRS/<file>` |
| scratch | `paths.TMP` |
| result tables (`results_v6/`), `homologous_worse` stage 1 tables | `results/tables/dataset/`, `results/tables/dataset/inventory/` |

## Steps

Order as run. "pp" = once per person, several people at a time.

| Step | Script | Env | What it does | Main inputs -> outputs (under `paths.DX`) |
|---|---|---|---|---|
| 10 | `10_setup.py` | dx2 | folders; links to assemblies, CRAM indexes, CHM13 CRAM | `hw/fiberseq` -> `fiberseq/<ind>/` |
| 10b | `10_covariates.py` | dx2 | 100 bp covariate tracks (GC, N, repeats, genes, SDs) per haplotype | assemblies, annotation -> `covariates/<hap>/` |
| 11 | `11_blocks.py` (pp) | dx2 | duplicated regions: SD blocks from the assembly's own SD calls, and its PHRs | SD calls, PHR table -> `regions/<ind>/regions.tsv` |
| 12 | `12_selfaln.py` (pp) | dx2 | self alignment (minimap2), segments, segment links, paralogous pairs, bin maps | regions -> `selfaln/`, `regions/<ind>/{segments,links,pairs,binmaps}` |
| 13 | `13_synteny.py` (pp) | dx2 | each region's place on CHM13 from its unique flanks | regions, CHM13 index -> `synteny/<ind>.tsv` |
| 14 | `14_loci.py` | dx2 | loci across genomes; one representative sequence per locus (the library) | synteny -> `synteny/loci.tsv`, `library/` |
| 16 | `16_allelic.py --select` | dx2 | 10,000 unique-DNA loci on CHM13 for allelic pairs | CHM13 SDs, mappability mask, FIRE peaks -> `allelic/loci_unique.tsv` |
| 23 | `23_genomewide.py --map` | dx2 | library aligned to hg38 and CHM13; allelic loci aligned to the library | library -> `leakage/genomewide/` |
| 15 | `15_libmap.py` (pp) | dx2 | every region aligned to the library; the same place in every genome becomes one node | regions, library -> `library/<hap>.*` |
| 16 | `16_allelic.py` (pp) | dx2 | allelic pairs by direct hap1 -> hap2 alignment (unique loci and duplicated regions) | chains to CHM13 -> `allelic/<ind>.*` |
| 17a | `17_fiber.py a` (pp) | hw_fiber | Fiber-seq read slice of every region, `ft extract`, per-bin truth and fiber splits | FIRE CRAM (HTTPS) -> `fiberseq/<ind>/`, `truth/<hap>/` |
| 17b | `17_fiber.py b` (pp) | dx2 | copy B's truth over the exact bases aligned to each copy-A bin; read placement (MAPQ) | slices, bin maps -> `truth/pairs/`, `bins/mapq/` |
| 18 | `18_noise.py` (pp) | dx2 | noise model per pair: split-half reliabilities, hard / indistinguishable / low-signal labels | truth -> `noise/<ind>/` |
| 19 | `19_bins.py` (pp) | dx2 | the per-bin table of one person (truth, halves, sequence differences, segments) | everything above -> `bins/<ind>.parquet` |
| 20 | `20_graph.py` | dx2 | family graph per linking setting; bridge nodes masked | links -> `families/<setting>/` |
| 20 | `20_v1def.py` | dx2 | the first dataset's family rule as a fifth setting, `v1def` (comparison only, never chosen) | regions, pairs -> `families/v1def/` |
| 21 | `21_folds.py` | dx2 | five folds of whole families, balanced on several measures; weights | families, bins -> `families/<setting>/`, `21_folds_<setting>.tsv` |
| 22 | `22_leakage.py` (`--bits`, then pp) | dx2 | leakage check of every test bin's 2 kb window against training sequence | library alignments -> `leakage/<setting>/` |
| 23 | `23_genomewide.py <settings>` | dx2 | per-fold exclusion intervals on hg38 / CHM13; Enformer and Borzoi training windows to drop | `leakage/genomewide/`, model windows -> `leakage/<setting>/` |
| 24 | `24_select.py` | dx2 | leakage gate (fails if a fold leaks > 10%) and choice of setting (`id95_2kb`, pinned) | -> `families/chosen.txt`, `24_*.tsv` |
| 30 | `30_compile.py` | dx2 | compiles the dataset for the chosen setting | -> `dataset/` (`bins.parquet`, `pairs.tsv`, `regions.tsv`, ...) |
| 40 | `40_tracks.py` (pp) | dx2 | per-base Fiber-seq counts of whole haplotypes | FIRE CRAM (HTTPS) -> `tracks/<hap>/` |
| 41 | `41_hapmap.py` (pp) | dx2 | library and allelic loci aligned to each whole assembly | -> `genomewide/align/` |
| 42 | `42_exclusions.py` (pp) | dx2 | per-fold exclusion intervals on each assembly | -> `genomewide/exclusions/` |
| 43 | `43_pair_counts.py` (pp) | dx2 | counts of every pair bin from the tracks, checked against step 17's targets | tracks, bins -> `counts/<ind>.*` |
| 44 | `44_gw_table.py` | dx2 | genome-wide 2 kb tile table with counts and leakage bits | -> `genomewide/tiles/` |
| 45 | `45_correct_bins.py` | dx2 | the corrected bins table (`corrections/bins_6.0.0.tsv`) | -> `dataset/bins.v6.0.0.parquet`, `pairs.v6.0.0.tsv` |
| 46 | `46_finish.py` | dx2 | counts into the dataset; fails unless every FIRE target is reproduced from the counts | -> `dataset/bins_counts.parquet` |
| 47 | `47_normal.py` | dx2 | normal single-copy regions, chromosome folds, fixed test sample | tiles -> `genomewide/normal/` |
| 48 | `48_normal_halves.py` (pp) | dx2 | fiber split halves of the normal test regions | FIRE CRAM (HTTPS) -> `genomewide/normal/halves/` |
| 49 | `49_release4.py` | dx2 | normal test pairs, completeness check | -> `genomewide/normal/test_pairs.tsv` |
| 50 | `50_nucleosomes.py` (pp) | dx2 | nucleosome occupancy from the same fibers and splits | FIRE CRAM (HTTPS) -> `modalities/nuc/` |
| 51 | `51_kinnex.py` (pp) | dx2 (+ dx_dl) | Kinnex long-read RNA per bin, read pseudo-replicates | Kinnex file (download) -> `modalities/rna/` |
| 53 | `53_shortread.py` | dx2 + dx_shortread (+ dx_dl) | matched short-read ATAC and RNA: download, index, align, count | ENA / SRA runs -> `shortread/`, `modalities/{atac,srna}/` |
| 54 | `54_release5.py` | dx2 | the new assays in bins row order, checks, release files | -> `dataset/bins_modalities.v6.0.0.parquet`, `metadata.v6.0.0.json` |

Helper modules from `homologous_worse` (`scripts/hw/`): `common/` (paths, genome registry, truth readers),
`02_regions/` (covariate tracks, PHR table reader, mappability), `03_truth/` (read slices, per-bin truth),
`05_noise/` (noise statistics), `01_inventory/` (the downloads).

## Public data read over the network

| Step | What | From |
|---|---|---|
| inputs (`hw/01_inventory/03_acquire.py`) | assemblies, SD calls, RepeatMasker, chromAlias, chains, genes per haplotype | HPRC release 2, `s3-us-west-2.amazonaws.com/human-pangenomics` (index tables pinned to one commit, `inventory/hprc_tables/`) |
| inputs | CHM13 per-fiber FIRE CRAM (7.8 GB, downloaded), CRAM indexes of every person | Stergachis lab, `s3.kopah.uw.edu/stergachis` (`public/FIRE/broadly-consented/CHM13_DSA`, `public/HPRCv2/FIRE-bams`) |
| 17a, 40, 48, 50 | each person's per-fiber FIRE CRAM, read by region over HTTPS with the local index (never downloaded whole) | `s3.kopah.uw.edu/stergachis/public/HPRCv2/FIRE-bams/<sample>.dsa.cram` |
| 51 | one Kinnex aligned CRAM / BAM per person (downloaded with aria2, read, deleted) | `s3.kopah.uw.edu/stergachis/public/HPRCv2/kinnex_aligned_crams` |
| 53 | short-read FASTQ of PRJNA1130678 (five LCLs), PRJNA200694 and SRP293279 (HG002) | ENA; when missing, the run from NCBI SRA on S3 (`sra-pub-run-odp`) |

- The Fiber-seq and Kinnex bucket is public but has no license file and looked pre-publication: cite the
  Stergachis lab release and confirm with them before publishing.
- `inventory/manifest.tsv` lists every source with accession, date and permission.
- `inventory/downloads.2026-10-06.tsv` has URL, size, ETag and md5 of every file downloaded then.

## Rough runtimes

From the log of the run that made the release (2026-10-20 to 22, 26 people, `P=6`, one node):

| Stage | Wall time |
|---|---|
| phase A (11-13) | 2 h 15 min |
| 14, 16 `--select`, 23 `--map`, then phase B (15-19) | 8 h 20 min |
| phase C (20-30) | 1 h 50 min |
| phase D per person (40-43, two people at a time) | 6 h |
| 44-47 | 20 min |
| 48-49 | not recorded (the logged run resumed finished people) |
| 50 nucleosomes (three people at a time) | 10 h 30 min |
| 51 Kinnex | 3 h 30 min |
| 53 short reads, the four ONT people only | 2 h (HG002 and HG03516 reused earlier BAMs then; here they are aligned too) |
| 54 | 2 h 20 min |

## Before a re-run

Check these first. The first three are files a build from nothing needs and this repository cannot make.

1. **CHM13 RepeatMasker track.** `paths.PUBLIC/annotation/chm13v2.0_rmsk.bb` (UCSC hs1) is read for CHM13's
   covariates and by step 16 `--select`. It is not among the public files kept.
2. **HG002 base files.** `genome.2bit`, `chrom.sizes`, `chromAlias.txt` and `source.tsv` of hg002v1.1 in
   `paths.GENOMES/HG002.{1,2}` were made by an earlier project from the HPRC PanSN FASTA (md5 in `source.tsv`). They
   are kept; nothing here rebuilds them.
3. **`inventory/kinnex_files.tsv`.** The bucket listing of the Kinnex files was made by hand on 2026-10-06; no
   script writes it.
4. **Downloads cover six people as the tables stand.** `03_acquire.py` fetches only genomes marked `include` in
   `inventory/genome_selection.tsv`. That table marks the six original people only: the run scope was cut to six on
   2026-10-06, after all assemblies had been downloaded. To fetch the files of the other 20 people again
   (`genome.fa.gz`, `rmsk.bed`, `genes.gff3.gz`, CRAM indexes), set `include` to True for them first.
5. **`bash run.sh 6 inputs`** then makes: the downloads; the CHM13 unique-mappability mask (genmap, k = 100 and 36)
   in `paths.DX/hw/mappability/CHM13`; the CHM13 minimap2 index in `paths.TMP/chm13_index`. The mask the release was
   built with came from an earlier project, made with the same method and k; `hw/02_regions/01_mappability.sh` is
   that method.
6. **Inventory steps 1 and 2 are not run.** `01_fire_samples.py` and `02_manifest.py` read live bucket listings and
   would overwrite the 2026-10-06 tables; they are kept for the record.
7. **Conda location.** `ft` and `aria2c` are called by path from `~/miniforge3/envs/{hw_fiber,dx_dl}/bin`.

## What differs from the code as run

The release was built with `DX_BUILD=v6`. The same scripts had built releases 2.0.0-5.0.0 for 22 people with
`DX_BUILD=v2`. This repository keeps the 6.0.0 build only.

- **Paths and imports.** Every path goes through `paths.py`. The `homologous_worse` path module is `hw_paths.py`
  here, so that it does not clash with the repository's `paths.py`.
- **One build.** `dx2.py` has no build switch: versions are `6.0.0`, people are the 26.
- **Inputs that came from earlier builds are made here.** As run, 6.0.0 linked, read-only, things that do not depend
  on who else is in the build:
  - covariate tracks: the six original people's from `homologous_worse`, the 16 newer people's from the 22-person
    build. Now `10_covariates.py` computes every haplotype's (same code; as run, only the four ONT people's).
  - CRAM decoding references (`dsa.fa*`): now built by step 17a when missing (same code).
  - HG002 and HG03516 short-read BAMs: now `53_shortread.py` downloads and aligns them like the other four people
    (same code; its `reused()` shortcut is removed).
  - `hg38.2bit`: step 23 `--map` converted it to FASTA and indexed that. The FASTA it wrote is the one kept
    (`paths.HG38_FA`, 455 sequences, same names and lengths as the 2bit), so the step now indexes it directly.
- **Two reports left out.** `20_synteny_check.py` and `31_report.py` ran in phase C. Both compare against the first,
  deleted dataset and feed no later step. The release's `dataset_summary.txt` was written by `31_report.py`; its
  numbers are in `results/tables/dataset/30_dataset_summary.txt`.
- **`20_v1def.py` is kept.** Steps 21-24 and 30 read its `v1def` setting, so the build does not run without it.
- **`hw/01_inventory/03_acquire.py`.** The step that linked HG002's base files from an earlier project is removed
  (item 2 above).
- **`dp/02_seqdiff.py`.** Only the two functions step 19 calls, copied unchanged.
- **`run.sh`.** It has an `inputs` stage that the original driver did not have (the inputs were on disk).

Also left out: `puzzle_0*.py` (exploration before the build), `run_v5_kinnex.sh` (step 51 alone; `run_v5_fiber_rna.sh`
runs it), the `homologous_worse` stages the build never imported.

## Result tables kept (`results/tables/dataset/`)

Copied from the run that made the release; a re-run writes the same names there.

| File | What |
|---|---|
| `20_graph_id95_2kb.txt` | family graph of the chosen setting: 1,728,801 segments, 83,328 families, largest 3.0% of bases, nothing masked |
| `21_folds_id95_2kb.tsv` | per fold: families, independent units, confident bins by pair kind and tier |
| `23_genomewide_id95_2kb.tsv` | hg38 / CHM13 exclusion intervals and model training windows to drop, per fold |
| `24_leakage_by_setting.tsv`, `24_settings.tsv` | leakage per setting and fold; the settings compared and the one chosen |
| `30_dataset_summary.txt` | people, pairs, bins, confident bins, leaking test bins; counts by pair kind |
| `46_count_checks.tsv` | the check that every FIRE target is reproduced from the per-base counts |
| `inventory/` | `homologous_worse` stage 1 tables read by the build (`genome_selection.tsv`, `kinnex_files.tsv`, `fire_samples.tsv`), its records (`fire_files.tsv`, `manifest.tsv`, `downloads.2026-10-06.tsv`), and the HPRC index tables the downloads read (`hprc_tables/`) |

Old absolute paths in `manifest.tsv` (3 cells) and `downloads.2026-10-06.tsv` (the `path` column) were made relative
to the old data roots; nothing else in the tables was changed.
