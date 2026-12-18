"""Stage 1, step 2: dataset manifest and genome selection.

Writes, from the verified listings of step 1 and the HPRC release-2 index tables:
  results/manifest.tsv          one row per dataset (or per-sample file set): source, accession,
                                date, checksum (S3 ETag or md5), genotype match, permission,
                                status USE / USE-SECONDARY / SKIP with the reason
  results/genome_selection.tsv  every genome considered, its tier and inclusion decision

Checksums of files actually downloaded are added by step 3 (results/downloads.tsv, md5).
("results/" = hw_paths.INVENTORY, the repository's results/tables/dataset/inventory. The tables kept there are those of
2026-10-06; this script and 01_fire_samples.py read live listings and are kept for the record, not run by run.sh.)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import hw_paths as C  # noqa: E402

RES = C.INVENTORY
T = C.HPRC_TABLE_DIR
H = C.HPRC_S3_HTTPS
K = C.FIRE_BUCKET
TODAY = "2026-10-06"
PERM_HPRC = ("HPRC/1000 Genomes open-access consent; HPRC data released without access "
             "restriction (AWS Open Data, s3://human-pangenomics)")
PERM_FIRE = ("public S3 bucket of the Stergachis lab (no license file); HPRC samples are "
             "open-access consented; HPRCv2 FIRE release appears pre-publication: cite and "
             "confirm with the Stergachis lab before publishing")
PERM_BROAD = "Stergachis lab 'broadly-consented' public FIRE release (Vollger et al. 2025)"
PERM_SRA = "public SRA/ENA open-access runs"

# Tier N inclusion order (PROTOCOL.md section 3)
LCL5 = ["HG00621", "HG00741", "HG01952", "HG01978", "HG03516"]
# Run scope (user, 2026-10-06): 6 people for now - CHM13, HG002 and four tier-N people (three
# PacBio-FIRE individuals plus HG03516, PacBio and one of the five LCLs with matched short reads).
# Everyone else stays listed with include = False ("deferred") and can be added later.
RUN_NOW = {"CHM13", "HG002", "HG01123", "HG01258", "HG01358", "HG03516"}
BORROWED = ["NA19185.1", "HG03516.1", "HG01109.2", "HG01081.1", "HG00423.2", "HG00658.2",
            "NA20799.2", "HG00320.2", "NA21110.2", "HG04228.2"]


def rows_static():
    r = []

    def add(**k):
        r.append(k)

    # ---- genomes
    add(dataset="CHM13 assembly (T2T-CHM13v2.0, hs1)", modality="genome", genome="CHM13",
        source="https://hgdownload.soe.ucsc.edu/goldenPath/hs1/bigZips/hs1.2bit", accession="GCA_009914755.4",
        date="2022", checksum="local copy: public_data/genome (prior manifest)", genotype_match="n/a",
        permission="public", status="USE", reuse="REUSE prior download (public_data/genome/hs1.2bit)", note="haploid: paralogous pairs only")
    add(dataset="HG002 assembly hg002v1.1 (pat, mat; PanSN)", modality="genome", genome="HG002",
        source=f"{H}/working/HPRC_PLUS/HG002/assemblies/Q100/pansn/hg002v1.1.{{pat,mat}}.PanSN.fa.gz",
        accession="hg002v1.1", date="2024", checksum="md5 pat 6c1e01bd72fa38186b0db46d20595f66 (prior source.tsv); mat in prior source.tsv",
        genotype_match="n/a", permission=PERM_HPRC, status="USE",
        reuse="REUSE prior derived_genomes/HG002.{1,2} (md5-checked by prior stage 6)", note="both haplotypes; FIRE contigs match exactly (chrM absent from FIRE)")
    # ---- truth: CHM13
    add(dataset="CHM13 Fiber-seq FIRE % accessible (T2T browser)", modality="accessibility_longread", genome="CHM13",
        source=f"{H}/T2T/CHM13/browser/bbi/all.percent.accessible.bw", accession="-", date="2024-03-14",
        checksum="local: public_data/fiberseq_chm13", genotype_match="exact (CHM13 cells, hs1)", permission="public T2T",
        status="USE", reuse="REUSE (prior primary truth); compared against per-fiber recomputation", note="")
    add(dataset="CHM13 Fiber-seq per-fiber FIRE CRAM, CHM13_DSA (broadly-consented v0.1)", modality="accessibility_longread_perfiber", genome="CHM13",
        source=f"{K}/public/FIRE/broadly-consented/CHM13_DSA/CHM13_DSA-fire-v0.1-filtered.cram", accession="-", date="2025",
        checksum="md5 in downloads.tsv", genotype_match="exact (aligned to T2Tv2.0_maskedY = hs1 lengths)", permission=PERM_BROAD,
        status="USE", reuse="NEW", note="enables a CHM13 split-half noise model (prior benchmark lacked it)")
    add(dataset="CHM13 Fiber-seq per-fiber FIRE CRAM, 'CHM13' folder (broadly-consented v0.1)", modality="accessibility_longread_perfiber", genome="CHM13",
        source=f"{K}/public/FIRE/broadly-consented/CHM13/CHM13-fire-v0.1-filtered.cram", accession="-", date="2025",
        checksum="-", genotype_match="NO: aligned to hg38 (hg38.analysisSet), not CHM13", permission=PERM_BROAD,
        status="SKIP", reuse="-", note="downloaded by mistake on 2026-10-06 before the header check; replaced by CHM13_DSA")
    add(dataset="CHM13 nanopore CpG methylation (guppy3.6/nanopolish)", modality="methylation_longread", genome="CHM13",
        source=f"{H}/T2T/CHM13/assemblies/annotation/regulation/chm13v2.0_CHM13_CpG_ont_guppy3.6.0_nanopolish0.13.2.bw",
        accession="-", date="2022-12-21", checksum="ETag 0adbeca921bcc8e3074c4635c29a857e-22", genotype_match="exact",
        permission="public T2T", status="USE", reuse="NEW", note="aggregate only: no per-read data -> no split-half; secondary")
    add(dataset="CHM13 RNA-seq / PRO-seq (default, k100)", modality="rna_shortread", genome="CHM13",
        source="https://hgdownload.soe.ucsc.edu/gbdb/hs1/{rnaseq,proseq}/", accession="T2T", date="2022",
        checksum="local: public_data/{rnaseq,proseq}_chm13", genotype_match="exact", permission="public",
        status="USE-SECONDARY", reuse="REUSE prior download",
        note="short reads: only unique (k100) tracks usable, and only at copy-informative bins; per-read BAMs not available -> informative-bin restriction via k100 unique mappability")
    # ---- truth: HG002
    add(dataset="HG002 HPRCv2 FIRE (deep) tracks + per-fiber dsa.cram", modality="accessibility_longread", genome="HG002",
        source=f"{K}/public/HPRCv2/FIRE-tracks/HG002/ ; {K}/public/HPRCv2/FIRE-bams/HG002.dsa.cram", accession="-",
        date="2025-10-31", checksum="ETags in fire_files.tsv", genotype_match="exact (hg002v1.1)", permission=PERM_FIRE,
        status="USE", reuse="NEW (same pipeline as tier N)", note="primary HG002 truth here, so HG002 is processed like every tier-N genome")
    add(dataset="HG002 Q100 FIRE Aug2024 (tracks + fiber decorators)", modality="accessibility_longread", genome="HG002",
        source=f"{H}/T2T/HG002/assemblies/annotation/Fiberseq/v1.1/Aug2024/", accession="-", date="2024-08",
        checksum="ETag-checked by prior 7_hg002/01,17", genotype_match="exact", permission=PERM_HPRC,
        status="USE-SECONDARY", reuse="REUSE prior derived_hg002/fiberseq (for reproducing prior numbers)", note="")
    add(dataset="HG002 HPRCv2 FIRE shallow (PS01015)", modality="accessibility_longread", genome="HG002",
        source=f"{K}/public/HPRCv2/FIRE-tracks/HG002_PS01015_PacBio/", accession="-", date="2025-10-31",
        checksum="ETags in fire_files.tsv", genotype_match="exact", permission=PERM_FIRE, status="SKIP",
        reuse="-", note="superseded by the deep HG002 run (is_primary_sample rule: deep HG002 > shallow)")
    add(dataset="HG002 ONT 5mC (Guppy6.3.8, winnowmap+modkit) on hg002v1.1", modality="methylation_longread", genome="HG002",
        source=f"{H}/T2T/HG002/assemblies/annotation/methylation/HG002v1.1.ONT_Guppy6.3.8_5mC.winnowmap_modkit_5mC_CpG_v1.0.bw",
        accession="-", date="2024-10-30", checksum="ETag 1745f72a60ffcf4fc24de925eb0f0640-79", genotype_match="exact",
        permission=PERM_HPRC, status="USE-SECONDARY", reuse="NEW", note="aggregate; primary methylation = per-read 5mC on the Fiber-seq reads")
    add(dataset="HG002 nanopore scNanoSeq-CUT&Tag, 7 targets", modality="binding_longread", genome="HG002",
        source="SRA SRP473783 / PRJNA1042935", accession="SRP473783", date="2023-11",
        checksum="vdb-validated by prior 7_hg002/08", genotype_match="exact (HG002 cell line; chrY check)",
        permission=PERM_SRA, status="USE-SECONDARY", reuse="REUSE prior alignments derived_hg002/cuttag (minimap2 to hg002v1.1) after check of per-read hap info",
        note="sparse: per-target signal floor required")
    add(dataset="HG002 RNA-seq GM24385 (SRP293279, 3 libs)", modality="rna_shortread", genome="HG002",
        source="SRA SRR13086640-42", accession="SRP293279", date="2020", checksum="vdb-validated (prior)",
        genotype_match="exact", permission=PERM_SRA, status="USE-SECONDARY",
        reuse="REUSE prior STAR BAMs (derived_hg002/rnaseq) for informative-bin tracks", note="only at copy/allele-informative bins")
    add(dataset="HG002 GIAB OMNI-ATAC / ATAC-seq (NovaSeq)", modality="accessibility_shortread", genome="HG002",
        source="ENA PRJNA200694 (library_strategy ATAC-seq, sample HG002/NA24385)", accession="PRJNA200694", date="see ENA",
        checksum="ENA md5 at download", genotype_match="exact", permission=PERM_SRA, status="USE-SECONDARY",
        reuse="NEW", note="only at allele/copy-informative bins")
    add(dataset="HG002 nanoNOMe", modality="accessibility_methylation_longread", genome="HG002",
        source=f"{H}/T2T/CHM13/assemblies/annotation/regulation/chm13v1.1_hg002XYv2.7_hg002_CpG_ont_nanoNOME.bw",
        accession="-", date="2023-07", checksum="-", genotype_match="NO: on chm13v1.1+hg002XY, not hg002v1.1",
        permission="public", status="SKIP", reuse="-",
        note="no release on HG002's own assembly; per-read data would need realignment of raw nanoNOMe reads (not located). Not substituted.")
    add(dataset="HG002 Iso-Seq / Kinnex", modality="rna_longread", genome="HG002",
        source=f"{H}/T2T/HG002/assemblies/annotation/LiftoffIsoseq/", accession="-", date="2024-03",
        checksum="-", genotype_match="annotation only", permission="public", status="SKIP", reuse="-",
        note="only Liftoff/SQANTI isoform annotation released, no expression signal; HG002 not in HPRCv2 Kinnex; ENA PRJEB90085 PromethION RNA lists 0 reads")
    add(dataset="HPRC release-2 HiFi reads with 5mC (raw, unaligned; 232 samples incl. 39 Fiber-seq individuals)",
        modality="methylation_longread", genome="HPRC tier N", source="data_hifi_meth_wg_release2_v1.0.index.csv",
        accession="SRP305758 / PRJNA701308", date="2023-2025", checksum="-", genotype_match="exact (own cells, unaligned)",
        permission=PERM_HPRC, status="DEFERRED", reuse="-",
        note="would need alignment of ~30x HiFi per person to its diploid assembly; the per-read 5mC on the Fiber-seq "
             "reads (same cells, already aligned, phased) is used as primary methylation truth instead. Explicit substitution, not silent.")
    add(dataset="1000 Genomes ONT high-coverage (Gustafson et al. 2024)", modality="methylation_longread",
        genome="-", source="not located in this stage", accession="-", date="-", checksum="-",
        genotype_match="NOT VERIFIED", permission="-", status="NOT-VERIFIED", reuse="-",
        note="not checked: every Fiber-seq individual already has HPRC ONT 5mC bigWigs on its own assembly (secondary)")
    # ---- matched short reads, five LCLs with phased assemblies
    for strat, proj, runs in (("ATAC-seq", "PRJNA1130678", "SRR29673610-19 (2 reps each)"),
                              ("RNA-seq", "PRJNA1130678", "SRR29673602-09, 20-21 (2 reps each)"),
                              ("WGBS", "PRJNA1086543", "SRR28293394-403 (2 reps each)")):
        add(dataset=f"Five LCLs {strat} (HG00621, HG00741, HG01952, HG01978, HG03516)",
            modality={"ATAC-seq": "accessibility_shortread", "RNA-seq": "rna_shortread", "WGBS": "methylation_shortread"}[strat],
            genome="tier N2 + HG03516", source=f"ENA/SRA {proj}: {runs}", accession=proj,
            date="2025-07-27" if proj == "PRJNA1130678" else "2025-02-02", checksum="ENA fastq md5 at download",
            genotype_match="exact (same LCLs; checked again by genotype concordance at het sites after alignment)",
            permission=PERM_SRA, status="USE-SECONDARY", reuse="NEW",
            note="only at copy/allele-informative bins; multi-mapped reads never copy-resolved")
    # ---- annotations
    add(dataset="PHR calls (PHR paper final table, all HPRC r2 + CHM13 + HG002)", modality="annotation", genome="all",
        source="phrs/all-vs-all.1Mb.p95.id95.len.tsv", accession="PHR paper", date="2026",
        checksum="local", genotype_match="per genome", permission="own lab", status="USE", reuse="REUSE",
        note="39 of 39 FIRE individuals present with identical contig names")
    add(dataset="PHR alternative definition (chm13.phrs.no_acro.bed)", modality="annotation", genome="CHM13",
        source="phrs/chm13.phrs.no_acro.bed", accession="-", date="2026", checksum="local",
        genotype_match="-", permission="own lab", status="USE-SECONDARY", reuse="REUSE", note="robustness only")
    add(dataset="PHR communities (arm Leiden k15)", modality="annotation", genome="all",
        source="phrs/hprcv2.1Mb.subtelo.arm-leiden-k15.assignments.tsv", accession="-", date="2026",
        checksum="local", genotype_match="-", permission="own lab", status="USE", reuse="REUSE", note="")
    add(dataset="CHM13 SDs (SEDEF, UCSC hs1)", modality="annotation", genome="CHM13",
        source="public_data/annotation/sedefSegDups.bb", accession="-", date="2022", checksum="local (prior manifest)",
        genotype_match="-", permission="public", status="USE", reuse="REUSE", note="also segDups_2024.bb (newer) for cross-check")
    add(dataset="HG002 SDs hg002v1.1 (2025-01-30)", modality="annotation", genome="HG002",
        source=f"{H}/T2T/HG002/assemblies/annotation/segdups/hg002v1.1.SDs.013025.bed", accession="-", date="2025-01-30",
        checksum="ETag 033bd80aeac3b8ba91a339a6e688d32e-5", genotype_match="-", permission=PERM_HPRC, status="USE", reuse="NEW", note="")
    add(dataset="HPRC r2 SDs per assembly (segdups_eichler)", modality="annotation", genome="HPRC tier N",
        source="segdups_hprc_r2_v1.1.index.csv", accession=f"hprc_intermediate_assembly@{C.HPRC_COMMIT[:7]}", date="2025",
        checksum="per file at download", genotype_match="-", permission=PERM_HPRC, status="USE", reuse="NEW", note="38 of 38 HPRC FIRE individuals")
    add(dataset="HPRC r2 RepeatMasker, chromAlias, chains to CHM13/GRCh38, T2T-sequence tables", modality="annotation",
        genome="HPRC tier N", source="index CSVs in 01_inventory/data/hprc_tables", accession=f"hprc_intermediate_assembly@{C.HPRC_COMMIT[:7]}",
        date="2025", checksum="per file at download", genotype_match="-", permission=PERM_HPRC, status="USE", reuse="NEW", note="")
    add(dataset="Gene/TSS annotation per assembly", modality="annotation", genome="all",
        source="CHM13: ncbiRefSeqCurated.bb; HPRC: cat_genes_hprc_r2_v1.3 / liftoff (index tables)", accession="-", date="-",
        checksum="per file", genotype_match="-", permission="public", status="USE", reuse="REUSE (CHM13)", note="")
    add(dataset="Unique mappability masks per genome and read length", modality="annotation", genome="all",
        source="genmap (computed here, prior stage 6 method; Umap for CHM13 check)", accession="-", date="-", checksum="-",
        genotype_match="-", permission="-", status="USE", reuse="REUSE prior genmap masks (k24/36/100) for overlapping genomes; NEW for tier N",
        note="k values per assay read length")
    add(dataset="hg38 ENCODE blacklist v2", modality="annotation", genome="hg38",
        source="https://github.com/Boyle-Lab/Blacklist/raw/master/lists/hg38-blacklist.v2.bed.gz", accession="ENCFF356LFX",
        date="2019", checksum="md5 at download", genotype_match="-", permission="public", status="USE", reuse="NEW",
        note="training-label masking covariate")
    add(dataset="hg38 Umap k36/k100 unique mappability", modality="annotation", genome="hg38",
        source="https://bismap.hoffmanlab.org/raw/hg38/ (k36, k100 .umap.bed.gz)", accession="Umap", date="2018",
        checksum="md5 at download", genotype_match="-", permission="public", status="USE", reuse="NEW",
        note="training-label masking covariate")
    add(dataset="hs1->hg38 liftover chain", modality="annotation", genome="CHM13",
        source="public_data/liftover/hs1ToHg38.over.chain.gz", accession="UCSC", date="2022", checksum="local",
        genotype_match="-", permission="public", status="USE", reuse="REUSE", note="HPRC genomes: own MC chains to GRCh38")
    add(dataset="Model training splits (Enformer/Basenji2, Borzoi folds)", modality="annotation", genome="hg38",
        source="public_data/model_splits", accession="-", date="-", checksum="local", genotype_match="-",
        permission="public", status="USE", reuse="REUSE", note="")
    # ---- models
    add(dataset="Enformer weights (TF-Hub deepmind/enformer/1)", modality="model", genome="-",
        source="public_data/models/enformer", accession="-", date="2021", checksum="local", genotype_match="-",
        permission="Apache-2.0", status="USE", reuse="REUSE prior env phr_enformer + weights", note="one public replicate")
    add(dataset="Borzoi weights (calico/borzoi human f3c0-f3c3)", modality="model", genome="-",
        source="public_data/models/borzoi", accession="-", date="2023", checksum="local", genotype_match="-",
        permission="Apache-2.0", status="USE", reuse="REUSE prior env phr_borzoi + weights", note="4 replicates")
    add(dataset="Evo 2 (arcinstitute/evo2_7b; evo2_1b_base)", modality="model", genome="-",
        source="https://huggingface.co/arcinstitute", accession="-", date="2025", checksum="HF revision hash at download",
        genotype_match="-", permission="Apache-2.0", status="USE", reuse="NEW",
        note="embeddings only; feasibility on A30 (24 GB, Ampere) checked in stage 4 before committing")
    # ---- borrowed short reads
    add(dataset="ENCODE DNase/CAGE/ChIP reads aligned to 13 genomes (prior stage 6)", modality="borrowed_shortread",
        genome="CHM13, HG002, 10 HPRC haps", source="derived_genomes/<genome>/truth", accession="ENCODE (prior manifest)",
        date="2026-09", checksum="prior pipeline", genotype_match="NO (K562/GM12878/HepG2/prostate cells)",
        permission="ENCODE open", status="USE-SECONDARY", reuse="REUSE-WITH-CHECK: bigWigs reusable; rebinned on new regions",
        note="Claim 1 robustness only; never copy-resolved truth")
    return r


def rows_fire(samples):
    out = []
    kin = pd.read_csv(RES / "kinnex_files.tsv", sep="\t")
    meth = pd.read_csv(T / "ont_methylation_hprc_r2_v1.0.index.csv")
    for _, s in samples.iterrows():
        if s.individual in ("HG002", "GM12878"):
            continue
        match = s.hap1_match in ("exact", "partial") and s.hap2_match in ("exact", "partial")
        status = "USE" if match else "SKIP"
        out.append(dict(dataset=f"{s['sample']} FIRE tracks + per-fiber dsa.cram", modality="accessibility_longread",
                        genome=s.individual, source=f"{K}/public/HPRCv2/FIRE-tracks/{s['sample']}/ ; {K}/public/HPRCv2/FIRE-bams/{s.dsa_cram}",
                        accession=s.ps_id, date="2026-07 (tracks)", checksum="ETags in fire_files.tsv",
                        genotype_match=f"own r2 assembly: hap1 {s.hap1_match}, hap2 {s.hap2_match} (missing contigs are <100 kb unplaced, no data)",
                        permission=PERM_FIRE, status=status, reuse="NEW",
                        note=f"{s.platform}; dsa.cram {s.dsa_cram_gb} GB, sliced to regions over HTTPS; per-read 5mC (C+m) present on the same reads"))
        k = kin[kin.individual == s.individual]
        if len(k):
            out.append(dict(dataset=f"{s.individual} Kinnex full-length RNA (aligned CRAMs, per haplotype reference)",
                            modality="rna_longread", genome=s.individual, source=f"{K}/public/HPRCv2/kinnex_aligned_crams/{s.individual}_hap{{1,2}}*",
                            accession="HPRC r2 Kinnex", date=str(k.last_modified.max())[:10], checksum="ETags in kinnex_files.tsv",
                            genotype_match="own r2 assembly; NOTE Kinnex 'hap1' file is aligned to the maternal (#2) assembly and relabeled #1: map by contig accession",
                            permission=PERM_FIRE, status="USE-SECONDARY", reuse="NEW",
                            note="each CRAM aligned to one haplotype only -> reads of both alleles: paralogous comparisons only, not allelic"))
        m = meth[meth.sample_id == s.individual]
        if len(m):
            out.append(dict(dataset=f"{s.individual} HPRC ONT 5mC bigWigs per haplotype", modality="methylation_longread",
                            genome=s.individual, source="; ".join(m.location), accession="ont_methylation_hprc_r2_v1.0",
                            date="2025", checksum="per file at download", genotype_match="own r2 assembly (per-haplotype alignment)",
                            permission=PERM_HPRC, status="USE-SECONDARY", reuse="NEW",
                            note="aggregate only (no split halves); primary methylation = per-read 5mC on Fiber-seq reads"))
    return out


def genome_selection(samples):
    rows = [dict(genome="CHM13", individual="CHM13", tier="R", haplotypes="1", platform="PacBio (FIRE broadly-consented)",
                 include=True, order=0, reason="reproduction; paralogous pairs only")]
    rows.append(dict(genome="HG002", individual="HG002", tier="R", haplotypes="1,2", platform="PacBio (HPRCv2 deep)",
                     include=True, order=1, reason="reproduction; paralogous + allelic"))
    s = samples[~samples.individual.isin(["HG002", "GM12878"])].copy()
    s["pacbio"] = s.platform.eq("PacBio")
    best = s.sort_values(["individual", "pacbio"], ascending=[True, False]).groupby("individual").head(1)
    order = 2
    for grp, label in ((best[best.pacbio], "N1 PacBio FIRE"), (best[~best.pacbio & best.individual.isin(LCL5)], "N2 LCL with matched short reads"),
                       (best[~best.pacbio & ~best.individual.isin(LCL5)], "N3 ONT-only FIRE")):
        for _, b in grp.sort_values("individual").iterrows():
            ok = b.hap1_match in ("exact", "partial") and b.hap2_match in ("exact", "partial")
            now = b.individual in RUN_NOW
            rows.append(dict(genome=b.individual, individual=b.individual, tier=label.split()[0], haplotypes="1,2",
                             platform=f"{b.platform} ({b['sample']})", include=ok and now, order=order,
                             reason=label + ("" if ok else "; EXCLUDED: assembly mismatch")
                             + ("" if now else "; DEFERRED: run scope limited to 6 people (user, 2026-10-06)")
                             + ("; also matched ATAC/RNA/WGBS short reads" if b.individual in LCL5 else "")))
            order += 1
    for g in BORROWED:
        rows.append(dict(genome=g, individual=g.split(".")[0], tier="B", haplotypes=g.split(".")[1],
                         platform="none (borrowed ENCODE reads)", include=True, order=order,
                         reason="Claim 1 robustness only (borrowed truth)"))
        order += 1
    return pd.DataFrame(rows)


def main():
    samples = pd.read_csv(RES / "fire_samples.tsv", sep="\t")
    man = pd.DataFrame(rows_static() + rows_fire(samples))
    man.insert(0, "manifest_date", TODAY)
    man.to_csv(RES / "manifest.tsv", sep="\t", index=False)
    gs = genome_selection(samples)
    gs.to_csv(RES / "genome_selection.tsv", sep="\t", index=False)
    print(man.status.value_counts().to_string())
    print(gs.groupby(["tier", "include"]).size().to_string())


if __name__ == "__main__":
    main()
