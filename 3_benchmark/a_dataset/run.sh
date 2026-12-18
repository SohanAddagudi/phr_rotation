#!/usr/bin/env bash
# Dataset 6.0.0 end to end, for 26 people (dx2.PEOPLE), in the order release 6.0.0 was built (the original driver
# run_v6.sh and the run_all.sh it called, merged; the per-phase runners next to this file are the originals with
# their paths fixed). Data go to the build root (paths.DX), logs to logs/, small result tables to
# results/tables/dataset/. Per-person stages skip finished people; FROM restarts at a stage without rerunning the
# global steps before it (rerunning 14_loci would rebuild the library that phase B's outputs depend on).
#   bash run.sh [P=6] [FROM=all | C | D | halves | mods | short | release]
#   bash run.sh 6 inputs        the inputs a build from nothing needs first (then stops); see README.md, "Before a re-run"
# (C: phase C 20-30 again, e.g. after phase B was redone for some people; D then recounts every person: step 43
# reads the rebuilt bins table)
# P = people at a time in the per-person phases. Conda environments (envs/*.yml, in ~/miniforge3): dx2 (every step
# unless noted), hw_fiber (step 17a; its `ft` also in steps 40, 48, 50), hw_core (inputs), dx_dl (aria2 for steps
# 51, 53), dx_shortread (aligners of step 53).
set -euo pipefail
cd "$(dirname "$0")"
source build_env.sh
P=${1:-6}; FROM=${2:-all}
mkdir -p $LOGS $RESULTS
s() { echo "[$(date '+%F %T')] $1"; }
order=(all C D halves mods short release)
at() { local i; for i in "${!order[@]}"; do [ "${order[$i]}" = "$FROM" ] && local f=$i; [ "${order[$i]}" = "$1" ] && local t=$i; done; [ "$t" -ge "$f" ]; }
py() { (cd scripts && source ~/miniforge3/etc/profile.d/conda.sh && conda activate dx2 && export PYTHONHASHSEED=0 && \
        python -W ignore "$@" > ../$LOGS/global_$(basename $1 .py).log 2>&1); }

# ---------------------------------------------------------------- inputs (homologous_worse stages 1-2; not part of the 6.0.0 run itself)
# When release 6.0.0 was built these were already on disk, made by homologous_worse: its stage 1 downloads
# (01_inventory/run.sh step 3), the CHM13 genmap mask that 16_allelic.py --select reads, and the CHM13 minimap2 index
# that 13_synteny.py maps flanks to (02_regions/07_homology.py chm13_index(): the two commands below).
if [ "$FROM" = inputs ]; then
  (
    source ~/miniforge3/etc/profile.d/conda.sh; conda activate hw_core
    export PYTHONHASHSEED=0
    read -r HW_DATA GENOMES CHM13_2BIT CHM13_SIZES < <(cd scripts && python -c "import dx2; print(dx2.HW_DATA, dx2.GENOMES, dx2.CHM13_2BIT, dx2.CHM13_SIZES)")
    export HW_DATA GENOMES CHM13_2BIT CHM13_SIZES
    mkdir -p "$HW_DATA"
    s "downloads (hw/01_inventory/03_acquire.py)"
    python scripts/hw/01_inventory/03_acquire.py --jobs 8 > $LOGS/inputs_03_acquire.log 2>&1
    s "CHM13 unique-mappability mask (hw/02_regions/01_mappability.sh)"
    bash scripts/hw/02_regions/01_mappability.sh CHM13 16 > $LOGS/inputs_01_mappability.CHM13.log 2>&1
    IDX=$TMPDIR/chm13_index/hs1.mmi
    if [ ! -f "$IDX" ]; then
      s "CHM13 minimap2 asm20 index"
      mkdir -p "$(dirname "$IDX")"
      twoBitToFa "$CHM13_2BIT" "${IDX%.mmi}.fa"
      minimap2 -x asm20 -d "$IDX" "${IDX%.mmi}.fa" 2> /dev/null
      rm "${IDX%.mmi}.fa"
    fi
  )
  s "inputs done"
  exit 0
fi
case " ${order[*]} " in *" $FROM "*) ;; *) echo "FROM must be one of: inputs ${order[*]}" >&2; exit 1;; esac

# ---------------------------------------------------------------- phases A-D (steps 10-47)
if [ "$FROM" = all ]; then
  s "phases A-D (10-47)"
  (
    source ~/miniforge3/etc/profile.d/conda.sh; conda activate dx2
    export PYTHONHASHSEED=0
    PEOPLE=$(cd scripts && python -c "import dx2; print(' '.join(dx2.PEOPLE))")
    g() { echo "[$(date '+%F %T')] $1"; (cd scripts && python -W ignore "$@" > ../$LOGS/global_$(basename $1 .py).log 2>&1); }
    g 10_setup.py
    g 10_covariates.py                                              # covariate tracks of every haplotype
    bash run_queue.sh run_phaseA.sh "$P" 16 $PEOPLE                 # 11 blocks, 12 self alignment / segments / pairs, 13 synteny
    g 14_loci.py 16                                                 # loci, synteny vs CHM13 check, library
    g 16_allelic.py --select                                        # unique allelic loci (CHM13)
    g 23_genomewide.py --map                                        # library -> hg38 / CHM13, allelic loci -> library
    bash run_queue.sh run_phaseB.sh "$P" 12 $PEOPLE                 # 15-19 per person
    bash run_phaseC.sh "$P"                                         # 20-30 global: families, folds, leakage, compile
    bash run_phaseD.sh 2                                            # 40-47: per-base counts, genome-wide table, assembly leakage, normal regions
    echo "done: $(date '+%F %T')"
  )
else
  [ "$FROM" = C ] && { s "phase C (20-30)"; bash run_phaseC.sh "$P"; rm -f $DDIR/counts/*.check.tsv $DDIR/counts/*.parquet; rm -rf $LOGS/locks/run_phaseD_person.*; }
  at D && { s "phase D (40-47)"; bash run_phaseD.sh 2; }
fi
at halves && { s "normal halves (48-49)"; bash run_normal_halves.sh 6 4; }
at mods && { s "nucleosomes, Kinnex (50-51)"; bash run_v5_fiber_rna.sh 3; }
at short && { s "short reads (53)"; bash run_v5_shortread.sh 32; }
at release && { s "release files (54)"; py 54_release5.py; }
s "release 6.0.0 done"
