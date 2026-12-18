#!/usr/bin/env bash
# Stage 2, step 1: unique-mappability masks of one haplotype (genmap, exact k-mers, both strands).
# Same method as the prior benchmark (phr_normal_exps/6_genomes/scripts/09_mappability.sh): a base is
# uniquely mappable if at least one k-mer covering it occurs once in the haplotype (Umap's definition).
# Masks are haploid: uniqueness within one haplotype.
#   bash 01_mappability.sh <hap_id> <threads>
# Output: $DATA/mappability/<hap>/k<k>.unique.bb
set -euo pipefail
# Paths come from the environment (run.sh exports them from dx2.py): HW_DATA (output root), GENOMES, CHM13_2BIT,
# CHM13_SIZES, TMPDIR (scratch). The build needs only the CHM13 k100 mask (16_allelic.py --select).
h=$1; T=${2:-16}
: "${HW_DATA:?}" "${GENOMES:?}" "${CHM13_2BIT:?}" "${CHM13_SIZES:?}" "${TMPDIR:?}"
DATA=$HW_DATA
if [[ $h == CHM13 ]]; then
  TB=$CHM13_2BIT
  SZ=$CHM13_SIZES
else
  TB=$GENOMES/$h/genome.2bit; SZ=$GENOMES/$h/chrom.sizes
fi
d=$DATA/mappability/$h; w=$TMPDIR/genmap_$h
mkdir -p "$d" "$w"
done_all=1; for k in 100 36; do [[ -f $d/k$k.unique.bb ]] || done_all=0; done
if [[ $done_all == 1 ]]; then echo "$h: exists"; exit 0; fi
if [[ ! -f $w/index/done ]]; then
  twoBitToFa "$TB" "$w/genome.fa"
  rm -rf "$w/index"
  genmap index -F "$w/genome.fa" -I "$w/index" > "$d/index.log" 2>&1
  touch "$w/index/done"; rm "$w/genome.fa"
fi
for k in 100 36; do
  [[ -f $d/k$k.unique.bb ]] && continue
  genmap map -K "$k" -E 0 -I "$w/index" -O "$w/k$k" -bg -T "$T" > "$d/k$k.log" 2>&1
  awk -v OFS='\t' -v k="$k" '$4 == 1 {print $1, $2, $3 + k - 1}' "$w/k$k.bedgraph" \
    | awk -v OFS='\t' 'NR == FNR {len[$1] = $2; next} {if ($3 > len[$1]) $3 = len[$1]; print}' "$SZ" - \
    | LC_ALL=C sort -k1,1 -k2,2n -S 4G -T "$w" | bedtools merge -i - > "$w/k$k.unique.bed"
  bedToBigBed "$w/k$k.unique.bed" "$SZ" "$d/k$k.unique.bb"
  rm "$w/k$k.bedgraph" "$w/k$k.unique.bed"
  echo "$h: k=$k done"
done
rm -rf "$w"
