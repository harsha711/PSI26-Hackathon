#!/bin/bash
# [Hazel login node] Compare hack04 and Hazel checksum lists. Prints VERIFY_OK or VERIFY_FAILED.
P=/gpfs_common/share01/nwiai/psi_hackathon
export TMPDIR=$P/tmp   # sort/join temp files stay inside psi_hackathon
W=$P/data/.sync
A=$W/md5_hack04.txt B=$W/md5_hazel.txt
na=$(wc -l < $A) nb=$(wc -l < $B)
echo "files: hack04=$na hazel=$nb plan=$(wc -l < $W/plan.tsv)"
only_src=$(join -1 2 -2 2 -v 1 <(sort -k2 $A) <(sort -k2 $B) | wc -l)
only_dst=$(join -1 2 -2 2 -v 2 <(sort -k2 $A) <(sort -k2 $B) | wc -l)
mismatch=$(join -1 2 -2 2 <(sort -k2 $A) <(sort -k2 $B) | awk '$2 != $3' | tee $W/md5_mismatch.txt | wc -l)
echo "missing on hazel: $only_src   extra on hazel: $only_dst   checksum mismatches: $mismatch"
[ "$only_src" -gt 0 ] && join -1 2 -2 2 -v 1 <(sort -k2 $A) <(sort -k2 $B) | head
[ "$only_dst" -gt 0 ] && join -1 2 -2 2 -v 2 <(sort -k2 $A) <(sort -k2 $B) | head
[ "$mismatch" -gt 0 ] && head $W/md5_mismatch.txt
src_bytes=$(awk -F'\t' '{s+=$2} END {print s}' $W/plan.tsv)
dst_bytes=$(cd $P/data/hackathon-data && find . -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
echo "bytes: hack04=$src_bytes hazel=$dst_bytes"
if [ "$na" = "$nb" ] && [ "$only_src$only_dst$mismatch" = "000" ] && [ "$src_bytes" = "$dst_bytes" ]; then
  echo VERIFY_OK
else
  echo VERIFY_FAILED
fi
