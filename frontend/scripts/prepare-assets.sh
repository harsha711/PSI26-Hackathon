#!/usr/bin/env bash
set -euo pipefail

source_root="${PSI_LOCALWORK:-/home/harsha/Documents/psi/localwork}"
cd "$(dirname "$0")/.."
mkdir -p dist/assets

for spec in sections:00013 sections:00027 sections:00100 sections:00150 tissue:00013 tissue:00027 tissue:00042 tissue:00200; do
  kind="${spec%%:*}"
  number="${spec##*:}"
  input="${source_root}/data/synth_cal_${kind}/synth_cal_${kind}_${number}"
  output="dist/assets/${kind}-${number}"
  convert "${input}_img.tif[0]" -auto-level -gamma 0.9 -quality 84 "${output}-polyt.webp"
  convert "${input}_img.tif[1]" -auto-level -gamma 0.9 -quality 84 "${output}-dapi.webp"
  convert "${input}_masks.tif" -define png:color-type=0 -depth 8 "${output}-mask.png"
done

node scripts/export-metadata.mjs
echo "Prepared 8 synthetic examples in dist/assets/"
