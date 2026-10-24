#!/bin/bash
#SBATCH --job-name=psi_md5
#SBATCH --account=nwiai_cpu
#SBATCH --partition=compute
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
# MD5 of every file in the Hazel mirror, for comparison with the same list computed on hack04.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
export TMPDIR=$P/tmp   # sort writes temp files; keep them out of NWI's agents/tmp
cd $P/data/hackathon-data
date
find . -type f -printf '%P\0' | xargs -0 -P 16 -n 4 md5sum | sort -k2 > $P/data/.sync/md5_hazel.txt
date; wc -l $P/data/.sync/md5_hazel.txt; echo MD5_DONE
