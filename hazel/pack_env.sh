#!/bin/bash
# [Hazel login node] Add Jupyter to envs/psi, then pack it into envs/psi.tar for job_env.sh.
# Re-run after ANY change to the env, so jobs get the new packages.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
export PIP_CACHE_DIR=$P/cache/pip
export TMPDIR=$P/tmp   # ~/.bashrc points TMPDIR into NWI's agents/tmp; keep ours in psi_hackathon
mkdir -p $TMPDIR
PY=$P/envs/psi/bin/python
$PY -m pip install -q jupyterlab
$PY -m pip check
$PY -m pip freeze > $P/envs/psi.requirements.txt
date; echo "== packing (several GB)"
tar -C $P/envs -cf $P/envs/psi.tar.tmp psi && mv $P/envs/psi.tar.tmp $P/envs/psi.tar
ls -lh $P/envs/psi.tar; date; echo PACK_DONE
