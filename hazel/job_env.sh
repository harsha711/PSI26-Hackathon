# Source from a Slurm job: unpacks envs/psi.tar to node-local disk and sets $PY.
# Importing straight from GPFS takes ~70 s (small-file metadata lookups); local disk avoids it.
P=/gpfs_common/share01/nwiai/psi_hackathon
# Not $TMPDIR (may point at GPFS). GPU nodes have local NVMe at /scratch; /tmp is small.
for _root in /scratch /dev/shm /tmp; do [ -w "$_root" ] && break; done
LOCAL="$_root/$USER/psi-${SLURM_JOB_ID:-$$}"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
_t=$SECONDS
tar -C "$LOCAL" -xf "$P/envs/psi.tar"
echo "env unpacked to $LOCAL in $((SECONDS - _t)) s"
PY="$LOCAL/psi/bin/python"
# Env libs first, so pip wheels don't pick up the older system libstdc++.
export LD_LIBRARY_PATH="$LOCAL/psi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CELLPOSE_LOCAL_MODELS_PATH="$P/cache/cellpose" PIP_CACHE_DIR="$P/cache/pip"
export MPLCONFIGDIR="$LOCAL/mpl"
# ~/.bashrc points TMPDIR into NWI's agents/tmp on GPFS; use the job's local disk instead.
export TMPDIR="$LOCAL/tmp" IPYTHONDIR="$LOCAL/ipython" JUPYTER_RUNTIME_DIR="$LOCAL/jupyter-runtime"
mkdir -p "$TMPDIR" "$IPYTHONDIR" "$JUPYTER_RUNTIME_DIR"
