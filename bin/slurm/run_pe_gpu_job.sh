#!/bin/bash
# SLURM GPU job executable: activate the jaxpe conda env, set JAX GPU memory options,
# run PE on one injection, then post-process its samples.
#
# Arguments:
#   $1: injection file path (e.g. campaign_gpu/injections/inj_0.json)
#   $2: output directory path (e.g. campaign_gpu/results/phenomd_gpry/0)
#   $3..: additional arguments passed to jaxpe run-pe
set -eo pipefail

# Conda activation
source "${HOME}/pfs/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate jaxpe
export PATH="${HOME}/pfs/miniconda3/envs/jaxpe/bin:${PATH}"

# Prevent JAX from preallocating 75% of GPU VRAM upfront
export XLA_PYTHON_CLIENT_PREALLOCATE=false

INJ="$1"
OUTDIR="$2"
shift 2

echo "[$(date)] Starting PE run for injection: $INJ"
echo "Output directory: $OUTDIR"
echo "Extra arguments: $@"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
fi

jaxpe run-pe --injection "$INJ" --outdir "$OUTDIR" "$@"
jaxpe process-samples "$OUTDIR/raw_samples.npz"

echo "[$(date)] Completed PE run and post-processing for injection: $INJ"
