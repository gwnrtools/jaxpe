#!/bin/bash
# SLURM postprocessing executable: activate jaxpe env and run bin/postprocess_campaign.py
set -eo pipefail

source "${HOME}/pfs/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate jaxpe
export PATH="${HOME}/pfs/miniconda3/envs/jaxpe/bin:${PATH}"

echo "[$(date)] Starting campaign postprocessing with options: $@"
python bin/postprocess_campaign.py "$@"
echo "[$(date)] Completed postprocessing."
