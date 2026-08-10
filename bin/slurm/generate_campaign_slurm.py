#!/usr/bin/env python3
"""Generate SLURM submit scripts and orchestration tools for the 300-run GPU PE campaign
(PhenomD+HMC, PhenomD+Gpry, ESIGMA+Gpry(marginalized_intrinsic)), on GPU nodes using SLURM.

Usage:
    python bin/slurm/generate_campaign_slurm.py \\
        --config examples/configs/campaign_10to80_aligned.json \\
        --injections-dir campaign_gpu/injections \\
        --results-dir campaign_gpu/results \\
        --slurm-dir campaign_gpu/slurm \\
        --report-dir campaign_gpu/report \\
        --n-injections 100 \\
        --partition gpu
"""

import argparse
from pathlib import Path
import os

VARIANTS = {
    "phenomd_hmc": {
        "flags": "--sampler hmc --domain fd --likelihood full",
        "cpus_per_task": 4,
        "memory": "16GB",
        "time": "24:00:00",
    },
    "phenomd_gpry": {
        "flags": (
            "--sampler gpry --domain fd --likelihood marginalized_phase_distance "
            "--gpry-noise-level 1.0 --gpry-svm-threshold 20s "
            "--gpry-trust-region-threshold 20s --gpry-seed-salt \\${SLURM_ARRAY_TASK_ID}"
        ),
        "cpus_per_task": 4,
        "memory": "8GB",
        "time": "12:00:00",
    },
    "esigma_gpry": {
        "flags": (
            "--sampler gpry --waveform esigma --likelihood marginalized_intrinsic "
            "--gpry-n-initial 24 --gpry-max-total 300 --gpry-max-initial 100 "
            "--gpry-seed-salt \\${SLURM_ARRAY_TASK_ID}"
        ),
        "cpus_per_task": 4,
        "memory": "8GB",
        "time": "12:00:00",
    },
}

SLURM_ARRAY_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --mem={memory}
#SBATCH --time={time}
#SBATCH --array=0-{max_index}%{max_concurrent}
#SBATCH --output={logs_dir}/pe_%a.out
#SBATCH --error={logs_dir}/pe_%a.err

set -eo pipefail

INJ_ID=${{SLURM_ARRAY_TASK_ID}}
INJ="{injections_dir}/inj_${{INJ_ID}}.json"
OUTDIR="{results_dir}/{variant}/${{INJ_ID}}"

echo "Running SLURM Task ID ${{INJ_ID}} on host $(hostname) with GPU"
{executable} "$INJ" "$OUTDIR" --config {config} {flags}
"""

SLURM_POSTPROCESS_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=02:00:00
#SBATCH --output={logs_dir}/postprocess.out
#SBATCH --error={logs_dir}/postprocess.err

set -eo pipefail

{executable} {arguments}
"""

SUBMIT_ALL_SCRIPT_TEMPLATE = """#!/bin/bash
# Master submit script for campaign_gpu using SLURM dependencies
set -eo pipefail

SLURM_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$SLURM_DIR/../.."

echo "Submitting PE job arrays and track-level postprocessing to SLURM (partition: {partition})..."

JOB_HMC=$(sbatch --parsable "$SLURM_DIR/phenomd_hmc.slurm")
echo "Submitted phenomd_hmc job array ID: $JOB_HMC"
POST_HMC=$(sbatch --parsable --dependency=afterok:${{JOB_HMC}} "$SLURM_DIR/postprocess_phenomd_hmc.slurm")
echo "Submitted dependent track postprocessing for phenomd_hmc ID: $POST_HMC"

JOB_GPRY=$(sbatch --parsable "$SLURM_DIR/phenomd_gpry.slurm")
echo "Submitted phenomd_gpry job array ID: $JOB_GPRY"
POST_GPRY=$(sbatch --parsable --dependency=afterok:${{JOB_GPRY}} "$SLURM_DIR/postprocess_phenomd_gpry.slurm")
echo "Submitted dependent track postprocessing for phenomd_gpry ID: $POST_GPRY"

JOB_ESIGMA=$(sbatch --parsable "$SLURM_DIR/esigma_gpry.slurm")
echo "Submitted esigma_gpry job array ID: $JOB_ESIGMA"
POST_ESIGMA=$(sbatch --parsable --dependency=afterok:${{JOB_ESIGMA}} "$SLURM_DIR/postprocess_esigma_gpry.slurm")
echo "Submitted dependent track postprocessing for esigma_gpry ID: $POST_ESIGMA"

JOB_COMBINED=$(sbatch --parsable --dependency=afterok:${{POST_HMC}}:${{POST_GPRY}}:${{POST_ESIGMA}} "$SLURM_DIR/postprocess.slurm")
echo "Submitted final combined comparative postprocessing job ID: $JOB_COMBINED"

echo "All campaign jobs successfully queued!"
"""

SUBMIT_VARIANT_SCRIPT_TEMPLATE = """#!/bin/bash
# Submit script for track {variant} using SLURM dependencies
set -eo pipefail

SLURM_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$SLURM_DIR/../.."

JOB_ID=$(sbatch --parsable "$SLURM_DIR/{variant}.slurm")
echo "Submitted {variant} job array ID: $JOB_ID"

JOB_POST=$(sbatch --parsable --dependency=afterok:${{JOB_ID}} "$SLURM_DIR/postprocess_{variant}.slurm")
echo "Submitted dependent postprocessing job ID: $JOB_POST"
"""

SUBMIT_SMOKE_SCRIPT_TEMPLATE = """#!/bin/bash
# Submit smoke test for injection 0 of all variants to SLURM
set -eo pipefail

SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SLURM_DIR/../.."

JOB_ID=$(sbatch --parsable "$SLURM_DIR/smoke.slurm")
echo "Submitted smoke test job array ID: $JOB_ID"

JOB_POST=$(sbatch --parsable --dependency=afterok:$JOB_ID "$SLURM_DIR/postprocess.slurm")
echo "Submitted dependent postprocessing job ID: $JOB_POST"
"""


def main():
    parser = argparse.ArgumentParser(description="Generate SLURM campaign submit files")
    parser.add_argument("--config", required=True, help="Campaign JSON config path")
    parser.add_argument("--injections-dir", required=True, help="Injections directory")
    parser.add_argument("--results-dir", required=True, help="Results directory")
    parser.add_argument("--slurm-dir", required=True, help="SLURM output directory")
    parser.add_argument("--report-dir", required=True, help="Report output directory")
    parser.add_argument("--n-injections", type=int, default=100, help="Number of injections")
    parser.add_argument("--partition", default="gpu", help="SLURM partition name")
    parser.add_argument("--max-concurrent", type=int, default=4, help="Max concurrent tasks per array")

    args = parser.parse_args()

    slurm_dir = Path(args.slurm_dir).resolve()
    slurm_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    injections_dir = Path(args.injections_dir).resolve()
    report_dir = Path(args.report_dir).resolve()
    config_path = Path(args.config).resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent

    pe_executable = repo_root / "bin" / "slurm" / "run_pe_gpu_job.sh"
    post_executable = repo_root / "bin" / "slurm" / "postprocess_job.sh"

    max_index = args.n_injections - 1

    # 1. Write per-variant SLURM array files
    for variant, spec in VARIANTS.items():
        logs_dir = results_dir / variant / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        slurm_text = SLURM_ARRAY_TEMPLATE.format(
            job_name=f"pe_{variant}",
            partition=args.partition,
            cpus_per_task=spec["cpus_per_task"],
            memory=spec["memory"],
            time=spec["time"],
            max_index=max_index,
            max_concurrent=args.max_concurrent,
            logs_dir=logs_dir,
            injections_dir=injections_dir,
            results_dir=results_dir,
            variant=variant,
            executable=pe_executable,
            config=config_path,
            flags=spec["flags"],
        )
        (slurm_dir / f"{variant}.slurm").write_text(slurm_text)

        # Per-variant submit script
        sub_var_text = SUBMIT_VARIANT_SCRIPT_TEMPLATE.format(variant=variant)
        var_script = slurm_dir / f"submit_{variant}.sh"
        var_script.write_text(sub_var_text)
        var_script.chmod(0o755)

        # Per-variant postprocess script
        post_logs_dir = slurm_dir / "logs"
        post_logs_dir.mkdir(parents=True, exist_ok=True)
        post_var_text = SLURM_POSTPROCESS_TEMPLATE.format(
            job_name=f"postprocess_{variant}",
            partition=args.partition,
            logs_dir=post_logs_dir,
            executable=post_executable,
            arguments=f"--results-dir {results_dir} --outdir {report_dir} --variants {variant}",
        )
        (slurm_dir / f"postprocess_{variant}.slurm").write_text(post_var_text)

    # 2. Write smoke test SLURM array file (array=0 only)
    smoke_logs_dir = slurm_dir / "logs"
    smoke_text = f"""#!/bin/bash
#SBATCH --job-name=pe_smoke
#SBATCH --partition={args.partition}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output={smoke_logs_dir}/smoke_%a.out
#SBATCH --error={smoke_logs_dir}/smoke_%a.err

set -eo pipefail

INJ="{injections_dir}/inj_0.json"

case $SLURM_ARRAY_TASK_ID in
  0)
    OUTDIR="{results_dir}/phenomd_hmc/0"
    FLAGS="{VARIANTS['phenomd_hmc']['flags']}"
    ;;
  1)
    OUTDIR="{results_dir}/phenomd_gpry/0"
    FLAGS="{VARIANTS['phenomd_gpry']['flags']}"
    ;;
  2)
    OUTDIR="{results_dir}/esigma_gpry/0"
    FLAGS="{VARIANTS['esigma_gpry']['flags']}"
    ;;
esac

echo "Running smoke test task $SLURM_ARRAY_TASK_ID on $(hostname)"
{pe_executable} "$INJ" "$OUTDIR" --config {config_path} $FLAGS
"""
    (slurm_dir / "smoke.slurm").write_text(smoke_text)

    # 3. Write combined postprocess SLURM file
    post_text = SLURM_POSTPROCESS_TEMPLATE.format(
        job_name="postprocess_campaign",
        partition=args.partition,
        logs_dir=smoke_logs_dir,
        executable=post_executable,
        arguments=f"--results-dir {results_dir} --outdir {report_dir}",
    )
    (slurm_dir / "postprocess.slurm").write_text(post_text)

    # 4. Write master submit script (submit_all.sh)
    submit_all_text = SUBMIT_ALL_SCRIPT_TEMPLATE.format(partition=args.partition)
    submit_all_file = slurm_dir / "submit_all.sh"
    submit_all_file.write_text(submit_all_text)
    submit_all_file.chmod(0o755)

    # 5. Write submit_smoke.sh
    submit_smoke_text = SUBMIT_SMOKE_SCRIPT_TEMPLATE
    submit_smoke_file = slurm_dir / "submit_smoke.sh"
    submit_smoke_file.write_text(submit_smoke_text)
    submit_smoke_file.chmod(0o755)

    print(f"Successfully generated SLURM submit scripts and submit helpers in {slurm_dir}")


if __name__ == "__main__":
    main()
