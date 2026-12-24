#!/bin/bash
# First job on the cluster: what GPU, driver, disk and limits do we get? Runs ~1 minute, no data needed.
#   sbatch hpc/probe_gpu.sbatch          (optionally: SIF=~/manu/manu_fm.sif sbatch hpc/probe_gpu.sbatch)
#SBATCH --job-name=manu-probe
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpgpu02
#SBATCH --output=probe_%j.out
#SBATCH --error=probe_%j.err

set -u
echo "== host";      hostname; date
echo "== gpu";       nvidia-smi || echo "nvidia-smi not on host PATH"
echo "== cpu/mem";   nproc; free -g
echo "== disk";      df -h "$HOME" /tmp 2>/dev/null; quota -s 2>/dev/null || true
echo "== slurm";     scontrol show job "$SLURM_JOB_ID" | grep -E "TimeLimit|Partition|TRES" || true
sinfo -o "%P %l %G %N" 2>/dev/null | head -20
echo "== singularity"; singularity --version
singularity instance list
if [ -n "${SIF:-}" ] && [ -f "$SIF" ]; then
  echo "== inside $SIF (with --nv)"
  singularity exec --nv "$SIF" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
fi
