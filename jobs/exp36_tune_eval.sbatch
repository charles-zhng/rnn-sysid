#!/bin/bash
#SBATCH --job-name=tune_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# exp_36 RL tuning (agent 2): common test + kinematics + training-distribution score for one round.
#   sbatch jobs/exp36_tune_eval.sbatch <tag> <run_name> ...     (run names under checkpoints/motornet/.../train_center_out)
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
TAG=$1; shift
C=checkpoints/motornet/2link_muscle_mn/train_center_out
echo "host=$(hostname) start=$(date) tag=$TAG runs=$*"
DIRS=""; PAIRS=""
for r in "$@"; do DIRS="$DIRS $C/$r"; s=$(echo $r | sed -E 's/.*__s([0-9]+).*/\1/'); PAIRS="$PAIRS $r:2link_muscle_mn__gru64__varbody-sl__s$s"; done
python scripts/exp36_common_test.py $DIRS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "ctest rc=${PIPESTATUS[0]}"
python scripts/exp36_rl_tune.py kin $TAG "$@" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "kin rc=${PIPESTATUS[0]}"
python scripts/exp36_rl_tune.py noisescore $TAG $PAIRS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000" | grep -E "mean over pairs|^## cond|rc="
echo "noisescore rc=${PIPESTATUS[0]} end=$(date)"
