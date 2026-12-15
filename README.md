# rnn-sysid: RL vs supervised motor controllers

Code for the RL-vs-supervised report and the follow-up experiments
(sensory delay, sensory noise, equal-settings learner series, seed-batched PPO trainer). GRU-64 networks control a
two-joint, six-muscle arm (MotorNet-style, simulated in MJX) on random reaches after Codol et al.; RL networks are
trained with recurrent PPO (brax), supervised networks with backpropagation through the arm.

Checkpoints, recordings and result files are not in the repo (they are large); every figure script reads saved
result files, and every result file is produced by the scripts below.

## Setup
Python 3.11, uv. Sibling checkouts at these commits (install editable):

| repo | branch | commit |
|---|---|---|
| github.com/charles-zhng/brax | `rnn-sysid-repro` | `a5a8a990b97e8e1f010165698f5af3c86bb075a7` |
| github.com/charles-zhng/motor-task-alignment | `rnn-sysid-repro` | `a5c351b8b65ce07e0279c3d1d856b8fa8d00420b` |
| github.com/mitchellostrow/DSA | main | `c437ce9` |

```bash
git clone -b rnn-sysid-repro git@github.com:charles-zhng/brax.git ../brax
git clone -b rnn-sysid-repro git@github.com:charles-zhng/motor-task-alignment.git ../motor-task-alignment
git clone git@github.com:mitchellostrow/DSA.git ../DSA && git -C ../DSA checkout c437ce9
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ../brax -e ../motor-task-alignment -e ../DSA -e .
uv pip install -r requirements-lock.txt   # optional: pin everything to the versions used
```
Run JAX on a GPU node (`python -m pytest tests` for the test suite).

## Layout
- `src/rnn_sysid/` — environments (`mn_env.py`, `mn_codol.py` task), trainers (`train_variants.py`: PPO and
  supervised recipes via brax / motor-task-alignment; `ppo_vmap.py`: seed-batched PPO, same recipe, many seeds per
  GPU), measurements and estimators, `closed_loop.py` (closed-loop fixed points and Lyapunov exponents),
  `sensory_noise.py`.
- `scripts/` — per-experiment drivers (`expNN_*.py`; stages such as `measure`, `analyze`), recording and evaluation
  (`codol_measure.py`, `codol_pilot_eval.py`, ...).
- `report/` — `codol_compare.py` (the four measurements: feedback filter, push response, activity patterns, DSA),
  `codol_percent.py`, and `paper_figs/` (one script per figure; each docstring lists its input files and the
  scripts that produce them).
- `jobs/` — SLURM scripts and task lists (one line of trainer arguments per array task).

## Figures → scripts
| figure | script |
|---|---|
| Fig 1 | `report/paper_figs/fig1.py` |
| Fig 2 (heavier arm, push response) | `report/paper_figs/fig2.py` |
| Fig 2 variant, x1-only library | `report/paper_figs/fig2_x1_library.py` |
| Fig 3 (action noise, learner series) | `report/paper_figs/fig3.py`, `fig3c_vs_reward.py` |
| Fig 4 (clipping) | `report/paper_figs/fig4.py`, `fig4_clipping_where.py` |
| Fig 6 (equal-settings series) | `report/paper_figs/fig6_equal_settings.py`, `fig6_updates.py` (`report/exp54_updates.py`) |
| Sensory delay | `scripts/exp55_delay.py` → `report/paper_figs/fig2_delay.py --summary results/motornet/exp55/r2/summary_r5_d10u60k_30_vs_new_nodelay.json --name fig2_delay_10u60k_30_newnd --delays 10,30`; `scripts/exp55_freqresp.py`, `scripts/exp55_dynamics.py` |
| Matched networks, Fig 2 rerun | `scripts/exp56_fig2_retrained.py` → `report/paper_figs/fig2_retrained.py` |
| Sensory noise | `scripts/exp57_sensory_noise.py` → `report/paper_figs/fig3_sensory_noise.py` |
| Seed-batched PPO trainer check | `scripts/exp58_equivalence.py` |

Each figure script's docstring lists the result files it reads and the scripts that produce them. Typical pipeline:
train with `jobs/arm_tasks.sbatch` (or `jobs/ppo_vmap_train.sbatch`) and a `jobs/tasks_*.txt` file (one line of trainer
arguments per array task) → evaluate and record with the experiment script's `measure` stage → `analyze` → figure
script. SLURM scripts use `YOUR_ACCOUNT` and `${SCRATCH_DIR:-$PWD/scratch}` placeholders; set them for your cluster.
