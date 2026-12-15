"""exp_40: recurrent PPO on task 2 started from a trained supervised checkpoint (as scripts/exp36_rl_warmstart.py on
task 1): brax recurrent PPO's `train` gets restore_params = (observation normalizer, policy) of the source run's
params_final.pkl; the critic starts from its initialization. The patch lives in this process only.

  python scripts/exp40_rl_warmstart.py <source run name under codol_reach> <train_variants args ...>
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/codol_reach"


def main():
    src, args = sys.argv[1], sys.argv[2:]
    with open(CKPT / src / "params_final.pkl", "rb") as f:
        norm, policy, _ = pickle.load(f)
    from motor_task_alignment import train as mta_train
    orig = mta_train.ppo_train.train

    def train(*a, **kw):
        kw["restore_params"] = (norm, policy, None)
        kw["restore_value_fn"] = False
        print(f"warm start: normalizer and policy from {src}; critic from its initialization; normalizer shapes "
              f"{ {k: v.shape for k, v in norm.mean.items()} }", flush=True)
        return orig(*a, **kw)
    mta_train.ppo_train.train = train
    from rnn_sysid import train_variants
    sys.argv = ["train_variants"] + args
    train_variants.main()


if __name__ == "__main__":
    main()
