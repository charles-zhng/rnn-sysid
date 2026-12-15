"""exp_36 RL tuning diagnostic (agent 2, 2026-11-24): recurrent PPO started from a trained SUPERVISED network.

Not a recipe (the starting weights are not the seed's standard ones). Question: is the supervised network's fast reach
a stable point of RL's training, or does PPO move it back to a slow, co-contracting reach? Runs `train_variants.main`
with the given arguments, but brax recurrent PPO's `train` gets `restore_params` = (observation normalizer, policy) of
the supervised checkpoint; the critic starts from its usual initialization (`restore_value_fn=False`). The patch is
in this process only; no library file is changed.

  python scripts/exp36_rl_warmstart.py <supervised_run_name> <train_variants args ...>
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/motornet/2link_muscle_mn/train_center_out"


def main():
    sl_run, args = sys.argv[1], sys.argv[2:]
    with open(CKPT / sl_run / "params_final.pkl", "rb") as f:
        norm, policy, _ = pickle.load(f)
    from motor_task_alignment import train as mta_train
    orig = mta_train.ppo_train.train

    def pad_privileged(n_total):
        """The supervised normalizer has no statistics for the critic-only inputs of --critic-info: pad
        privileged_state with mean 0, std 1 (summed_variance = count, so the running std stays 1 at first)."""
        import jax.numpy as jp
        c = norm.count
        cnt = float(c.hi) * 2.0 ** 32 + float(c.lo) if hasattr(c, "hi") else float(c)

        def pad(nest, value):
            p = nest["privileged_state"]
            extra = n_total - p.shape[-1]
            if extra <= 0:
                return nest
            return {**nest, "privileged_state": jp.concatenate([p, jp.full(p.shape[:-1] + (extra,), value, p.dtype)], -1)}
        sv_fill = max(cnt, 1.0)
        print(f"normalizer count {cnt:.3g}; privileged_state padded to {n_total}", flush=True)
        return norm.replace(mean=pad(norm.mean, 0.0), std=pad(norm.std, 1.0),
                            summed_variance=pad(norm.summed_variance, sv_fill))

    def train(*a, **kw):
        n_priv = 12 + (9 if "--critic-info" in args else 0)
        kw["restore_params"] = (pad_privileged(n_priv) if isinstance(norm.mean, dict) else norm, policy, None)
        kw["restore_value_fn"] = False
        print(f"warm start: normalizer and policy from {sl_run}; critic from its initialization", flush=True)
        return orig(*a, **kw)
    mta_train.ppo_train.train = train
    from rnn_sysid import train_variants
    sys.argv = ["train_variants"] + args
    train_variants.main()


if __name__ == "__main__":
    main()
