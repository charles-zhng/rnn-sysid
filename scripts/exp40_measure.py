"""exp_40: evaluation (scripts/codol_pilot_eval.py -> codol_eval.json, if missing) and task 2 measurements
(scripts/codol_measure.py -> results/motornet/codol/<run>.npz/.json) for runs given by their full names, so that
run names with a tag after the seed work. One compiled Runner is shared by all runs (same env and network layout).

    python scripts/exp40_measure.py RUN [RUN ...]       (or a single file listing run names, one per line)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import codol_measure as cm          # noqa: E402
import codol_pilot_eval as pe       # noqa: E402


def main():
    runs = sys.argv[1:]
    if len(runs) == 1 and Path(runs[0]).is_file():
        runs = [r.strip() for r in Path(runs[0]).read_text().split() if r.strip()]
    from rnn_sysid import mn_env
    import jax
    print(f"exp40_measure: {len(runs)} runs, devices {jax.devices()}, precision "
          f"{jax.config.jax_default_matmul_precision}", flush=True)
    cm.run_name = lambda cell, seed: cell
    forces, base, _ = cm.build_trials()
    runners, shared, out = {}, None, Path(cm.OUT)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for run in runs:
        d = cm.CKPT / run
        if not (d / "params_final.pkl").exists():
            print(f"SKIP {run}: no params_final.pkl", flush=True)
            continue
        if not (d / "codol_eval.json").exists():
            (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d)
            res = pe.measures(pe.rollout(env, nets, norm, pol))
            res.update(pe.training(d))
            res["run"] = run
            (d / "codol_eval.json").write_text(json.dumps(res, indent=2))
        if shared is not None:
            runners[run] = shared
        try:
            r = cm.network(run, 0, runners, forces, base, out)
        except Exception as e:            # e.g. a network that ends no test reach (no hold state for the dynamics)
            print(f"FAILED {run}: {type(e).__name__}: {e}", flush=True)
            shared = runners.get(run, shared)
            continue
        shared = runners[run]
        (out / f"{run}.json").write_text(json.dumps(r, indent=1))
        print(f"{run}: {r['time_s']:.1f} s | repeat {r['repeat_max_abs']:.1e} | reward {r['episode_reward']:.4f} "
              f"(eval diff {r['eval_reward_diff']:.1e}) | ended {r['ended']:.3f} | t_enter {r['t_enter_ms']:.0f} | "
              f"push start {r['push_start_disp_cm']:.2f} cm hold {r['push_hold_disp_cm']:.2f} cm", flush=True)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
