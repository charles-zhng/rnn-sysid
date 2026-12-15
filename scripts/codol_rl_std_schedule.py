"""Action-noise schedule of the Codol RL pilot networks: at checkpoints along training, the median pre-sigmoid std
of the policy's sampling distribution and the variance it produces on the muscle command, before and after the go
cue, on the same 256 test reaches as scripts/codol_pilot_eval.py (deterministic rollout, steps up to each trial's
end). Writes <run_dir>/codol_std_schedule.json and prints one line per checkpoint.

    python scripts/codol_rl_std_schedule.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from codol_pilot_eval import measures, rollout          # noqa: E402

from rnn_sysid import mn_env                               # noqa: E402

STEPS = (0, 1e8, 2e8, 3e8, 5e8, 1e9, 1.5e9, 2e9, 2.5e9, 3e9)

for d in map(Path, sys.argv[1:]):
    files = {int(f.stem.split("_")[-1]): f.name for f in d.glob("params_step_*.pkl")}
    files[0] = "params_init.pkl"
    out = []
    for target in STEPS:
        step = min(files, key=lambda s: abs(s - target))
        (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d, params_file=files[step])
        m = measures(rollout(env, nets, norm, pol))
        row = dict(step=step, **{k: m[k] for k in ("std_pre_go", "std_after_go", "var_u_pre_go", "var_u_after_go",
                                                   "episode_reward", "mean_u")})
        out.append(row)
        print(d.name, json.dumps(row), flush=True)
    (d / "codol_std_schedule.json").write_text(json.dumps(out, indent=2))
