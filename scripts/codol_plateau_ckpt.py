"""Second plateau check for the Codol sets, on the fixed 256 test reaches of scripts/codol_pilot_eval.py: episode
reward of the checkpoint at 80 % of training (supervised params_step_<0.8 x updates>.pkl, RL params_milestone_80.pkl) against
the final one, plateau_ckpt_pct = 100 (R_final - R_80) / |R_80| (positive = still improving). Adds the fields
ckpt80_episode_reward and plateau_ckpt_pct to <run_dir>/codol_eval.json.

    python scripts/codol_plateau_ckpt.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from codol_pilot_eval import measures, rollout          # noqa: E402

from rnn_sysid import mn_env                               # noqa: E402

for d in map(Path, sys.argv[1:]):
    if (d / "params_milestone_80.pkl").exists():
        f80 = "params_milestone_80.pkl"
    else:   # supervised: the checkpoint at 80 % of the run's updates
        f80 = "params_step_%d.pkl" % int(0.8 * json.loads((d / "config.json").read_text())["trainer"]["updates"])
    (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d, params_file=f80)
    r80 = measures(rollout(env, nets, norm, pol))["episode_reward"]
    res = json.loads((d / "codol_eval.json").read_text())
    res.update(ckpt80_file=f80, ckpt80_episode_reward=r80,
               plateau_ckpt_pct=100 * (res["episode_reward"] - r80) / abs(r80))
    (d / "codol_eval.json").write_text(json.dumps(res, indent=2))
    print(d.name, f80, round(r80, 4), round(res["episode_reward"], 4), round(res["plateau_ckpt_pct"], 2), flush=True)
