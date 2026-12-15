"""Fixed-test learning curve of supervised Codol runs: episode reward and fraction of reaches that end, on the 256
test reaches of scripts/codol_pilot_eval.py, at every EVERY-th saved checkpoint (params_step_<k>.pkl) and the final
one. Writes <run_dir>/codol_ckpt_curve.json and prints one line per run with the best checkpoint.

    python scripts/codol_ckpt_curve.py EVERY RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from codol_pilot_eval import measures, rollout          # noqa: E402

from rnn_sysid import mn_env                               # noqa: E402

every = int(sys.argv[1])
for d in map(Path, sys.argv[2:]):
    steps = sorted(int(f.stem.split("_")[-1]) for f in d.glob("params_step_*.pkl"))
    rows = []
    for k in [s for s in steps if s % every == 0]:
        (norm, pol, _), nets, env, _ = mn_env.load_checkpoint(d, params_file="params_step_%d.pkl" % k)
        m = measures(rollout(env, nets, norm, pol))
        rows.append(dict(update=k, episode_reward=m["episode_reward"], ended=m["ended"]))
    (d / "codol_ckpt_curve.json").write_text(json.dumps(rows, indent=2))
    best = max(rows, key=lambda r: r["episode_reward"])
    print(json.dumps(dict(run=d.name, best=best, last=rows[-1])), flush=True)
