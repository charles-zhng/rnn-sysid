"""Check: true linearized controller (A*, B*, R*) in the nonlinear arm vs the GRU itself."""
import sys, time
import numpy as np
sys.path.insert(0, "experiments")
import exp3_arm as e3a
from rnn_sysid import hybrid, arm, armexp
from rnn_sysid import evaluate as ev

size, seed = int(sys.argv[1]), int(sys.argv[2])
t = time.time()
S = e3a.setup(size, seed, 0, 0.0)
n, ops, y_eq = S["n"], S["ops"], S["y_eq"]
T = 80
F, Cc, nd = hybrid.test_perturbations(T)
for body, kw in [("orig", {}), ("damp1", {"damping": 1.0}), ("inert1.5", {"inertia_scale": 1.5})]:
    sysb = S["sys"] if not kw else S["sys"].with_body(**kw)
    tru = hybrid.gru_response(sysb, y_eq, T, F, Cc)
    roll = hybrid.make_hybrid_rollout(sysb.env, T, n, n, 1, y_eq[n:])
    P = hybrid.pad_params(ops["A"], ops["B"], np.eye(n), ops["R"][None], ops["obs_eq"][arm.SENS], ops["u_eq"], n, n, 1)
    base = roll(P, np.zeros_like(F), np.zeros_like(Cc))
    out = roll(P, F, Cc)
    hand = np.asarray(out["finger"] - base["finger"]); hh = np.asarray(out["y"] - base["y"])
    sl = slice(20, 60)
    for nm, idx in (("force", slice(0, nd)), ("cursor", slice(nd, 2 * nd))):
        print(body, nm, "hand nRMSE", round(float(ev.nrmse(hand[idx, sl], tru["hand"][idx, sl])), 3),
              "neural nRMSE", round(float(ev.nrmse(hh[idx, sl], tru["h"][idx, sl])), 3),
              "peak hand mm", round(1000 * float(np.abs(tru["hand"][idx]).max()), 2), flush=True)
print("time", time.time() - t)
