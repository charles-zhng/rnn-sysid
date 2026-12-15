"""Exp 22: closed-loop networks vs their open-loop twins (matched mean kinematics).
Rule (fixed in exp_22_openloop_twins_2026-11-02.md): class (closed / open loop) of the nearest of the 30 other
networks (own original/twin pair excluded), chance 16 of 32. Writes results/exp22_openloop.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.argv = [sys.argv[0], "8"]
import exp5_discrimination as e5  # noqa: E402
import exp14_factorial as f14  # noqa: E402

ORIG = [(64, r, s) for r in ("base", "highfb") for s in range(8)]
TWIN = [(64, "ol-" + r, s) for _, r, s in ORIG]
CLT = [(64, "cl-" + r, s) for _, r, s in ORIG]          # closed-loop control twins (same training method as TWIN)
CONTRASTS = {"original vs open-loop twin": ORIG + TWIN, "closed-loop twin vs open-loop twin": CLT + TWIN}
MEAS = {"natural": {"natural behavior": "behavior/all", "DSA": "DSA/all", "neural geometry": "geometry/all",
                    "EMG kernel, least squares (natural)": "ctrl_emg_ols/post"},
        "force": {"EMG kernel (IV)": "ctrl_emg_iv/post", "hand response": "pert_behavior/post"}}


def main():
    d5, d22 = e5.OUT / "sig", ROOT / "results" / "exp22_openloop" / "sig"
    src = lambda c: d22 if c[1].startswith(("ol-", "cl-")) else d5
    ALL = ORIG + TWIN + CLT
    sigs = {c: dict(np.load(src(c) / f"{e5.tag_of(*c)}.npz")) for c in ALL}
    meta = {c: json.loads((src(c) / f"{e5.tag_of(*c)}_meta.json").read_text()) for c in ALL}
    cls = lambda c: c[1].startswith("ol-")
    pair = lambda c: (c[1].removeprefix("ol-").removeprefix("cl-"), c[2])
    out = {}
    for cname, NETS in CONTRASTS.items():
      for body in ("nominal", "altered"):
          hd = {c: meta[c][f"{body}|natural|0"]["hand_dev_rms_mm"] for c in NETS}
          hd_lib = {c: meta[c]["nominal|natural|1"]["hand_dev_rms_mm"] for c in NETS}
          out[f"{cname}|hand_dev_mm|{body}|closed"] = float(np.median([hd[c] for c in NETS[:16]]))
          out[f"{cname}|hand_dev_mm|{body}|open"] = float(np.median([hd[c] for c in NETS[16:]]))
          rules = {f"{m}": (lambda a, b, cond=cond, k=k: f14.dist(sigs, a, b, body, cond, k)) for cond, ms in MEAS.items() for m, k in ms.items()}
          rules["hand variability (natural)"] = lambda a, b: abs(hd[a] - hd_lib[b])
          for m, dist in rules.items():
              hits = [int(cls(min((dist(a, b), b) for b in NETS if pair(b) != pair(a))[1]) == cls(a)) for a in NETS]
              out[f"{cname}|{body}|{m}"] = {"all": sum(hits), "closed": sum(hits[:16]), "open": sum(hits[16:]), "hits": hits}
              print(cname, body, m, sum(hits), "of 32", flush=True)
    for tag, suf in (("open", ""), ("closed", "_cl")):
        chk = [json.loads((ROOT / "checkpoints" / "openloop" / f"gru64_{r}_s{s}{suf}_check.json").read_text()) for _, r, s in ORIG]
        for k in chk[0]:
            out[f"twin_check|{tag}|{k}"] = [float(np.min([c[k] for c in chk])), float(np.median([c[k] for c in chk])), float(np.max([c[k] for c in chk]))]
            print(tag, k, out[f"twin_check|{tag}|{k}"])
    (ROOT / "results" / "exp22_openloop.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
