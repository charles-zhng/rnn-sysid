"""CPU tests for report/analyze_exp36.py on synthetic signatures with known answers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
import analyze_exp36 as ax  # noqa: E402

N = ax.Net
BEH = "trial-averaged kinematics and EMG"   # behavior/all, normalized squared euclidean distance
POST = "postural variability"


def sig(v, wobble=1.0):
    """Synthetic (signature, meta) with the same vector in every recording/body."""
    v = np.asarray(v, float)
    s = {f"{b}|natural|{r}|behavior/all": v for b in ("nominal", "altered") for r in (0, 1)}
    m = {f"{b}|natural|{r}": {"hand_dev_rms_mm": wobble} for b in ("nominal", "altered") for r in (0, 1)}
    return s, m


def data_for(table):
    return {(n, b): table[n] for n in table for b in ax.BODIES}


def test_parse_spec_and_tags():
    nets = ax.parse_spec("sl:base,varbody:0-1")
    assert nets == [N("sl", "base", 0), N("sl", "base", 1), N("sl", "varbody", 0), N("sl", "varbody", 1)]
    assert N("sl", "varbody", 3).tag == "gru64_varbody-sl_s3" and N("rl", "base", 0).tag == "gru64_base_s0"
    assert ax.parse_spec("rl:base", seeds=[2, 5]) == [N("rl", "base", 2), N("rl", "base", 5)]
    with pytest.raises(ValueError):
        ax.parse_spec("xx:base:0")


def test_nearest_rule_square():
    # 4 networks, seeds 0,0,1,1: each network's nearest *allowed* candidate is fixed by construction
    D = np.array([[np.inf, 0.0, 0.3, 0.2],
                  [0.0, np.inf, 0.1, 0.5],
                  [0.4, 0.2, np.inf, 0.0],
                  [0.1, 0.9, 0.0, np.inf]])
    seeds = [0, 0, 1, 1]
    assert ax.nearest(D, seeds, seeds).tolist() == [3, 2, 1, 0]   # the 0.0 same-seed entries are never chosen
    r = ax.score(D, ["x", "x", "y", "y"], ["x", "x", "y", "y"], seeds, seeds)
    assert (r["correct"], r["n"]) == (0, 4)


def test_same_seed_exclusion_across_algorithms():
    test = [N("rl", "base", 0)]
    cand = [N("sl", "varbody", 0),   # identical signature, other label: nearest unless excluded
            N("rl", "base", 1),      # close, same label
            N("rl", "varbody", 1)]   # far, other label
    table = {test[0]: sig([1.0, 0.0]), cand[0]: sig([1.0, 0.0]), cand[1]: sig([0.9, 0.1]), cand[2]: sig([-1.0, 0.0])}
    res = ax.analyze(test, cand, "condition", data_for(table), measures=[BEH], bodies=["same"])
    r = res["scores"]["same"][BEH]
    assert r["nearest"] == ["gru64_base_s1"] and (r["correct"], r["n"]) == (1, 1)
    # the excluded candidate really would have been nearest
    D = np.array([[ax.distance(table[test[0]][0], table[c][0], "nominal", "natural", "behavior/all") for c in cand]])
    assert np.argmin(D) == 0
    # and with label = algorithm the same-seed supervised network is still excluded
    res = ax.analyze(test, cand, "algorithm", data_for(table), measures=[BEH], bodies=["same"])
    assert res["scores"]["same"][BEH]["nearest"] == ["gru64_base_s1"]


def test_rectangular_sets_and_posture():
    # 2 supervised test networks vs 4 RL candidates; labels = condition
    test = [N("sl", "base", 0), N("sl", "varbody", 1)]
    cand = [N("rl", "base", 1), N("rl", "base", 2), N("rl", "varbody", 0), N("rl", "varbody", 2)]
    table = {test[0]: sig([1, 0], 1.0), test[1]: sig([0, 1], 5.0),
             cand[0]: sig([1, 0.05], 1.1), cand[1]: sig([1, 0.3], 1.4),
             cand[2]: sig([0, 1.0], 5.0), cand[3]: sig([0.2, 1], 4.0)}
    res = ax.analyze(test, cand, "condition", data_for(table), measures=[BEH, POST], bodies=["same", "inertia x2"])
    for body in ("same", "inertia x2"):
        b = res["scores"][body][BEH]
        # test 0 (seed 0): nearest is rl base s1; test 1 (seed 1): rl varbody s0 is identical but rl base s1 is
        # excluded by seed anyway, nearest allowed is rl varbody s0
        assert b["nearest"] == ["gru64_base_s1", "gru64_varbody_s0"] and (b["correct"], b["n"]) == (2, 2)
        p = res["scores"][body][POST]
        assert p["nearest"] == ["gru64_base_s1", "gru64_varbody_s0"] and p["correct"] == 2
        assert p["pct"] == 100.0


def test_missing_signature_excludes_pair():
    test = [N("rl", "base", 0)]
    cand = [N("rl", "varbody", 1), N("rl", "base", 2)]
    s_bad, m = sig([1, 0])
    s_bad = {k: v for k, v in s_bad.items() if "|1|" not in k}   # candidate lacks the nominal recording 1
    table = {test[0]: sig([1, 0]), cand[0]: (s_bad, m), cand[1]: sig([0, 1])}
    r = ax.analyze(test, cand, "condition", data_for(table), measures=[BEH], bodies=["same"])["scores"]["same"][BEH]
    assert r["nearest"] == ["gru64_base_s2"]


@pytest.mark.parametrize("k,n", [(0, 8), (3, 8), (8, 8), (20, 32), (32, 32)])
def test_binomial_interval(k, n):
    lo, hi = ax.clopper_pearson(k, n)
    ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    assert np.allclose([lo, hi], [ref.low, ref.high], atol=1e-9)
    assert lo <= k / n <= hi
    if k == 0:
        assert lo == 0 and np.isclose(hi, 1 - 0.025 ** (1 / n))


def test_files_missing_and_run(tmp_path):
    sigdir, e19 = tmp_path / "sig", tmp_path / "exp19"
    nets = [N("rl", c, s) for c in ("base", "varbody") for s in range(3)]
    vec = {"base": [1.0, 0.0], "varbody": [0.0, 1.0]}
    for n in nets:
        for d in (sigdir, e19 / "inertia0.75" / "sig", e19 / "inertia2" / "sig"):
            d.mkdir(parents=True, exist_ok=True)
            if n == N("rl", "varbody", 2) and "inertia2" in str(d):
                continue  # one test network lacks one body
            s, m = sig(np.array(vec[n.cond]) + 0.01 * n.seed)
            np.savez(d / f"{n.tag}.npz", **s)
            (d / f"{n.tag}_meta.json").write_text(json.dumps(m))
    miss = ax.missing_files(nets, nets, sigdir, e19)
    assert list(miss) == ["gru64_varbody_s2"] and miss["gru64_varbody_s2"][0].endswith("inertia2/sig/gru64_varbody_s2.npz")
    with pytest.raises(SystemExit):
        ax.run("t", nets, nets, "condition", "t", False, {}, sigdir, e19, tmp_path / "figs", tmp_path / "out")
    data = {(n, b): ax.load(n, b, sigdir, e19) for n in nets for b in ax.BODIES}
    assert data[(N("rl", "varbody", 2), "inertia x2")] is None and data[(N("rl", "varbody", 2), "same")] is not None
    res = ax.analyze(nets, nets, "condition", data, measures=[BEH, POST])
    assert res["scores"]["same"][BEH]["n"] == 6 and res["scores"]["inertia x2"][BEH]["n"] == 5
    assert res["scores"]["same"][BEH]["correct"] == 6
    ax.plot(res, "test", tmp_path / "fig", 0.5)
    assert (tmp_path / "fig.png").stat().st_size > 0 and (tmp_path / "fig.pdf").stat().st_size > 0
