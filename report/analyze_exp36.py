"""Exp 36: does the nearest-network comparison of exp_33 come out differently for RL and supervised networks?

Each test network in turn is assigned to the group of its nearest candidate network (the model set) under each
measure; candidates with the test network's seed are excluded whatever their algorithm or condition (RL seed s and
supervised seed s start from the same weights). Test network: recorded on an altered body or on a second recording
of the nominal body; candidates: first nominal recording. Measures and distances as in report/analyze_exp33.py
(its out-of-library block is not carried over).

Networks are given as ALG:COND[,COND...]:SEEDS, e.g. rl:base,varbody:0-15 (ALG rl or sl; sl adds "-sl" to the
run name). Examples:
  python report/analyze_exp36.py --preset a                        # RL: base vs varbody-u300
  python report/analyze_exp36.py --preset a b c_sl_rl c_rl_sl d_all d_base d_varbody --seeds 0-15
  python report/analyze_exp36.py --name custom --test sl:base:0-15 --cand rl:base,varbody:0-15 --label condition
  python report/analyze_exp36.py --name noise_rl_or_sl --test sl:base-noise:0-15 --cand rl:base:0-15 sl:base:0-15 \
      --label algorithm --assigned-to rl --title Supervised_networks_trained_under_command_noise
--assigned-to GROUP scores the percent of test networks assigned to GROUP instead of to their own group; underscores
in --title become spaces (spaces cannot pass through the sbatch ARGS variable).
Writes results/motornet/exp36/<name>.json and report/exp36_figs/<name>.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.stats import beta, binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import exp5_discrimination as e5  # noqa: E402

SIG = ROOT / "results" / "motornet" / "exp5_discrimination" / "sig"
EXP19 = ROOT / "results" / "motornet" / "exp19_bodies"
OUT = ROOT / "results" / "motornet" / "exp36"
FIGS = ROOT / "report" / "exp36_figs"

# measure key (as in analyze_exp33.MEAS) -> (recording condition, signature name, plain label)
MEAS = {
    "kinematic + EMG perturbation response": ("force", "pert_behavior/post", "push response: hand movement + EMG"),
    "feedback kernel (IV)": ("force", "ctrl_emg_iv/post", "sensory-to-EMG feedback filter (fit using pushes)"),
    "feedback kernel (least squares)": ("force", "ctrl_emg_ols/post", "sensory-to-EMG feedback filter (plain regression)"),
    "neural perturbation response": ("force", "pert_neural/post", "push response: neural activity"),
    "trial-averaged kinematics and EMG": ("natural", "behavior/all", "average reach: hand movement + EMG"),
    "representational geometry": ("natural", "geometry/all", "neural activity patterns (geometry)"),
    "DSA": ("natural", "DSA/all", "neural dynamics (DSA)"),
    "InputDSA, natural": ("natural", "InputDSA_A/all", "neural dynamics with sensory input (InputDSA)"),
    "InputDSA, with pushes": ("force", "InputDSA_A/all", "neural dynamics with sensory input (InputDSA), pushes"),
    "InputDSA input response, natural": ("natural", "InputDSA_irf/all", "neural response to sensory input (InputDSA)"),
    "InputDSA input response, with pushes": ("force", "InputDSA_irf/all",
                                             "neural response to sensory input (InputDSA), pushes"),
    "postural variability": ("natural", None, "hand wobble while holding"),
}
# test-network recording: (label, signature source: None = exp5 file, else exp19 body folder, body key in the file)
BODIES = {"same": ("same arm,\nsecond recording", None, "nominal"),
          "inertia x0.75": ("lighter arm\n(inertia \u00d70.75)", "inertia0.75", "altered"),
          "inertia x1.5": ("heavier arm\n(inertia \u00d71.5)", None, "altered"),
          "inertia x2": ("heavier arm\n(inertia \u00d72)", "inertia2", "altered")}
COND_LABEL = {"base": "trained on one body", "varbody": "trained on varied bodies",
              "base-noise": "trained on one body, noisy commands"}
ALG_LABEL = {"rl": "RL", "sl": "supervised"}

# The RL varied-body set of task 1 is the whole-episode PPO set (user decision 2026-11-25): runs
# `varbody__s*_t4u300mb32_6e9`, recorded under the set name varbody-u300. The earlier, under-trained RL set
# (`varbody__s*`, set name varbody) is kept on disk; its results are in results/motornet/exp36/*_first_rl_set.json.
PRESETS = {  # name -> (test specs, candidate specs or None = same as test, label, title)
    "a": (["rl:base,varbody-u300"], None, "condition", "RL networks"),
    "b": (["sl:base,varbody"], None, "condition", "Supervised networks"),
    "c_sl_rl": (["sl:base,varbody"], ["rl:base,varbody-u300"], "condition",
                "Supervised networks matched to an RL model set"),
    "c_rl_sl": (["rl:base,varbody-u300"], ["sl:base,varbody"], "condition",
                "RL networks matched to a supervised model set"),
    "d_all": (["rl:base,varbody-u300", "sl:base,varbody"], None, "algorithm", "All networks"),
    "d_base": (["rl:base", "sl:base"], None, "algorithm", "Networks trained on one body"),
    "d_varbody": (["rl:varbody-u300", "sl:varbody"], None, "algorithm", "Networks trained on varied bodies"),
}
COND_GROUP = {"varbody-u300": "varbody"}   # the whole-episode RL set counts as the varied-body condition


class Net(NamedTuple):
    alg: str
    cond: str
    seed: int

    @property
    def tag(self):
        return e5.tag_of(64, self.cond + ("-sl" if self.alg == "sl" else ""), self.seed)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def parse_spec(spec, seeds=None):
    """'rl:base,varbody:0-3' -> [Net]; the seed field may be left out when `seeds` is given."""
    f = spec.split(":")
    if f[0] not in ALG_LABEL or len(f) not in (2, 3) or (len(f) == 2 and seeds is None):
        raise ValueError(f"bad network spec {spec!r}; expected ALG:COND[,COND]:SEEDS with ALG in rl/sl")
    sd = parse_seeds(f[2]) if len(f) == 3 else seeds
    return [Net(f[0], c, s) for c in f[1].split(",") for s in sd]


def label_of(net, label):
    return COND_GROUP.get(net.cond, net.cond) if label == "condition" else net.alg


# ---------------------------------------------------------------------------------------------------------------
# distances (same functions as analyze_exp33.dist / exp14_factorial.dist)
# ---------------------------------------------------------------------------------------------------------------
_CD = None


def distance(sa, sb, body_key, cond, name):
    """Test signature dict sa recorded on body_key (recording 0) vs candidate sb (nominal, recording 1).
    NaN when either signature is missing (a failed fit in the recording)."""
    global _CD
    ka, kb = f"{body_key}|{cond}|0|{name}", f"nominal|{cond}|1|{name}"
    if ka not in sa or kb not in sb:
        return np.nan
    A, B = sa[ka], sb[kb]
    fam = name.split("/")[0]
    if fam == "InputDSA_A":
        if _CD is None:
            from DSA.simdist_controllability import ControllabilitySimilarityTransformDist
            _CD = ControllabilitySimilarityTransformDist(score_method="euclidean", compare="joint")
        return float(_CD.fit_score(A, B, sa[ka.replace("InputDSA_A", "InputDSA_B")], sb[kb.replace("InputDSA_A", "InputDSA_B")]))
    if fam == "InputDSA_irf":
        return e5.d_kernel_neural(A, B)
    if fam in ("pert_neural", "geometry"):
        return e5.d_cka(A, B)
    if fam == "DSA":
        return e5.d_eig_wasserstein(A, B)
    return e5.d_euclid(A, B)


def posture_distance(ma, mb, body_key):
    try:
        return abs(ma[f"{body_key}|natural|0"]["hand_dev_rms_mm"] - mb["nominal|natural|1"]["hand_dev_rms_mm"])
    except KeyError:
        return np.nan


# ---------------------------------------------------------------------------------------------------------------
# assignment rule and interval
# ---------------------------------------------------------------------------------------------------------------

def nearest(D, test_seeds, cand_seeds):
    """Index of the nearest allowed candidate per test network (-1 if none): candidates with the test network's
    seed and non-finite distances are excluded."""
    D = np.where(np.asarray(test_seeds)[:, None] != np.asarray(cand_seeds)[None, :], D, np.nan)
    D = np.where(np.isfinite(D), D, np.inf)
    j = np.argmin(D, 1)
    return np.where(np.isfinite(D[np.arange(len(D)), j]), j, -1)


def clopper_pearson(k, n):
    """Exact 95 % binomial interval (fractions)."""
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def score(D, test_lab, cand_lab, test_seeds, cand_seeds, assigned_to=None):
    """Hits = test networks whose nearest candidate is in their own group, or in group `assigned_to` if given."""
    j = nearest(D, test_seeds, cand_seeds)
    ok = j >= 0
    hits = np.asarray(cand_lab)[j[ok]] == (np.asarray(test_lab)[ok] if assigned_to is None else assigned_to)
    k, n = int(hits.sum()), int(ok.sum())
    chance = 1 / len(set(cand_lab))
    return {"correct": k, "n": n, "pct": 100 * k / n if n else np.nan,
            "ci95_pct": [100 * x for x in clopper_pearson(k, n)] if n else [np.nan, np.nan],
            "p_binom_vs_chance": float(binomtest(k, n, chance, alternative="greater").pvalue) if n else np.nan,
            "nearest": [int(x) for x in j]}


# ---------------------------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------------------------

def body_paths(net, body, sig=None, exp19=None):
    sig, exp19 = sig or SIG, exp19 or EXP19
    folder = BODIES[body][1]
    d = sig if folder is None else exp19 / folder / "sig"
    return d / f"{net.tag}.npz", d / f"{net.tag}_meta.json"


def missing_files(test, cand, sig=None, exp19=None):
    """{network tag: [missing paths]} for every file the analysis reads."""
    need = {}
    for n in dict.fromkeys(test + cand):
        need.setdefault(n.tag, []).extend(body_paths(n, "same", sig, exp19))
    for n in dict.fromkeys(test):
        for b in ("inertia x0.75", "inertia x2"):
            need[n.tag].extend(body_paths(n, b, sig, exp19))
    return {t: [str(p) for p in ps if not p.exists()] for t, ps in need.items() if any(not p.exists() for p in ps)}


def load(net, body, sig=None, exp19=None):
    """(signature dict, meta dict) for a test network on `body` (exp19 bodies are merged over the exp5 file), or None."""
    p, m = body_paths(net, "same", sig, exp19)
    if not (p.exists() and m.exists()):
        return None
    s, meta = dict(np.load(p)), json.loads(m.read_text())
    if BODIES[body][1] is not None:
        p, m = body_paths(net, body, sig, exp19)
        if not (p.exists() and m.exists()):
            return None
        s.update(np.load(p)); meta.update(json.loads(m.read_text()))
    return s, meta


# ---------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------

def analyze(test, cand, label, data, measures=None, bodies=None, cache=None, assigned_to=None):
    """data[(net, body)] -> (sig, meta) or None. Returns {body: {measure: score dict}} plus the network lists used."""
    measures, bodies, cache = measures or list(MEAS), bodies or list(BODIES), {} if cache is None else cache
    cand = [c for c in cand if data.get((c, "same")) is not None]
    out = {"candidates": [c.tag for c in cand], "test_networks": {}, "scores": {}}
    for body in bodies:
        bkey = BODIES[body][2]
        tst = [t for t in test if data.get((t, body)) is not None]
        out["test_networks"][body] = [t.tag for t in tst]
        out["scores"][body] = {}
        for m in measures:
            cond, name, _ = MEAS[m]
            D = np.full((len(tst), len(cand)), np.nan)
            for i, a in enumerate(tst):
                for j, b in enumerate(cand):
                    if a.seed == b.seed:
                        continue  # excluded anyway; skip the computation
                    key = (a.tag, b.tag, body, m)
                    if key not in cache:
                        (sa, ma), (sb, mb) = data[(a, body)], data[(b, "same")]
                        cache[key] = posture_distance(ma, mb, bkey) if name is None else distance(sa, sb, bkey, cond, name)
                    D[i, j] = cache[key]
            r = score(D, [label_of(t, label) for t in tst], [label_of(c, label) for c in cand],
                      [t.seed for t in tst], [c.seed for c in cand], assigned_to)
            r["nearest"] = [cand[j].tag if j >= 0 else None for j in r["nearest"]]
            out["scores"][body][m] = r
            print(f"{body:14s} {m:40s} {r['correct']:3d}/{r['n']:<3d} {r['pct']:5.1f} %  "
                  f"CI [{r['ci95_pct'][0]:.0f}, {r['ci95_pct'][1]:.0f}]", flush=True)
    return out


def plot(res, title, path, chance, group="the correct group"):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "pdf.fonttype": 42})
    bodies = list(res["scores"])
    first = res["scores"][bodies[0]]
    order = sorted(first, key=lambda m: (np.nan_to_num(first[m]["pct"], nan=-1), m))  # best at the top
    fig, axes = plt.subplots(1, len(bodies), figsize=(7.2, 0.24 * len(order) + 1.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, body in zip(axes, bodies):
        sc = res["scores"][body]
        y = np.arange(len(order))
        pct = np.array([sc[m]["pct"] for m in order], float)
        lo = np.array([sc[m]["ci95_pct"][0] for m in order], float)
        hi = np.array([sc[m]["ci95_pct"][1] for m in order], float)
        ax.axvline(100 * chance, color="0.5", ls="--", lw=0.8, label="random chance")
        ax.errorbar(pct, y, xerr=[pct - lo, hi - pct], fmt="o", color="#1f4e79", ms=3.5, lw=1, capsize=0)
        ax.set_xlim(-3, 103); ax.set_xticks([0, 50, 100]); ax.set_ylim(-0.6, len(order) - 0.4)
        ns = sorted({sc[m]["n"] for m in order})
        ax.set_title(f"{BODIES[body][0]}\n(n = {', '.join(map(str, ns))})", fontsize=8)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(order)), [MEAS[m][2] for m in order])
    fig.supxlabel(f"% of test networks assigned to {group} (bars: 95 % interval)", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def run(name, test, cand, label, title, allow_missing, cache, sig=None, exp19=None, figs=None, out=None,
        assigned_to=None):
    missing = missing_files(test, cand, sig, exp19)
    if missing:
        print(f"[{name}] missing signature files for {len(missing)} networks:")
        for t, ps in missing.items():
            print(f"  {t}: " + ", ".join(Path(p).relative_to(ROOT).as_posix() if p.startswith(str(ROOT)) else p for p in ps))
        if not allow_missing:
            sys.exit(f"[{name}] stopping; rerun with --allow-missing to analyse the networks that exist")
    data = {(n, b): load(n, b, sig, exp19) for n in dict.fromkeys(test + cand) for b in BODIES}
    if not any(data[(n, "same")] for n in test) or len({label_of(c, label) for c in cand if data[(c, "same")]}) < 2:
        sys.exit(f"[{name}] nothing to analyse: no recorded test networks, or fewer than two groups among the candidates")
    groups = sorted({label_of(c, label) for c in cand})
    if assigned_to is not None and assigned_to not in groups:
        sys.exit(f"[{name}] --assigned-to {assigned_to!r} is not a candidate group ({', '.join(groups)})")
    res = analyze(test, cand, label, data, cache=cache, assigned_to=assigned_to)
    ntest = len(res["test_networks"]["same"])
    chance = 1 / len(groups)
    names = ALG_LABEL if label == "algorithm" else COND_LABEL
    full_title = (f"{title}: {' vs '.join(names.get(g, g) for g in groups)}\n{ntest} test networks; model set of "
                  f"{len(res['candidates'])}, excluding networks with the test network's seed")
    res.update(name=name, label=label, title=title, assigned_to=assigned_to, chance_pct=100 * chance,
               missing=missing, test_spec=[t.tag for t in test], cand_spec=[c.tag for c in cand],
               rule="nearest candidate, same seed excluded; test = altered body or second recording, candidates = nominal recording 1")
    out, figs = out or OUT, figs or FIGS
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    group = "the correct group" if assigned_to is None else f"the {names.get(assigned_to, assigned_to)} group"
    plot(res, full_title, figs / name, chance, group)
    print(f"[{name}] wrote {out / f'{name}.json'} and {figs / name}.{{pdf,png}}; n test = {ntest}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", nargs="+", choices=list(PRESETS), help="named analyses (a)-(d)")
    ap.add_argument("--seeds", default="0-15", help="seeds for presets and for specs without a seed field")
    ap.add_argument("--test", nargs="+", help="test networks, ALG:COND[,COND]:SEEDS (repeatable)")
    ap.add_argument("--cand", nargs="+", help="candidate networks (model set); default = the test networks")
    ap.add_argument("--label", choices=("condition", "algorithm"), default="condition")
    ap.add_argument("--name", help="output name for a custom analysis")
    ap.add_argument("--title", default="", help="figure title; underscores become spaces")
    ap.add_argument("--assigned-to", metavar="GROUP",
                    help="score the percent of test networks assigned to this group (e.g. rl) instead of their own")
    ap.add_argument("--suffix", default="", help="appended to output names (e.g. _pilot)")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    seeds = parse_seeds(a.seeds)
    jobs = []
    for p in a.preset or []:
        t, c, lab, title = PRESETS[p]
        jobs.append((p, t, c, lab, title))
    if a.test:
        if not a.name:
            ap.error("--name is required with --test")
        jobs.append((a.name, a.test, a.cand, a.label, a.title.replace("_", " ") or a.name))
    if not jobs:
        ap.error("give --preset or --test")
    cache = {}
    for name, t, c, lab, title in jobs:
        test = [n for s in t for n in parse_spec(s, seeds)]
        cand = [n for s in (c or t) for n in parse_spec(s, seeds)]
        run(name + a.suffix, test, cand, lab, title, a.allow_missing, cache, assigned_to=a.assigned_to)


if __name__ == "__main__":
    main()
