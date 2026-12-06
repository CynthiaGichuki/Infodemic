"""Full experiment: evolve prebunking policies, then compare against the random
baseline (and a degree heuristic for reference) on held-out networks.

Usage:  python experiment.py            (full run, ~15 min on 4 cores)
        python experiment.py --quick    (smoke test)
Outputs go to results/ : results.json, test_reach.csv and figures.
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from scipy import stats
import model, ea

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_ea(args):
    seed, kw = args
    best, hist = ea.evolve(seed, log=lambda *_: None, **kw)
    return seed, best.tolist(), hist


def test_on(kind, n_nets, runs, policies, seed, budget=model.BUDGET):
    """Mean reach per (policy, test network). Same networks and seeds for every policy."""
    rng = np.random.default_rng(seed)
    nets = [model.make_instance(rng, kind) for _ in range(n_nets)]
    res = {name: {"reach": [], "peak": [], "reach_sd": [], "exposed": []} for name in policies}
    for j, inst in enumerate(nets):
        for name, pol in policies.items():
            r = np.random.default_rng([seed, j])        # identical randomness across policies
            m = pol(inst, budget, runs, r)
            s = model.simulate(inst, m, runs, r)
            res[name]["reach"].append(float(s["reach"].mean()))
            res[name]["reach_sd"].append(float(s["reach"].std()))
            res[name]["peak"].append(float(s["curve"].max()))
            res[name]["exposed"].append(float(s["exposed"].mean()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        n_ea, kw, n_test, test_runs = 2, dict(pop_size=8, generations=3, runs=10), 3, 20
    else:
        n_ea, kw, n_test, test_runs = 10, dict(pop_size=24, generations=30, runs=40), 30, 200
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # 1. independent evolutionary runs
    with Pool() as p:
        ea_out = sorted(p.map(run_ea, [(s, kw) for s in range(n_ea)]))
    print(f"evolution done in {time.time()-t0:.0f}s")
    weights = {s: w for s, w, _ in ea_out}

    # 2. evaluation on unseen networks
    policies = {"none": model.policy_none, "random": model.policy_random,
                "degree": model.policy_degree,
                "susceptible": model.policy_susceptible}
    for s, w in weights.items():
        policies[f"evolved_{s}"] = model.policy_weights(w)
    test = {}
    for kind, seed in [("holme_kim", 1001), ("barabasi_albert", 1002), ("watts_strogatz", 1003)]:
        test[kind] = test_on(kind, n_test, test_runs, policies, seed)
        print(f"tested on {kind} ({time.time()-t0:.0f}s)")

    # 3. budget sweep on the training network type (best EA run by training fitness)
    best_seed = min(ea_out, key=lambda e: e[2][-1]["best"])[0]
    sweep = {}
    for b in [10, 25, 50, 75, 100, 150]:
        sp = {k: policies[k] for k in ["none", "random", "degree", "susceptible", f"evolved_{best_seed}"]}
        r = test_on("holme_kim", max(3, n_test // 3), test_runs // 2, sp, 2000 + b, budget=b)
        sweep[b] = {k: float(np.mean(v["reach"])) for k, v in r.items()}
    print(f"budget sweep done ({time.time()-t0:.0f}s)")

    # 3b. regular information (PyCX SIR) vs misinformation, no intervention
    rng = np.random.default_rng(3000)
    cmp = {"regular": {"reach": [], "t10": [], "steps": []}, "misinfo": {"reach": [], "t10": [], "steps": []}}
    curves = {"regular": [], "misinfo": []}
    for j in range(n_test):
        inst = model.make_instance(rng, "holme_kim")
        for name, fn in [("regular", model.simulate_regular), ("misinfo", model.simulate_misinfo)]:
            r = fn(inst, np.zeros(inst.n, bool), test_runs, np.random.default_rng([3000, j]))
            c = r["curve"]
            hit = c >= 0.10
            t10 = np.where(hit.any(0), hit.argmax(0), np.nan)
            cmp[name]["reach"] += r["reach"].tolist()
            cmp[name]["t10"] += t10.tolist()
            cmp[name]["steps"] += r["steps"].tolist()
            if j < 3:
                curves[name].append(c[:, :50].T.tolist())
    print(f"regular vs misinfo done ({time.time()-t0:.0f}s)")

    # 4. statistics: evolved (mean over EA runs) vs random, paired over test networks
    summary = {}
    for kind, res in test.items():
        ev = np.mean([res[f"evolved_{s}"]["reach"] for s in weights], axis=0)
        rnd = np.array(res["random"]["reach"]); deg = np.array(res["degree"]["reach"])
        summary[kind] = {
            "mean_reach": {k: float(np.mean(v["reach"])) for k, v in res.items()},
            "sd_reach_over_networks": {k: float(np.std(v["reach"])) for k, v in res.items()},
            "evolved_vs_random_wilcoxon_p": float(stats.wilcoxon(ev, rnd).pvalue) if len(ev) > 5 else None,
            "evolved_vs_degree_wilcoxon_p": float(stats.wilcoxon(ev, deg).pvalue) if len(ev) > 5 else None,
            "evolved_run_means": [float(np.mean(res[f"evolved_{s}"]["reach"])) for s in weights],
        }
    out = {"params": {k: getattr(model, k) for k in
                      ["N", "M_EDGES", "P_TRIAD", "P_INF_TRUE", "P_REC", "PHI_MAX", "N_SEEDS", "BUDGET"]},
           "ea_params": kw, "features": model.FEATURE_NAMES,
           "weights": weights, "history": {s: h for s, _, h in ea_out},
           "test": test, "summary": summary, "budget_sweep": sweep, "best_seed": best_seed,
           "regular_vs_misinfo": cmp, "example_curves": curves,
           "test_networks": n_test, "test_runs_per_network": test_runs}
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT, "test_reach.csv"), "w") as f:
        f.write("network_type,net_index,policy,mean_reach,sd_reach,mean_exposed\n")
        for kind, res in test.items():
            for pol, v in res.items():
                for j in range(len(v["reach"])):
                    f.write(f"{kind},{j},{pol},{v['reach'][j]:.4f},{v['reach_sd'][j]:.4f},{v['exposed'][j]:.4f}\n")
    print(json.dumps(summary, indent=1))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
