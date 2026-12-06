"""Evolutionary algorithm that evolves a prebunking policy.

Genome: a weight vector w (one weight per structural feature in model.FEATURE_NAMES).
Phenotype: the policy "prebunk the BUDGET users with the highest score X @ w".
Fitness: mean reach of the misinformation (lower is better) over several training
networks x several stochastic runs. Training networks and random seeds are
re-drawn every generation (common to the whole population within a generation),
so the policy must work on networks it has not seen rather than memorise one.

Operators: tournament selection (size 3), blend crossover, Gaussian mutation,
elitism (best E kept unchanged, but re-evaluated each generation).
"""
import numpy as np
import model


def evaluate(w, nets, runs, seed, budget=model.BUDGET):
    pol = model.policy_weights(w)
    reach = []
    for j, inst in enumerate(nets):
        rng = np.random.default_rng([seed, j])          # common random numbers
        mask = pol(inst, budget, runs, rng)
        reach.append(model.simulate(inst, mask, runs, rng)["reach"].mean())
    return float(np.mean(reach))


def evolve(seed, pop_size=24, generations=30, n_train_nets=3, runs=40,
           elite=2, sigma=0.3, p_cx=0.7, net_kind="holme_kim", log=print):
    rng = np.random.default_rng(seed)
    F = len(model.FEATURE_NAMES)
    pop = rng.normal(0, 1, (pop_size, F))
    history = []
    for gen in range(generations):
        nets = [model.make_instance(rng, net_kind) for _ in range(n_train_nets)]
        gseed = int(rng.integers(2**31))
        fit = np.array([evaluate(w, nets, runs, gseed) for w in pop])
        order = np.argsort(fit)
        pop, fit = pop[order], fit[order]
        history.append({"gen": gen, "best": float(fit[0]), "mean": float(fit.mean()),
                        "best_w": (pop[0] / np.linalg.norm(pop[0])).tolist()})
        log(f"  seed {seed} gen {gen:2d}  best {fit[0]:.3f}  mean {fit.mean():.3f}")
        children = [pop[i].copy() for i in range(elite)]
        while len(children) < pop_size:
            def tour():
                c = rng.choice(pop_size, 3, replace=False)
                return pop[c.min()]          # population is sorted: lowest index = fittest
            a, b = tour(), tour()
            if rng.random() < p_cx:
                u = rng.uniform(-0.25, 1.25, F)   # BLX-style blend
                child = a + u * (b - a)
            else:
                child = a.copy()
            child += rng.normal(0, sigma, F)
            child /= max(np.linalg.norm(child), 1e-9)   # only direction matters for ranking
            children.append(child)
        pop = np.array(children)
    best = pop[0] / np.linalg.norm(pop[0])
    return best, history
