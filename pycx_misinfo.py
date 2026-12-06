"""Regular information vs misinformation spread with prebunking: PyCX agent model.

Adapted from PyCX abm-epidemics.py (Hiroki Sayama, https://github.com/hsayama/PyCX,
Simplified BSD licence, see LICENSE-PyCX.txt). It keeps the same
initialize/observe/update structure, agent class, synchronous updating and
S/I/R bookkeeping.

Two spreading rules on the same agents and network:

  'regular'  - REGULAR INFORMATION, the PyCX epidemics model as baseline:
               a sharing agent passes the story to each neighbour with
               probability p_inf and stops sharing with probability p_rec (SIR).
  'misinfo'  - MISINFORMATION: each agent has a random susceptibility s in [0, 1]
               and believes the story only once the NUMBER of believing
               neighbours reaches its threshold phi = max(1, ceil(PHI_MAX * (1 - s))).
               Believers share it with everyone around them (they count towards
               their neighbours' thresholds).

What we changed from abm-epidemics.py:
  1. Agents sit on a social network (contacts = friendships) instead of moving in
     2-D space and meeting within range r (Sayama 2015, sec. 16.2; PyCX net-SIS.py).
  2. The misinformation rule above (complex contagion with random susceptibility).
  3. A prebunked state (s = 3): agents prebunked before the story appears never
     believe or share it. Policies: none, random (baseline), degree, evolved.

GUI:   python pycx_misinfo.py [misinfo|regular] [none|random|degree|evolved]
model.py holds the parameters and a vectorised copy of these rules used for the
evolutionary experiments; check_equivalence.py shows both give the same results.
"""
import sys
import json
import os
import numpy as np
import networkx as nx
import model as M

n = M.N
p_inf = M.P_INF_TRUE
p_rec = M.P_REC
budget = M.BUDGET
args = sys.argv[1:] if __name__ == "__main__" else []
rule = args[0] if len(args) > 0 else "misinfo"
policy = args[1] if len(args) > 1 else "random"
rng = np.random.default_rng()

COLOURS = {0: "c", 1: "r", 2: "g", 3: "b"}   # unaware, sharing/believing, stopped, prebunked


class agent:
    def __init__(self, i, susceptibility):
        self.i = i
        self.susceptibility = susceptibility
        self.threshold = max(1, int(np.ceil(M.PHI_MAX * (1 - susceptibility))))
        self.s = 0


def load_evolved_weights():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.json")
    R = json.load(open(path))
    return np.array(R["weights"][str(R["best_seed"])])


def choose_prebunked(g, susc, policy):
    if policy == "none":
        return set()
    if policy == "random":
        return set(rng.choice(n, budget, replace=False).tolist())
    if policy == "degree":
        deg = np.array([g.degree(i) for i in range(n)], float)
        return set(np.argsort(-deg)[:budget].tolist())
    if policy == "evolved":
        X = M.node_features(g, susc)
        return set(np.argsort(-(X @ load_evolved_weights()))[:budget].tolist())
    raise ValueError(policy)


def initialize(network=None, susc=None, prebunked=None):
    global g, agents, Scount, Icount, Rcount
    g = network if network is not None else M.make_network(rng)
    susc = susc if susc is not None else M.draw_susceptibility(rng, n)
    agents = [agent(i, susc[i]) for i in range(n)]
    if prebunked is None:
        prebunked = choose_prebunked(g, susc, policy)
    for i in prebunked:
        agents[i].s = 3
    candidates = [a for a in agents if a.s == 0]
    for a in rng.choice(candidates, M.N_SEEDS, replace=False):   # PyCX: agents[0].s = 1
        a.s = 1
    Scount = [sum(a.s == 0 for a in agents)]
    Icount = [sum(a.s == 1 for a in agents)]
    Rcount = [0]


def observe():
    from pylab import subplot, cla, plot, legend, tight_layout, title
    if not hasattr(g, "pos"):
        g.pos = nx.spring_layout(g, seed=1)
    subplot(1, 2, 1)
    cla()
    nx.draw(g, pos=g.pos, node_size=8, node_color=[COLOURS[a.s] for a in agents], width=0.1)
    title(f"{rule}, prebunking: {policy}")
    subplot(1, 2, 2)
    cla()
    plot(Scount, label="Unaware")
    plot(Icount, label="Believing / sharing")
    if rule == "regular":
        plot(Rcount, label="Stopped sharing")
    legend()
    tight_layout()


def update():
    global agents, Scount, Icount, Rcount
    for a in agents:                         # decide next states (synchronous)
        a.ns = a.s
        if a.s != 0:
            continue
        nbs = [agents[j] for j in g.neighbors(a.i)]
        if rule == "regular":                # PyCX epidemics rule
            for b in nbs:
                if b.s == 1 and rng.random() < p_inf:
                    a.ns = 1
                    break
        else:                                # misinformation threshold rule
            if sum(b.s == 1 for b in nbs) >= a.threshold:
                a.ns = 1
    for a in agents:                         # apply
        if a.s == 1:
            if rule == "regular" and rng.random() < p_rec:
                a.s = 2
        else:
            a.s = a.ns
    Scount.append(sum(a.s == 0 for a in agents))
    Icount.append(sum(a.s == 1 for a in agents))
    Rcount.append(sum(a.s == 2 for a in agents))


def run_headless(network, susc, prebunked, which="misinfo", max_steps=M.MAX_STEPS):
    """One cascade without the GUI; returns the fraction of users reached."""
    global rule
    rule = which
    initialize(network, susc, prebunked)
    for _ in range(max_steps):
        before = Scount[-1]
        update()
        if not any(a.s == 1 for a in agents) or (rule == "misinfo" and Scount[-1] == before):
            break
    return sum(a.s in (1, 2) for a in agents) / n


if __name__ == "__main__":
    import pycxsimulator
    pycxsimulator.GUI().start(func=[initialize, observe, update])
