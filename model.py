"""Fast (vectorised) versions of the two models in pycx_misinfo.py.

1. REGULAR INFORMATION (baseline spread model): the PyCX abm-epidemics SIR model
   (H. Sayama, https://github.com/hsayama/PyCX) moved onto a social network, as in
   Sayama (2015, sec. 16.2) and PyCX net-SIS.py. Every sharing user passes the
   story to each friend with probability P_INF_TRUE per step and stops sharing
   with probability P_REC per step.

2. MISINFORMATION (complex contagion with random susceptibility): every user i
   gets a random susceptibility s_i ~ U(0, 1). It sets how many believing
   friends they need before they believe the story themselves:
       threshold phi_i = max(1, ceil(PHI_MAX * (1 - s_i)))
   (very susceptible users believe after one believing friend; resistant users
   need up to 4). A user who believes shares it with all their friends, so they
   count towards those friends' thresholds. Belief is not lost during a cascade.
   Updates are synchronous; the cascade ends when nobody new believes.
   This is a linear-threshold model with a count threshold, as in the npj
   Complexity (2025) paper in the project folder, and a generalisation of
   the network majority rule in Sayama (2015, sec. 16.2).

Prebunking: a prebunked user never believes or shares the false story.
Many independent cascades run at once as columns of a matrix.
"""
import numpy as np
import networkx as nx
import scipy.sparse as sp

# ---------------- parameters (reasons in PARAMETERS.md) ----------------
N = 1000            # users (PyCX abm-epidemics; Tambuscio et al. 2015)
M_EDGES = 3         # Holme-Kim edges per new node -> mean degree ~6 (Tambuscio et al. 2015)
P_TRIAD = 0.3       # triad closure -> clustering typical of friendship networks. GUESS
P_INF_TRUE = 0.10   # regular info: per-contact sharing probability (Jain & Achuthan 2025, Table 2)
P_REC = 0.20        # regular info: per-step probability of stopping sharing (Jain & Achuthan 2025)
PHI_MAX = 3.25      # misinformation: thresholds 1..4. CALIBRATED so that, with no intervention,
                    #   the false story reaches ~35% more people than true news in the SIR baseline
                    #   ("false information reaches 35 percent more people", Vosoughi et al. 2018 via AP/CBS)
N_SEEDS = 1         # one originator (0.1% of users; Lazer via AP/CBS 2018; PyCX starts from one agent)
BUDGET = 50         # users prebunked (5%). GUESS between 3% (media-literacy course) and 7% (self-help
                    #   resources) of UK adults (Alan Turing Institute 2024)
MAX_STEPS = 1000


def make_network(rng, kind="holme_kim", n=N):
    seed = int(rng.integers(2**31))
    if kind == "holme_kim":
        return nx.powerlaw_cluster_graph(n, M_EDGES, P_TRIAD, seed=seed)
    if kind == "barabasi_albert":
        return nx.barabasi_albert_graph(n, M_EDGES, seed=seed)
    if kind == "watts_strogatz":
        return nx.connected_watts_strogatz_graph(n, 2 * M_EDGES, 0.1, seed=seed)
    raise ValueError(kind)


def draw_susceptibility(rng, n=N):
    return rng.uniform(0, 1, n)


def thresholds(susc):
    return np.maximum(1, np.ceil(PHI_MAX * (1 - susc)))


FEATURE_NAMES = ["degree", "betweenness", "k_core", "clustering", "neighbour_degree",
                 "eigenvector", "susceptibility", "neighbour_susceptibility"]


def node_features(g, susc):
    """Per-user features, z-scored within the network (n x F)."""
    n = g.number_of_nodes()
    deg = np.array([d for _, d in sorted(g.degree())], float)
    btw = nx.betweenness_centrality(g, k=min(200, n), seed=0)
    core = nx.core_number(g)
    clu = nx.clustering(g)
    nbd = nx.average_neighbor_degree(g)
    eig = nx.eigenvector_centrality_numpy(g)
    nbs = np.array([susc[list(g.neighbors(i))].mean() for i in range(n)])
    X = np.column_stack([
        deg, [btw[i] for i in range(n)], [core[i] for i in range(n)],
        [clu[i] for i in range(n)], [nbd[i] for i in range(n)],
        [abs(eig[i]) for i in range(n)], susc, nbs])
    sd = X.std(0)
    sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


class Instance:
    """One synthetic population: network + susceptibilities + cached features."""
    def __init__(self, g, susc):
        self.g = g
        self.n = g.number_of_nodes()
        self.A = sp.csr_matrix(nx.to_scipy_sparse_array(g, nodelist=range(self.n), format="csr"),
                               dtype=np.float32)
        self.susc = susc
        self.theta = thresholds(susc)
        self.X = node_features(g, susc)
        self.deg = np.asarray(self.A.sum(1)).ravel()


def make_instance(rng, kind="holme_kim"):
    g = make_network(rng, kind)
    return Instance(g, draw_susceptibility(rng, g.number_of_nodes()))


def _as_matrix(prebunked, n, runs):
    P = np.asarray(prebunked, bool)
    return np.repeat(P[:, None], runs, axis=1) if P.ndim == 1 else P


def _seeds(P, runs, rng, n_seeds):
    n = P.shape[0]
    keys = rng.random((n, runs))
    keys[P] = np.inf
    X = np.zeros((n, runs), bool)
    X[np.argpartition(keys, n_seeds, axis=0)[:n_seeds], np.arange(runs)] = True
    return X


def simulate_misinfo(inst, prebunked, runs, rng, n_seeds=N_SEEDS):
    """Threshold (complex contagion) cascades. Returns reach, exposed, steps, and
    times[k] = first step at which >= k% of users believe (nan if never), k=1..100."""
    n = inst.n
    P = _as_matrix(prebunked, n, runs)
    B = _seeds(P, runs, rng, n_seeds)
    th = inst.theta[:, None].astype(np.float32)
    steps = np.zeros(runs, int)
    hist = [B.sum(0)]
    for _ in range(MAX_STEPS):
        k = inst.A @ B.astype(np.float32)
        new = ~B & ~P & (k >= th)
        if not new.any():
            break
        steps += new.any(0)
        B |= new
        hist.append(B.sum(0))
    exposed = B | ((inst.A @ B.astype(np.float32)) > 0)
    return {"reach": B.sum(0) / n, "exposed": exposed.sum(0) / n, "steps": steps,
            "curve": np.array(hist) / n}


def simulate_regular(inst, prebunked, runs, rng, p_inf=P_INF_TRUE, p_rec=P_REC, n_seeds=N_SEEDS):
    """PyCX SIR baseline for regular (true) information on the same network."""
    n = inst.n
    P = _as_matrix(prebunked, n, runs)
    S = ~P
    I = _seeds(P, runs, rng, n_seeds)
    S &= ~I
    ever = I.copy()
    exposed = I.copy()
    steps = np.zeros(runs, int)
    hist = [ever.sum(0)]
    log1mp = np.float32(np.log1p(-p_inf))
    for _ in range(MAX_STEPS):
        alive = I.any(0)
        if not alive.any():
            break
        steps += alive
        k = inst.A @ I.astype(np.float32)
        exposed |= k > 0
        new = S & (rng.random((n, runs)) < -np.expm1(k * log1mp))
        stop = I & (rng.random((n, runs)) < p_rec)
        I = (I & ~stop) | new
        S &= ~new
        ever |= new
        hist.append(ever.sum(0))
    return {"reach": ever.sum(0) / n, "exposed": exposed.sum(0) / n, "steps": steps,
            "curve": np.array(hist) / n}


simulate = simulate_misinfo     # the model the prebunking policies are evolved for


# ---------------- policies: return a prebunk mask (n,) or (n, runs) ----------------

def policy_none(inst, budget, runs, rng):
    return np.zeros(inst.n, bool)


def policy_random(inst, budget, runs, rng):
    """Baseline: a fresh uniformly random set of `budget` users in every run."""
    idx = np.argpartition(rng.random((inst.n, runs)), budget, axis=0)[:budget]
    M = np.zeros((inst.n, runs), bool)
    M[idx, np.arange(runs)] = True
    return M


def top_k_mask(scores, budget):
    m = np.zeros(len(scores), bool)
    m[np.argsort(-scores, kind="stable")[:budget]] = True
    return m


def policy_degree(inst, budget, runs, rng):
    """Reference heuristic: prebunk the best-connected users."""
    return top_k_mask(inst.deg + 1e-6 * rng.random(inst.n), budget)


def policy_susceptible(inst, budget, runs, rng):
    """Reference heuristic: prebunk the most susceptible users."""
    return top_k_mask(inst.susc + 1e-9 * rng.random(inst.n), budget)


def policy_weights(w):
    """Evolved policy: score = X @ w, prebunk the top-`budget` users."""
    w = np.asarray(w, float)
    def pol(inst, budget, runs, rng):
        return top_k_mask(inst.X @ w + 1e-9 * rng.random(inst.n), budget)
    return pol
