"""Check that the vectorised models (model.py) reproduce the PyCX agent models
(pycx_misinfo.py): same network, same susceptibilities, same prebunked users,
many runs each; compare the distributions of final reach (KS test)."""
import numpy as np
from scipy import stats
import model as M
import pycx_misinfo as P

rng = np.random.default_rng(7)
inst = M.make_instance(rng)
none = M.policy_none(inst, M.BUDGET, 1, rng)
deg = M.policy_degree(inst, M.BUDGET, 1, rng)
for which, fn in [("regular", M.simulate_regular), ("misinfo", M.simulate_misinfo)]:
    for name, mask in [("none", none), ("degree", deg)]:
        pre = set(np.flatnonzero(mask).tolist())
        a = np.array([P.run_headless(inst.g, inst.susc, pre, which) for _ in range(300)])
        b = fn(inst, mask, 2000, rng)["reach"]
        print(f"{which:8s} {name:7s} PyCX mean reach {a.mean():.3f}   vectorised {b.mean():.3f}   "
              f"KS p = {stats.ks_2samp(a, b).pvalue:.2f}")
