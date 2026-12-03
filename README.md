# Evolving a misinformation prebunking policy (Theme 1, version 3)

Research question: *Can an evolved prebunking policy limit the spread of misinformation on a social network more effectively than random prebunking with the same budget?*

## Models
- **Regular information (baseline spread model):** the PyCX `abm-epidemics.py` SIR model, moved onto a social network. A sharing user passes the story to each friend with probability 0.10 and stops sharing with probability 0.20 per step.
- **Misinformation:** each user has a random susceptibility s ~ U(0, 1), which sets a threshold φ = max(1, ⌈3.25 (1 − s)⌉) between 1 and 4. A user believes once **the number of believing friends** reaches φ. Believers share it with everyone around them.
- **Prebunking:** 50 users (5%) are prebunked before the story starts and never believe it.
- **Policies:** random (baseline), degree and most susceptible (references), and evolved (a GA-evolved weighting of 8 user features).

Every parameter decision and its source is in **[PARAMETERS.md](PARAMETERS.md)**.

## Files
- `pycx_misinfo.py`: both models in PyCX form (`initialize/observe/update`). GUI: `python pycx_misinfo.py misinfo random` (or `regular`, and `none|random|degree|evolved`).
- `model.py`: vectorised copies of both models plus all parameters (used by the GA).
- `check_equivalence.py`: shows the PyCX and vectorised versions give the same results (KS p = 0.83, 0.98, 1.00 and 0.89 for the 4 cases).
- `ea.py` (genetic algorithm), `experiment.py` (full run: `python experiment.py`, about 3 minutes on 4 cores), `plots.py`.
- `results/`: `results.json`, `test_reach.csv` and figures. `v1_results/`: the first version (SIR misinformation with guessed parameters).
- `pycxsimulator.py`, `LICENSE-PyCX.txt`: the PyCX GUI module and its licence.

Requirements: `pip install networkx numpy scipy matplotlib`.

## Results
### Misinformation vs regular information, no intervention (30 networks × 200 runs; `fig_regular_vs_misinfo.png`)
| | Mean reach | Runs reaching ≥ 10% of users | Median steps to reach 10% | Mean cascade length |
|---|---|---|---|---|
| Regular information (PyCX SIR) | 0.518 | 66% | 9 | 36.6 steps |
| Misinformation (threshold) | 0.683 | 71% | 4 | 7.7 steps |

Misinformation reaches 1.32 times as many users (calibrated to Vosoughi's 1.35) and spreads about 2.3 times faster. The speed was not calibrated. Both models are all-or-nothing: a story either dies out at once or reaches most users. Misinformation that takes off reaches about 96% of users, while true news that takes off reaches about 78%.

### Prebunking 50 users (30 unseen networks × 200 runs; `fig_test_reach.png`)
| Test networks | none | random (baseline) | most susceptible | degree | **evolved** (mean of 10 GA runs, range) | evolved vs random p | evolved vs degree p |
|---|---|---|---|---|---|---|---|
| Holme-Kim (training type) | 0.677 | 0.596 | 0.545 | 0.052 | **0.017** (0.009–0.029) | 1.9e-9 | 1.9e-9 |
| Barabási-Albert | 0.666 | 0.589 | 0.498 | 0.086 | **0.018** (0.006–0.038) | 1.9e-9 | 1.9e-9 |
| Watts-Strogatz | 0.779 | 0.628 | 0.479 | 0.495 | **0.304** (0.214–0.408) | 1.9e-9 | 1.9e-9 |

Values are mean reach. The p-values come from a paired Wilcoxon test over the 30 test networks, which share their networks and random numbers across policies. p = 1.9e-9 is the smallest value possible with 30 pairs, meaning the evolved policy won on every network.

### Budget sweep (Holme-Kim, best GA run; `fig_budget_sweep.png`)
| Budget | 10 | 25 | 50 | 75 | 100 | 150 |
|---|---|---|---|---|---|---|
| none | 0.685 | 0.703 | 0.677 | 0.686 | 0.682 | 0.696 |
| random | 0.643 | 0.674 | 0.599 | 0.553 | 0.536 | 0.452 |
| most susceptible | 0.651 | 0.635 | 0.543 | 0.481 | 0.377 | 0.228 |
| degree | 0.475 | 0.309 | 0.030 | 0.010 | 0.004 | 0.002 |
| evolved (trained at 50) | 0.460 | 0.253 | 0.012 | 0.003 | 0.002 | 0.002 |

### Evolution (`fig_convergence.png`, `fig_weights.png`)
- The training reach of the best individual fell from 0.109 in generation 0 to 0.010 in generation 30, and the population mean fell from 0.50 to 0.15. This time the GA adds a lot beyond its random starting population.
- Mean evolved weights: degree +0.57, own susceptibility +0.49, neighbour susceptibility +0.18, eigenvector +0.16, betweenness +0.06, k-core 0.00, clustering −0.17, neighbour degree −0.24. All 10 runs agree on the signs of degree and susceptibility.

## Findings
1. **The evolved policy beats random prebunking** on every network type. With the same budget it cuts misinformation reach from 60% to under 2% on scale-free social networks.
2. **It also beats both simple targeting rules.** On the training network type, reach was 1.7% vs 5.2% for degree and 54.5% for most susceptible. On small-world networks it was 30% vs about 49% for either rule. The GA learned to **combine** connectivity and susceptibility: it prebunks well-connected users who would also easily believe the story, and it slightly prefers users with susceptible friends and few triangles. Neither feature alone does this.
3. **Under complex contagion, prebunking well-connected users is far more powerful than under simple contagion.** In the earlier SIR version, degree targeting only cut reach to about 30%. Here a susceptible hub is a bridge that many users need as one of their several believing friends.
4. **Targeting only the most susceptible users is weak** (0.545 vs random 0.596). Susceptible users with few friends barely affect the cascade.
5. **Small-world networks are the hardest case.** With no hubs, 5% of users cannot cut the network, and the variation across GA runs is largest there (0.21 to 0.41).
6. **Caveats:**
   - Susceptibility is assumed to be known to the platform and independent of network position.
   - Prebunking is assumed to give full protection.
   - The budget and the susceptibility distribution are guesses. See PARAMETERS.md.
