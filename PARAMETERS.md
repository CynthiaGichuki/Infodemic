# Parameter decisions (for the report's Method section)

Each entry gives the value, the reasoning, and the source. Sources in the project folder or Links2References are marked [folder] or [links]. Values without a source are marked **GUESS**.

## Shared by both models
| Parameter | Value | Reasoning and source |
|---|---|---|
| Population N | 1000 users | Same as the PyCX `abm-epidemics.py` base model and the misinformation model of Tambuscio et al. (2015) [folder]. Large enough for cascades, small enough for about 600,000 simulations. |
| Network | Holme-Kim, m = 3 (mean degree ≈ 6), triad closure 0.3 | Online social networks have a few highly connected hubs (scale-free) and many triangles (friends of friends are friends). The Holme-Kim model has both and is in NetworkX (Sayama, 2015, ch. 15). Mean degree 6 follows Tambuscio et al. (2015) [folder]. **The triad probability 0.3 is a GUESS.** Robustness is tested on Barabási-Albert (no extra clustering) and Watts-Strogatz (no hubs) networks. |
| Initial spreaders | 1 user | "About 80 percent of false stories come from just one-tenth of 1 percent of users" (Lazer, in AP/CBS 2018 [links]); 0.1% of 1000 = 1. PyCX also starts from a single infected agent. |
| Updating | synchronous | As in PyCX `abm-epidemics.py` and Sayama (2015, sec. 16.2). |

## Regular information: PyCX SIR baseline
| Parameter | Value | Reasoning and source |
|---|---|---|
| Sharing probability p_inf | 0.10 per friend per step | The baseline for factual content in Jain & Achuthan (2025, Table 2), who base it on true news spreading more slowly than falsehood (Vosoughi et al., 2018) [folder]. PyCX's own p_inf = 0.5 applies to brief spatial contacts in continuous space, so it is not transferable to a friendship network. |
| Stop-sharing p_rec | 0.20 per step | "Users self-correct (δ = 0.2)" (Jain & Achuthan, 2025, Table 3, after Zollo et al., 2017) [folder]. |

## Misinformation: threshold model with random susceptibility
| Parameter | Value | Reasoning and source |
|---|---|---|
| Susceptibility s_i | Uniform(0, 1), independent of network position | The person's design: every user gets a random susceptibility. Uniform is the least-informative choice, because no source in the folder gives a distribution. Tambuscio et al. (2015) [folder] also vary gullibility across the whole range [0, 1). **The shape of the distribution and its independence from network position are GUESSES.** |
| Belief rule | believe once the number of believing friends ≥ φ_i | The person's design: users believe "based on how many nodes around [them] believe". This is a linear-threshold, complex-contagion rule, where people need several exposures before adopting. DeVerna et al. (2025, npj Complexity) [folder] define φ the same way, as "the minimum number of misinformed friends needed". It generalises the network majority rule in Sayama (2015, sec. 16.2). |
| Threshold from susceptibility | φ_i = max(1, ⌈3.25 × (1 − s_i)⌉), giving thresholds 1, 2, 3, 4 with probabilities 0.31, 0.31, 0.31, 0.08 | Very susceptible users believe after one believing friend, and resistant users need four. **PHI_MAX = 3.25 was calibrated** (see below). |
| Fraction rule (rejected) | believe if believing/degree ≥ 1 − s_i | We tested this first. With one originator it almost never spreads (mean reach under 1% for any susceptibility range), because one believer is too small a fraction of anyone's friends. It would need a group of seed users, which the Lazer figure does not support. |
| Do believers stop? | no | Belief persists during a cascade, which is the standard linear-threshold assumption. Del Vicario et al. (2016) [folder] find that conspiracy content keeps circulating longer than science news. The model only covers one cascade, so forgetting does not apply. |
| Calibration of PHI_MAX | 3.25 | Chosen so that, with no intervention, the false story reaches about 35% more people than true news in the PyCX SIR baseline on the same networks: "on average, false information reaches 35 percent more people than true news" (Vosoughi et al., 2018, via AP/CBS [links]). Sweep over 15 networks × 400 runs: PHI_MAX 3.0 gave a ratio of 1.50, 3.25 gave 1.35, 3.5 gave 1.21. The final experiment gives 0.683 / 0.518 = 1.32. |
| Speed (validation, not calibrated) | misinformation reaches 10% of users in a median 4 steps, vs 9 for true news | Vosoughi et al. (2018) [folder] found that the truth takes about 6 times as long to reach 1,500 people. Our model reproduces the direction (falsehood is about 2.3 times faster) but not the full size of the effect. |

## Intervention and evolution
| Parameter | Value | Reasoning and source |
|---|---|---|
| Prebunking effect | a prebunked user never believes or shares | **GUESS / simplification.** No source in the folder gives an effect size for prebunking. A partial effect (raising a user's threshold instead) is possible future work. |
| Budget | 50 users (5%) | **GUESS.** Placed between the 3% of UK adults who took a media-literacy course and the 7% who used self-help resources (Alan Turing Institute, 2024 [links]). A budget sweep from 1% to 15% shows the conclusions do not depend on this choice. |
| Baseline policy | 50 random users, re-drawn every run | Required by the brief: "a simple policy, such as random immunisation". |
| Reference policies | degree (most-connected users); most susceptible | These show what simple targeting rules achieve, so the evolved policy is compared with something stronger than random. |
| Evolved policy | score = w · z-scored features, prebunk the top 50 | Eight features a platform could estimate: degree, betweenness, k-core, clustering, mean neighbour degree, eigenvector centrality (Sayama, 2015, ch. 17), own susceptibility, and mean neighbour susceptibility. A weight vector generalises to new networks, unlike evolving a fixed list of users. |
| GA | population 24, 30 generations, tournament size 3, blend crossover p = 0.7, Gaussian mutation σ = 0.3, elitism 2, 10 independent runs | Standard real-valued GA settings, kept small for the compute budget (about 2 minutes per run on 4 cores). **GUESSES, not tuned**; the brief says extensive parameter searches are not expected. |
| Fitness | mean reach over 3 new networks × 40 cascades, networks re-drawn every generation | Re-drawing the networks stops the GA from overfitting one graph. Every individual in a generation sees the same networks and random numbers (common random numbers), so comparisons are fair. |
| Test | 30 unseen networks × 200 cascades per network type; paired Wilcoxon signed-rank test over networks | Every policy sees identical networks, susceptibilities and originators. |
