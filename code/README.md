# Programs

Python 3.11.0 with NumPy 2.4.2, Numba 0.68.1 (llvmlite 0.50.0) and SymPy 1.14.0 (mpmath 1.3.0); see
`../requirements.txt`. Each program can be run from any folder (`python -I code/<name>.py`): it finds the shared
library `qlearning.py` and the folder `results/` from its own location. Numba compiles the simulation kernels at
the start of each run (a few seconds); no cache files are written. All random numbers come from fixed seeds, so a
second run gives identical output files. Run times are wall times of one run on a desktop computer (16 logical
cores; `simulate_pricing.py` uses three worker processes, the other programs one).

All computations are in double precision except `identities.py`, which is exact. Assertions must be enabled (do
not use `python -O`).

## The programs

| Program | Command | Run time | Output in `results/` | Statement of the paper supported |
|---|---|---|---|---|
| `qlearning.py` | (library) | | | The model: update rule, logit game, policy values, margins, impacts, cycles, the price-and-ladder configuration |
| `identities.py` | `python -I identities.py` | 25 s | `identities.txt` | Closed forms of the threshold: the fixed point of the kicked value for ladders of length 1 to 5, the form in primitives, the identity behind alpha_max, the prisoner's dilemma case, the ratio of the sufficient to the necessary margin |
| `ladder_threshold.py` | `python -I ladder_threshold.py` | 3 s | `ladder_threshold.csv`, `ladder_threshold.txt` | Proposition 6.2 in the logit pricing game: alpha_max for every grid price and ladders of length 1 to 4, condition (S), the worked example at the monopoly grid price |
| `threshold_iteration.py` | `python -I threshold_iteration.py` | 15 s | `threshold_iteration.txt` | Sharpness of the threshold of Proposition 6.2 (necessity half): exact iteration of the experiment pattern of the proof at 0.97 and 1.03 alpha_max in the logit game, in random symmetric games and in the prisoner's dilemma (Corollary 6.3, win-stay-lose-shift) |
| `lockin_test.py` | `python -I lockin_test.py` | 8 min | `lockin_test.txt` | Theorem 5.1 (lock-in): every invariant of the proof on random games with isolated experiments; random experiments in the logit game for configurations below and above alpha_max |
| `simulate_pricing.py` | `python -I simulate_pricing.py` | 2 min | `simulation_table.csv`, `simulation_table.txt`, `simulation_sessions.csv` | Comparison of the limits of the algorithm under the exploration schedule of Calvano et al. (2020) with the conditions of Theorem 4.1 (return after deviations, one-shot condition, condition (iv) with the learning rate) |
| `reproduce_all.py` | `python -I reproduce_all.py` (or `--quick`) | 11 min (quick: 9 min) | all of the above | Runs the five programs in turn; with `--quick` the simulations use 10 sessions per cell and write files with the suffix `_quick` |

## What each program does

- `qlearning.py`. States are coded s = a1 m2 + a2 (actions of players 1 and 2 in the last period). The greedy
  action is the first maximiser of a row of the table. The logit game is built from the first-order conditions of
  the continuous game (Nash price 1.472927, monopoly price 1.924981) and a grid of 15 prices that extends 10
  percent of the distance beyond both. Policy values W solve W = u(f) + delta W(f) as a linear system; margins
  mu_i(s, a), impacts lambda_i(s, b) and the returning flags follow the definitions of the paper.
- `identities.py`. Solves the fixed-point equations of the kicked value symbolically for k = 1..5 and checks each
  identity with SymPy; also checks, in exact rational arithmetic for 200 parameter points, that the linear part of
  one excursion is non-negative with row sums at most rho = 1 - alpha (1 - delta).
- `ladder_threshold.py`. Ladder rule: r_1, ..., r_k are the k grid prices other than p with the lowest symmetric
  profit pi(r; r), ordered from the lowest profit upwards. A star marks a value where condition (S) fails (then it
  is only the bound above which the policies cannot settle on the configuration); a dash marks mu_min < 0.
- `threshold_iteration.py`. Both players learn with the full update rule. Start: exact tables (Q_i(s, a) = W_i(s, a)); the entries
  never written in the pattern are set below the bound of Proposition 6.2 (b). Pattern: experiments of player 1 with
  its best one-shot deviation, then experiments of player 2 with the most damaging price, each followed by the
  return path (played period by period) and a long stretch at (p, p) without experiments (applied in closed form;
  the closed form is compared with step-by-step play). Cases: all 35 logit cases with (S) and mu_min > 0 (ladder
  rule), 120 random symmetric games with random ladders satisfying (S) and mu_min > 0, and the prisoner's dilemma
  (T, 3, 1, 0) with delta = 0.95. The output counts the runs whose outcome differs from the theory.
- `lockin_test.py`. Part 1: 122 random games with 2x2, 2x3 and 3x3 actions and seven pairs (alpha, delta), tables at
  the extremes of the starting conditions (N0)-(N3), forty draws placed exactly L + 1 periods apart (half with the
  most damaging action), invariants (J0)-(J4) and conclusions (a), (b) checked in every period; a control run with
  draws two periods apart. Part 2: logit game, both firms learning, eps_t = (t + 1e5)^(-0.75), 1e8 periods.
- `simulate_pricing.py`. Calvano et al. (2020) set-up and initial tables; eps_t = exp(-beta t); a session ends when
  the greedy policies are unchanged for 100,000 periods. Seven cells (alpha, beta): (0.05, 4e-5), (0.15, 4e-5),
  (0.25, 4e-5), (0.05, 4e-6), (0.15, 4e-6) with 200 sessions, (0.25, 4e-6), (0.15, 1e-6), 100 sessions each.
  Condition (iv) is checked in its exact form, with the term alpha delta E_i, for every returning deviation from the
  limit cycle; "every deviation returns and condition (iv)" adds part (i).

## Notes

- Theorem 4.1 assumes that the exploration rates are not summable; eps_t = exp(-beta t) is summable, so the
  simulation table describes where the frozen limits of that schedule stand relative to the conditions. It is not
  a test of Theorem 4.1.
- Single sessions depend on the payoffs to the last digits: a change of the grid prices by about 1e-6 (computing the
  benchmark prices by a grid search instead of the first-order conditions) changes almost every individual session,
  while the statistics of each cell stay within their sampling error.
- In Part 2 of `lockin_test.py`, random experiments are too few (about 650 in 1e8 periods) and too rarely in the
  pattern of the proof to separate 0.97 alpha_max from 1.03 alpha_max: in those runs the configuration survives in
  both cases, or changes in both cases after two experiments of the same firm three periods apart (outside the
  event of Theorem 5.1). Configurations far above alpha_max change within 45,000 periods. The probability bound of
  Theorem 5.1 is negative (not informative) for this schedule.
- Results files contain no times or machine-dependent lines.
