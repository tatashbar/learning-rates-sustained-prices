# How Fast Can Pricing Algorithms Learn and Still Sustain High Prices? Learning rates, rival experiments and the punishment margin

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25294379 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25294382

## What this is

A paper (`paper/learning_rates_sustained_prices.pdf`, with its LaTeX source), the programs behind its computed
statements (`code/`), and their saved outputs (`results/`).

## Summary

Two Q-learning algorithms repeat a finite game with one-period memory. Each keeps its own table of estimated
discounted profits, charges the price with the highest estimate except when it experiments with a random price,
and updates the estimate of the price it charged at a constant learning rate. The paper asks how the learning
rate limits the outcomes such algorithms can settle on.

- **Necessary conditions (Theorem 4.1).** If single experiments never stop but two experiments close in time
  eventually do, then, almost surely, policies that settle lead back to the long-run play after every one-period
  deviation (grim trigger is excluded), learned values on the visited states are within alpha times the largest
  impact over (1 - alpha delta) of the true values, and for deviations that return to the same cycle the
  incentive margin is at least the learning rate times the damage done by one experiment of the rival, minus a
  term of order alpha squared.
- **Lock-in (Theorem 5.1).** A sufficient condition of the same form gives lock-in from nearby tables with
  probability at least 1 - (1 + 4L) times the sum of the squared exploration rates from the starting time on,
  for every exploration schedule, including the exponential schedule of Calvano et al. (2020).
- **A sharp threshold for prices with a punishment ladder (Proposition 6.2).** In a symmetric two-firm game, a
  price p supported by k punishment prices can be the settled outcome only if delta PUN - GAIN >= a'/(1 - a')
  (pi_dev* - pi_hit_min), with a' = alpha/(1 - alpha delta^(k+2)) < 1, and is locked in from nearby tables when
  the inequality is strict and no experiment of the rival leaves a firm better off than the plan (condition
  (S)). Here PUN is the discounted profit lost in the punishment, GAIN the gain from the best deviation, pi_dev*
  the profit in the period of the best deviation and pi_hit_min the profit in the period of the rival's most
  damaging experiment. As alpha tends to zero this is the textbook condition delta PUN > GAIN.
  Win-stay-lose-shift in the prisoner's dilemma is the case k = 1 (Corollary 6.3); the threshold quantity and a
  sufficient condition based on it for that case are due to Liu, Xu and Zhao (2026, arXiv:2612.18408), as are,
  for the prisoner's dilemma, the probability bound for two close experiments, the argument for lock-in with
  positive probability and the need for punishment followed by return. The paper adds the necessity half,
  general games and the price ladder.
- **The logit pricing game (computed).** In the game of Calvano et al. (2020), the threshold learning rate for
  the monopoly price is 0.124 with a one-period punishment, 0.262 with two periods and 0.366 with four. Exact
  iteration of the learning rule confirms the threshold in 314 runs. Simulations under the exponential schedule
  show the return property in nearly all sessions with slow decay; the conditions do not explain the profit
  gains of about 0.85.

Limits. Two firms and one-period memory; the necessary conditions concern policies that settle, and cooperative
play can persist while policies keep changing. Theorem 4.1 needs the sum of the exploration rates to diverge, so
it does not apply to the exponential schedule. Nothing is shown about which outcome is reached from a given
start or how likely it is; Theorem 5.1 is local. The boundary alpha = alpha_max and more than two firms are
open, and condition (S) is needed for the sufficiency half. The numbers of the logit game are computed in
floating point. The paper has a section on its limits, and its last section lists which statements are proved
and which are computed.

## How to run

Python 3.11.0 with NumPy, Numba and SymPy (`requirements.txt`). From any folder:

    python code/reproduce_all.py

This runs all programs and writes every output into `results/`; `python code/reproduce_all.py --quick` runs a
short version of the simulations. `code/README.md` gives the output files, the run time and the statement of the
paper that each program supports. To rebuild the paper: `pdflatex learning_rates_sustained_prices.tex`, three
times, in `paper/`; the reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Claude Fable 5.2 (Anthropic),
under the author's direction and step-by-step guidance; see the section of that name in the paper. The author
has read the statements of the results and followed the overall structure of the proofs, but has not checked
every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of the
arguments, with corrections where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *How Fast Can Pricing Algorithms Learn and Still Sustain High Prices? Learning rates, rival experiments and the punishment margin.* Version 1.0, 16 December 2026. https://doi.org/10.5281/zenodo.25294379 (all versions); https://github.com/tatashbar/learning-rates-sustained-prices.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
