"""Exact iteration of the experiment pattern of the necessity proof of Proposition 6.2, both tables updated.

For a symmetric two-player game with own-payoff matrix u[x, y], a price p and a ladder r_1..r_k, both players
start from the configuration L(p; r_1..r_k) with exact tables: Q_i(s, a) = W_i(s, a) (value of playing a once at s and
following the configuration afterwards). The entries that are never written in the pattern (the non-prescribed
actions at the states of the return paths) are set below the bound of Proposition 6.2 (b):
W_i(x) - delta^(k+2-h') mu_star - 1 at the h'-th state of a return path.

Pattern (proof of Proposition 6.2 (a)): n_own experiments of player 1 with a* (a best one-shot deviation from p),
then experiments of player 2 with b* (a price that minimises pi_hit(p | b)), until a policy changes or the kicked
value e_1(pp) = Q_1(pp, p) - W_1(pp) has converged. Each experiment is followed by the return path (k + 2 periods,
played and updated period by period for both players) and by G periods at (p, p) without experiments. During those
G periods only the entries Q_i(pp, p) change, by Q <- rho Q + alpha pi(p) with rho = 1 - alpha (1 - delta), as long as
p is greedy for both players; this map is applied in closed form (p greedy before and after is checked, which
implies greedy throughout because the entry moves monotonically). The closed form is compared with step-by-step
play in four cases. G is chosen so that rho^G < 1e-13.

Expected by Proposition 6.2: for alpha = 0.97 alpha_max no greedy action changes at any state of R_c and the lowest kicked
value tends to -mu_star; for alpha = 1.03 alpha_max player 1's action at (p, p) changes.

Cases: the logit game (all prices and ladders k = 1..4 of the ladder rule with (S) and mu_min > 0; the cases
(p, k) = (13, 1), (13, 2), (10, 1), (8, 3) are printed in detail), 120 random symmetric games with random ladders
satisfying (S) and mu_min > 0, and the prisoner's dilemma (T, R, P, S) = (T, 3, 1, 0), delta = 0.95, where
win-stay-lose-shift is the configuration with p = C, k = 1, r_1 = D.

Output: ../results/threshold_iteration.txt.   Usage: python -I threshold_iteration.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True      # no cache files in the code folder
sys.path.insert(0, HERE)
import qlearning as ql  # noqa: E402

RESULTS = os.path.join(HERE, '..', 'results')


def setup(u, delta, p, ladder, alpha):
    """Configuration, exact tables and the watched set R_c for a symmetric game."""
    m = u.shape[0]
    k = len(ladder)
    U1 = np.ascontiguousarray(u, dtype=np.float64)
    U2 = np.ascontiguousarray(u.T, dtype=np.float64)
    g = ql.ladder_policy(m, p, ladder)
    W1 = ql.policy_values(U1, g, g, delta)
    W2 = ql.policy_values(U2, g, g, delta)
    n = m * m
    Q1 = np.empty((n, m))
    Q2 = np.empty((n, m))
    for s in range(n):
        for a in range(m):
            d1 = a * m + g[s]
            d2 = g[s] * m + a
            Q1[s, a] = U1[a, g[s]] + delta * W1[d1]
            Q2[s, a] = U2[g[s], a] + delta * W2[d2]
    q = ql.ladder_quantities(u, delta, p, ladder)
    mu_star = q['mu_star'](alpha)
    pos = ql.return_path_positions(m, p, ladder)
    watch = np.zeros(n, dtype=np.bool_)
    for x, h in pos.items():
        watch[x] = True
        if h == 0:
            continue
        low = delta ** (k + 2 - h) * mu_star + 1.0
        for a in range(m):
            if a != g[x]:
                Q1[x, a] = W1[x] - low
                Q2[x, a] = W2[x] - low
    # consistency of the closed forms with the general value computation
    pp = p * m + p
    assert abs((W1[pp] - Q1[pp, q['a_star']]) - q['mu_min']) < 1e-9 * max(1.0, abs(W1[pp]))
    assert abs(W1[pp] - u[p, p] / (1 - delta)) < 1e-9 * max(1.0, abs(W1[pp]))
    return dict(U1=U1, U2=U2, g=g, W1=W1, W2=W2, Q1=Q1, Q2=Q2, watch=watch, q=q, mu_star=mu_star, pp=pp, k=k, m=m)


def gap_at_pp(st, alpha, delta, G, stepwise):
    """G periods at (p, p) without experiments: step by step, or by the closed form of the update."""
    U1, U2, Q1, Q2, g, pp = st['U1'], st['U2'], st['Q1'], st['Q2'], st['g'], st['pp']
    if stepwise:
        s, t, bad = ql.advance(U1, U2, Q1, Q2, alpha, delta, pp, G, -1, 0, g, g, st['watch'])
        assert s == pp or t >= 0
        return bad
    p = g[pp]
    if ql.argmax_first(Q1[pp]) != p or ql.argmax_first(Q2[pp]) != p:
        return pp
    rho = 1 - alpha * (1 - delta)
    f = rho ** G
    Q1[pp, p] = st['W1'][pp] + f * (Q1[pp, p] - st['W1'][pp])
    Q2[pp, p] = st['W2'][pp] + f * (Q2[pp, p] - st['W2'][pp])
    if ql.argmax_first(Q1[pp]) != p or ql.argmax_first(Q2[pp]) != p:
        return pp
    return -1


def run_pattern(u, delta, p, ladder, alpha, n_own=60, max_kicks=200000, G=None, stepwise=False, n_kicks_fixed=None):
    """Runs the pattern; returns dict(change=(run, experiment number, player state) or None, min_kick, mu_star, ...)."""
    st = setup(u, delta, p, ladder, alpha)
    U1, U2, Q1, Q2, g, watch, pp, k = st['U1'], st['U2'], st['Q1'], st['Q2'], st['g'], st['watch'], st['pp'], st['k']
    rho = 1 - alpha * (1 - delta)
    if G is None:
        G = int(math.ceil(math.log(1e-13) / math.log(rho)))
    q = st['q']
    res = dict(change=None, min_kick=0.0, min_kick_any=0.0, mu_star=st['mu_star'], G=G, n_kicks=0, last_kick=None)

    def excursion(player, action):
        s, t, bad = ql.advance(U1, U2, Q1, Q2, alpha, delta, pp, 1, player, action, g, g, watch)
        kick = Q1[pp, g[pp]] - st['W1'][pp]
        kick2 = Q2[pp, g[pp]] - st['W2'][pp]
        res['min_kick_any'] = min(res['min_kick_any'], kick, kick2)
        if t >= 0:
            return kick, bad
        s, t, bad = ql.advance(U1, U2, Q1, Q2, alpha, delta, s, k + 1, -1, 0, g, g, watch)
        if t >= 0:
            return kick, bad
        assert s == pp
        return kick, gap_at_pp(st, alpha, delta, G, stepwise)

    def who(bad):
        return 1 if ql.argmax_first(Q1[bad]) != g[bad] else 2

    for h in range(n_own):
        _, bad = excursion(0, q['a_star'])
        if bad >= 0:
            res['change'] = ('run of player 1', h + 1, bad, who(bad))
            return res
    prev = None
    nk = n_kicks_fixed if n_kicks_fixed is not None else max_kicks
    for h in range(nk):
        kick, bad = excursion(1, q['b_star'])
        res['min_kick'] = min(res['min_kick'], kick)
        res['n_kicks'] = h + 1
        res['last_kick'] = kick
        if bad >= 0:
            res['change'] = ('run of player 2', h + 1, bad, who(bad))
            return res
        if n_kicks_fixed is None and prev is not None and h >= 30 and abs(kick - prev) < 1e-15 * max(1.0, abs(kick)):
            break
        prev = kick
    return res


def describe(res, m):
    if res['change'] is None:
        return f"no change ({res['n_kicks']} experiments of player 2)"
    run, h, s, i = res['change']   # i = the player whose greedy action changed
    return f"player {i} changes its action at state {divmod(s, m)} at experiment {h} of the {run}"


def random_instance(rng):
    """Random symmetric game, price, ladder with (S), mu_min > 0 and alpha_max in [0.02, 0.9]."""
    while True:
        m = int(rng.integers(3, 9))
        k = int(rng.integers(1, min(4, m - 1) + 1))
        p = int(rng.integers(m))
        others = [x for x in range(m) if x != p]
        rng.shuffle(others)
        ladder = [int(x) for x in others[:k]]
        u = rng.uniform(0.0, 1.0, size=(m, m))
        u[p, p] += rng.uniform(0.0, 2.0)
        if rng.random() < 0.2:                       # one very tempting deviation
            a = int(rng.choice(others))
            u[a, p] = u[p, p] + rng.uniform(0.0, 1.0)
        delta = float(rng.uniform(0.3, 0.97))
        q = ql.ladder_quantities(u, delta, p, ladder)
        if not q['cond_S'] or q['mu_min'] <= 1e-3 or q['alpha_max'] is None:
            continue
        if not (0.02 <= q['alpha_max'] <= 0.9):
            continue
        return u, delta, p, ladder, q


def main():
    os.makedirs(RESULTS, exist_ok=True)
    lines = []
    out = lines.append
    out("Exact iteration of the pattern of the necessity proof of Proposition 6.2 (both tables updated)")
    out("Expected: alpha = 0.97 alpha_max: no greedy action changes on R_c; alpha = 1.03 alpha_max: a change.")
    out("In the prisoner's dilemma a* = b* = D, so the experiments of player 1 already kick player 2 with lambda_max,")
    out("and the change can come in the first run (player 2 changes its action at CC).")
    out("")
    mism = {'logit': 0, 'random': 0, 'pd': 0}
    counts = {'logit': 0, 'random': 0, 'pd': 0}
    worst_rel = 0.0      # largest |min kick + mu_star| / mu_star below the threshold

    # ---------------- logit game ----------------
    game = ql.logit_game()
    u = game['U1']
    m = u.shape[0]
    delta = ql.DELTA
    detail = [(13, 1), (13, 2), (10, 1), (8, 3)]
    out("1. Logit game (two firms, delta = 0.95), ladders of the ladder rule")
    out("   detailed cases: p, k, ladder, alpha_max, alpha, G | outcome | lowest kicked e_1(pp), -mu_star")
    cases = []
    for p in range(m):
        for k in (1, 2, 3, 4):
            lad = ql.ladder_rule(u, p, k)
            q = ql.ladder_quantities(u, delta, p, lad)
            if q['cond_S'] and q['alpha_max'] is not None:
                cases.append((p, k, lad, q))
    for (p, k, lad, q) in cases:
        for factor in (0.97, 1.03):
            alpha = factor * q['alpha_max']
            res = run_pattern(u, delta, p, lad, alpha)
            counts['logit'] += 1
            below = factor < 1
            changed = res['change'] is not None
            if below == changed:
                mism['logit'] += 1
            if below and not changed:
                worst_rel = max(worst_rel, abs(res['min_kick'] + res['mu_star']) / res['mu_star'])
            if (p, k) in detail:
                out(f"   p={p:2d} k={k} ladder={lad} alpha_max={q['alpha_max']:.5f} alpha={alpha:.5f} G={res['G']} | "
                    f"{describe(res, m)} | {res['min_kick']:.6f}, {-res['mu_star']:.6f}")
    out(f"   all logit cases with (S) and mu_min > 0: {len(cases)} cases x 2 learning rates = {counts['logit']} runs; "
        f"mismatches with the theory: {mism['logit']}")
    out("")

    # closed-form gaps against step-by-step play
    out("   Closed-form gaps against step-by-step play (detailed cases, 0.97 and 1.03 alpha_max, at most 60 kicks):")
    maxdiff = 0.0
    same = True
    for (p, k) in detail:
        lad = ql.ladder_rule(u, p, k)
        q = ql.ladder_quantities(u, delta, p, lad)
        for factor in (0.97, 1.03):
            alpha = factor * q['alpha_max']
            r1 = run_pattern(u, delta, p, lad, alpha, n_own=20, n_kicks_fixed=60, stepwise=False)
            r2 = run_pattern(u, delta, p, lad, alpha, n_own=20, n_kicks_fixed=60, stepwise=True)
            same = same and (r1['change'] == r2['change'])
            maxdiff = max(maxdiff, abs(r1['min_kick'] - r2['min_kick']))
    out(f"   same outcome in all 8 runs: {same}; largest difference of the lowest kicked value: {maxdiff:.1e}")
    out("")

    # ---------------- random symmetric games ----------------
    rng = np.random.default_rng(20261216)
    n_games = 120
    out(f"2. Random symmetric games: {n_games} games, 3 to 8 actions, ladders of length 1 to 4 with (S) and mu_min > 0,")
    out("   delta uniform on [0.3, 0.97], alpha_max between 0.02 and 0.9")
    ks = []
    amaxs = []
    for gidx in range(n_games):
        ug, dg, p, lad, q = random_instance(rng)
        ks.append(len(lad))
        amaxs.append(q['alpha_max'])
        for factor in (0.97, 1.03):
            alpha = factor * q['alpha_max']
            res = run_pattern(ug, dg, p, lad, alpha)
            counts['random'] += 1
            below = factor < 1
            changed = res['change'] is not None
            if below == changed:
                mism['random'] += 1
                out(f"   MISMATCH game {gidx}: m={ug.shape[0]} k={len(lad)} factor={factor}: {describe(res, ug.shape[0])}")
            if below and not changed:
                worst_rel = max(worst_rel, abs(res['min_kick'] + res['mu_star']) / res['mu_star'])
    out(f"   ladder lengths k = 1, 2, 3, 4: {[ks.count(x) for x in (1, 2, 3, 4)]} games; "
        f"alpha_max from {min(amaxs):.3f} to {max(amaxs):.3f}")
    out(f"   runs: {counts['random']}; mismatches with the theory: {mism['random']}")
    out("")

    # ---------------- prisoner's dilemma ----------------
    out("3. Prisoner's dilemma (Corollary 6.3), (T, R, P, S) = (T, 3, 1, 0), delta = 0.95; win-stay-lose-shift = ladder p = C, k = 1, r_1 = D")
    out("   (action 0 = C, action 1 = D; a state (x, y) lists the actions of players 1 and 2)")
    R, P, S = 3.0, 1.0, 0.0
    dpd = 0.95

    def pd(T):
        return np.array([[R, S], [T, P]])      # action 0 = C, 1 = D; u[own, rival]

    for T in (4.0,):
        q = ql.ladder_quantities(pd(T), dpd, 0, [1])
        out(f"   T = {T}: mu = {q['mu_min']:.6f} (= delta (R-P) - (T-R)), lambda = {q['lam_max']:.6f} "
            f"(= (R-S) + delta (R-P)), alpha_max = {q['alpha_max']:.6f}")
        for factor in (0.97, 1.03):
            alpha = factor * q['alpha_max']
            res = run_pattern(pd(T), dpd, 0, [1], alpha)
            counts['pd'] += 1
            if (factor < 1) == (res['change'] is not None):
                mism['pd'] += 1
            out(f"     alpha = {alpha:.6f}: {describe(res, 2)}; lowest kicked value of either player "
                f"{res['min_kick_any']:.6f}, -mu_star {-res['mu_star']:.6f}")
    alpha = 0.15
    for T in (4.04, 4.08):
        q = ql.ladder_quantities(pd(T), dpd, 0, [1])
        mu_star = q['mu_star'](alpha)
        expect_change = q['mu_min'] < mu_star
        res = run_pattern(pd(T), dpd, 0, [1], alpha)
        counts['pd'] += 1
        if expect_change != (res['change'] is not None):
            mism['pd'] += 1
        out(f"   alpha = 0.15, T = {T}: mu = {q['mu_min']:.4f}, mu_star = {mu_star:.6f} | {describe(res, 2)}; "
            f"lowest kicked value of either player {res['min_kick_any']:.6f}")
        res = run_pattern(pd(T), dpd, 0, [1], alpha, n_own=80, n_kicks_fixed=80, G=4000, stepwise=True)
        out(f"     80 + 80 experiments, gaps of 4000 periods played step by step: {describe(res, 2)}; "
            f"lowest kicked value of either player {res['min_kick_any']:.6f}")
    out(f"   runs: {counts['pd']}; mismatches with the theory: {mism['pd']}")
    out("")
    out(f"Total runs {sum(counts.values())}; total mismatches {sum(mism.values())}.")
    out(f"Below the threshold, largest relative distance between the lowest kicked value and -mu_star: {worst_rel:.1e}")
    with open(os.path.join(RESULTS, 'threshold_iteration.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
