"""Theorem 5.1 (lock-in) on random games with isolated experiments, and random experiments in the logit game.

Part 1. Random two-player games with 2x2, 2x3 and 3x3 actions and seven pairs (alpha, delta). For random policies g,
a cycle c of f is kept if every unilateral deviation from c returns to c and (B1) holds for some gamma > 0:
mu_i(s,a) > (1 + delta) (E_i + gamma / (1 - alpha delta)). gamma is set to 0.999, 0.5 or 0.1 times the largest such
value. The tables start at the extremes of (N0)-(N3): on c the greedy entries are W +- gamma (or 0.999 or 0.3 times
that), the other entries W_i(s, a) + delta E' (or 0.999 times that, or W_i(s, a), or W_i(s, a) - delta E'); on R_c \ c the greedy entries are
W +- E' (or 0.999 or 0.3 times that) and the other entries 1e-9, 1e-3 or 0.5 below W - E'; outside R_c the entries are
uniform on [-3, 3]. Forty draws are placed exactly L + 1 periods apart (the shortest spacing allowed on the event I of
Theorem 5.1), each by a random player, with a uniformly drawn action (half of the draws) or with the action that does the
largest damage lambda to the other player (the other half). After the last draw 6L + 50 periods follow.
Checked in every period: (J0) state in R_c and greedy policies equal to g on R_c; (J1) |e_i(x)| <= E'_i on R_c;
(J2) Q_i(s,a) - W_i(s, a) <= delta E'_i on c; (J3) the non-prescribed entries on R_c \ c keep their initial values;
(J4) at draw times the state is on c and |e_i| <= gamma on c; conclusion (a): at most |S| - 1 consecutive periods
off c; conclusion (b): after the last draw tau, max over c of |e_i| <= E'_i rho^floor((t - tau - |S|) / l).
Tolerance: relative 1e-9 plus absolute 1e-10 (rounding in the values W). As a control, the same is run with draws only 2
periods apart, where Theorem 5.1 does not apply.

Part 2. Logit game, configurations L(p; r_1..r_k) of the ladder rule, both firms learning, random experiments with
eps_t = (t + 1e5)^(-0.75), 1e8 periods, seeds 1 and 2. Start: on R_c greedy entries equal to W and the other entries at
(p,p) equal to W_i(s, a); every other entry W - 10. Reported: the first period after which a greedy action on R_c differs from
the configuration, the largest |e| on R_c, the lowest e(pp) against -mu_star, the share of periods at (p,p), and the
number of draws.

Output: ../results/lockin_test.txt.   Usage: python -I lockin_test.py
"""
import math
import os
import sys

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True      # no cache files in the code folder
sys.path.insert(0, HERE)
import qlearning as ql  # noqa: E402

RESULTS = os.path.join(HERE, '..', 'results')
NAMES = ['J0', 'J1', 'J2', 'J3', 'J4', '(a)', '(b)']
ql_argmax = ql.argmax_first
ql_rowmax = ql.rowmax


@njit(cache=False)
def theorem_B_kernel(U1, U2, Q1, Q2, g1, g2, W1, W2, Wsa1, Wsa2, inRc, inC, Ep1, Ep2, gam, alpha, delta, s0,
                     draw_t, draw_player, draw_kind, draw_u, adv, fro1, fro2, frv1, frv2, l, nS, T_end):
    """Plays T_end periods with the given draws and checks the invariants (numba). Returns (violation counts in the
    order J0, J1, J2, J3, J4, (a), (b); worst ratios |e|/E' (J1), (Q - W(s,a))/(delta E') (J2), |e|/bound (b), |e|/gamma (J4))."""
    m1 = U1.shape[0]
    m2 = U1.shape[1]
    n = m1 * m2
    viol = np.zeros(7, dtype=np.int64)
    worst = np.zeros(4)
    rho = 1 - alpha * (1 - delta)
    s = s0
    k = 0
    off = 0
    last = -1
    nd = draw_t.shape[0]
    for t in range(T_end):
        a1 = ql_argmax(Q1[s])
        a2 = ql_argmax(Q2[s])
        if k < nd and t == draw_t[k]:
            # (J4) at the draw time
            if not inC[s]:
                viol[4] += 1
            for x in range(n):
                if inC[x]:
                    e1 = abs(Q1[x, g1[x]] - W1[x])
                    e2 = abs(Q2[x, g2[x]] - W2[x])
                    if e1 > gam * (1 + 1e-9) + 1e-10 or e2 > gam * (1 + 1e-9) + 1e-10:
                        viol[4] += 1
                    worst[3] = max(worst[3], max(e1, e2) / gam)
            if draw_kind[k] == 1:
                b = adv[draw_player[k], s]
            else:
                b = int(draw_u[k] * (m1 if draw_player[k] == 0 else m2))
            if draw_player[k] == 0:
                a1 = b
            else:
                a2 = b
            last = t
            k += 1
        s2 = a1 * m2 + a2
        Q1[s, a1] = (1 - alpha) * Q1[s, a1] + alpha * (U1[a1, a2] + delta * ql_rowmax(Q1[s2]))
        Q2[s, a2] = (1 - alpha) * Q2[s, a2] + alpha * (U2[a1, a2] + delta * ql_rowmax(Q2[s2]))
        s = s2
        # invariants at the new time
        if not inRc[s]:
            viol[0] += 1
        for x in range(n):
            if inRc[x]:
                if ql_argmax(Q1[x]) != g1[x] or ql_argmax(Q2[x]) != g2[x]:
                    viol[0] += 1
                e1 = abs(Q1[x, g1[x]] - W1[x])
                e2 = abs(Q2[x, g2[x]] - W2[x])
                if e1 > Ep1 * (1 + 1e-9) + 1e-10 or e2 > Ep2 * (1 + 1e-9) + 1e-10:
                    viol[1] += 1
                worst[0] = max(worst[0], max(e1 / Ep1, e2 / Ep2))
                for a in range(m1):
                    if fro1[x, a] and Q1[x, a] != frv1[x, a]:
                        viol[3] += 1
                for a in range(m2):
                    if fro2[x, a] and Q2[x, a] != frv2[x, a]:
                        viol[3] += 1
            if inC[x]:
                for a in range(m1):
                    if a != g1[x]:
                        z = Q1[x, a] - Wsa1[x, a]
                        if z > delta * Ep1 * (1 + 1e-9) + 1e-10:
                            viol[2] += 1
                        if delta * Ep1 > 0:
                            worst[1] = max(worst[1], z / (delta * Ep1))
                for a in range(m2):
                    if a != g2[x]:
                        z = Q2[x, a] - Wsa2[x, a]
                        if z > delta * Ep2 * (1 + 1e-9) + 1e-10:
                            viol[2] += 1
                        if delta * Ep2 > 0:
                            worst[1] = max(worst[1], z / (delta * Ep2))
        if inC[s]:
            off = 0
        else:
            off += 1
            if off > nS - 1:
                viol[5] += 1
        if k == nd and last >= 0:
            tau = last + 1
            tt = t + 1
            if tt > tau + nS:
                q = (tt - tau - nS) // l
                mx1 = 0.0
                mx2 = 0.0
                for x in range(n):
                    if inC[x]:
                        mx1 = max(mx1, abs(Q1[x, g1[x]] - W1[x]))
                        mx2 = max(mx2, abs(Q2[x, g2[x]] - W2[x]))
                b1 = Ep1 * rho ** q
                b2 = Ep2 * rho ** q
                if mx1 > b1 * (1 + 1e-9) + 1e-10 or mx2 > b2 * (1 + 1e-9) + 1e-10:
                    viol[6] += 1
                if b1 > 1e-8:
                    worst[2] = max(worst[2], mx1 / b1)
                if b2 > 1e-8:
                    worst[2] = max(worst[2], mx2 / b2)
    return viol, worst



def find_instance(rng, m1, m2, alpha, delta):
    """Random game, policies and a cycle with returning deviations and (B1) for some gamma > 0."""
    n = m1 * m2
    for _ in range(4000):
        U1 = rng.uniform(0, 1, size=(m1, m2))
        U2 = rng.uniform(0, 1, size=(m1, m2))
        if rng.random() < 0.5:        # payoffs that depend mostly on the own action: small impacts
            U1 = 0.05 * U1 + (np.arange(m1)[:, None] == 0)
            U2 = 0.05 * U2 + (np.arange(m2)[None, :] == 0)
        g1 = rng.integers(0, m1, size=n)
        g2 = rng.integers(0, m2, size=n)
        cycles = {}
        for s in range(n):
            c = ql.cycle_from(g1, g2, s, m2)
            cycles[min(c)] = c
        cl = list(cycles.values())
        rng.shuffle(cl)
        for c in cl:
            q = ql.deviation_quantities(U1, U2, g1, g2, delta, c)
            if not all(x[4] for x in q['mu']):
                continue
            E = [alpha * q['lam_bar'][i] / (1 - alpha * delta) for i in (0, 1)]
            mu = [min(x[3] for x in q['mu'] if x[0] == i) for i in (0, 1)]
            gmax = min((mu[i] / (1 + delta) - E[i]) * (1 - alpha * delta) for i in (0, 1))
            if gmax <= 0:
                continue
            gam = gmax * float(rng.choice([0.999, 0.5, 0.1]))
            return U1.astype(np.float64), U2.astype(np.float64), g1.astype(np.int64), g2.astype(np.int64), c, q, E, gam
    return None


def r_c(g1, g2, c, m1, m2):
    """R_c: the cycle and the f-orbits of all states reached by one unilateral deviation from it."""
    R = set(c)
    for s in c:
        for i, size in ((0, m1), (1, m2)):
            for a in range(size):
                x = ql.dev_state(i, s, a, g1, g2, m2)
                while x not in R:
                    R.add(x)
                    x = int(g1[x]) * m2 + int(g2[x])
    return R


def trial(rng, m1, m2, alpha, delta, ndraws=40, spacing=None):
    inst = find_instance(rng, m1, m2, alpha, delta)
    if inst is None:
        return None
    U1, U2, g1, g2, c, q, E, gam = inst
    n = m1 * m2
    W1, W2 = q['W']
    Ep = [E[i] + gam / (1 - alpha * delta) for i in (0, 1)]
    rho = 1 - alpha * (1 - delta)
    l = len(c)
    L = n + l * math.ceil(math.log(max(Ep) / gam) / math.log(1 / rho))
    R = r_c(g1, g2, c, m1, m2)
    Wsa1 = np.array([[U1[a, g2[s]] + delta * W1[a * m2 + g2[s]] for a in range(m1)] for s in range(n)])
    Wsa2 = np.array([[U2[g1[s], a] + delta * W2[g1[s] * m2 + a] for a in range(m2)] for s in range(n)])
    Q1 = rng.uniform(-3, 3, size=(n, m1))
    Q2 = rng.uniform(-3, 3, size=(n, m2))
    fro1 = np.zeros((n, m1), dtype=np.bool_)
    fro2 = np.zeros((n, m2), dtype=np.bool_)
    cset = set(c)
    for x in R:
        for Q, Wsa, W, g, fro, size, i in ((Q1, Wsa1, W1, g1, fro1, m1, 0), (Q2, Wsa2, W2, g2, fro2, m2, 1)):
            if x in cset:
                Q[x, g[x]] = W[x] + rng.choice([-1, 1]) * gam * rng.choice([1.0, 0.999, 0.3])
                for a in range(size):
                    if a != g[x]:
                        Q[x, a] = Wsa[x, a] + delta * Ep[i] * rng.choice([1.0, 0.999, 0.0, -1.0])
            else:
                Q[x, g[x]] = W[x] + rng.choice([-1, 1]) * Ep[i] * rng.choice([1.0, 0.999, 0.3])
                for a in range(size):
                    if a != g[x]:
                        Q[x, a] = W[x] - Ep[i] - rng.choice([1e-9, 1e-3, 0.5])
                        fro[x, a] = True
    for x in R:
        assert ql.argmax_first(Q1[x]) == g1[x] and ql.argmax_first(Q2[x]) == g2[x], "start violates (N0)"
    inRc = np.zeros(n, dtype=np.bool_)
    inC = np.zeros(n, dtype=np.bool_)
    inRc[list(R)] = True
    inC[c] = True
    # most damaging action of each player at each state of c (largest impact on the other player)
    adv = np.zeros((2, n), dtype=np.int64)
    for s in c:
        for j, size in ((0, m1), (1, m2)):
            i = 1 - j
            Wi, Ui = (W1, U1) if i == 0 else (W2, U2)
            best, bv = 0, -np.inf
            for b in range(size):
                d = ql.dev_state(j, s, b, g1, g2, m2)
                val = Wi[s] - (Ui[d // m2, d % m2] + delta * Wi[d])
                if b != (g1[s] if j == 0 else g2[s]) and val > bv:
                    best, bv = b, val
            adv[j, s] = best
    gap = L + 1 if spacing is None else spacing
    first = int(rng.integers(0, gap + 1))
    draw_t = np.array([first + h * gap for h in range(ndraws)], dtype=np.int64)
    draw_player = rng.integers(0, 2, size=ndraws).astype(np.int64)
    draw_kind = rng.integers(0, 2, size=ndraws).astype(np.int64)
    draw_u = rng.uniform(0, 1, size=ndraws)
    T_end = int(draw_t[-1] + 6 * L + 50)
    s0 = int(rng.choice(c))
    viol, worst = theorem_B_kernel(U1, U2, Q1, Q2, g1, g2, W1, W2, Wsa1, Wsa2, inRc, inC, Ep[0], Ep[1], gam, alpha, delta,
                                   s0, draw_t, draw_player, draw_kind, draw_u, adv, fro1, fro2, Q1.copy(), Q2.copy(),
                                   l, n, T_end)
    return dict(viol=viol, worst=worst, L=L, l=l, periods=T_end)


def part1(out):
    rng = np.random.default_rng(1216)
    params = [(0.15, 0.95), (0.01, 0.5), (0.5, 0.0), (0.99, 0.3), (0.9, 0.9), (0.05, 0.99), (0.3, 0.6)]
    sizes = [(2, 2), (2, 3), (3, 3)]
    out("Part 1. Theorem 5.1 on random games: draws exactly L + 1 periods apart, tables at the extremes of (N0)-(N3)")
    out("   alpha  delta  actions | instances  longest L  violations by type (J0 J1 J2 J3 J4 (a) (b))  worst |e|/E'  "
        "worst (Q-W(s,a))/(delta E')  worst |e|/bound(b)  worst |e|/gamma at draws")
    tot = 0
    totbad = 0
    allw = np.zeros(4)
    for alpha, delta in params:
        for m1, m2 in sizes:
            viol = np.zeros(7, dtype=np.int64)
            worst = np.zeros(4)
            cnt = 0
            Lmax = 0
            for _ in range(6):
                r = trial(rng, m1, m2, alpha, delta)
                if r is None:
                    continue
                cnt += 1
                viol += r['viol']
                worst = np.maximum(worst, r['worst'])
                Lmax = max(Lmax, r['L'])
                totbad += int(r['viol'].sum() > 0)
            tot += cnt
            allw = np.maximum(allw, worst)
            out(f"   {alpha:<5}  {delta:<5}  {m1}x{m2}     | {cnt:9d}  {Lmax:9d}  {' '.join(str(v) for v in viol):24s}"
                f"  {worst[0]:.6f}      {worst[1]:.6f}                {worst[2]:.6f}            {worst[3]:.6f}")
    out(f"   instances {tot}; instances with a violation: {totbad}")
    out("   (a ratio of 1 means that the bound is attained; worst ratios below 1 mean no violation)")
    # control: draws two periods apart (outside the event I)
    bad = 0
    cnt = 0
    for _ in range(60):
        alpha, delta = params[int(rng.integers(len(params)))]
        m1, m2 = sizes[int(rng.integers(2))]
        r = trial(rng, m1, m2, alpha, delta, ndraws=60, spacing=2)
        if r is None:
            continue
        cnt += 1
        bad += int(r['viol'].sum() > 0)
    out(f"   control, draws only 2 periods apart (Theorem 5.1 does not apply): {bad} of {cnt} runs break an invariant")
    return totbad


def part2(out):
    game = ql.logit_game()
    u = game['U1']
    U1, U2 = game['U1'], game['U2']
    m = u.shape[0]
    delta = ql.DELTA
    t1, theta, tmax = 1e5, 0.75, 100_000_000
    out("")
    out("Part 2. Logit game, random experiments, eps_t = (t + 1e5)^(-0.75), 1e8 periods, seeds 1 and 2")
    N = 10 ** 6
    tt = np.arange(N, dtype=np.float64) + t1
    x = N + t1          # tail by the Euler-Maclaurin formula, error below 1e-12
    sum_eps2 = float(np.sum(tt ** (-2 * theta))) + x ** (1 - 2 * theta) / (2 * theta - 1) + 0.5 * x ** (-2 * theta)
    out(f"   sum over t >= 0 of eps_t^2 = {sum_eps2:.6f}; below the threshold the start lies in the set of Proposition 6.2 (b)")
    out("   for every gamma <= (mu_min - mu_star)/3; with the largest gamma the lock-in bound 1 - (1 + 4L) sum eps_t^2 is shown")
    out("   p  k  ladder  alpha     alpha_max  (S)  expected | seed: first change on R_c (period), max |e| on R_c, "
        "lowest e(pp), -mu_star, share at (p,p), draws")
    cases = [(13, 1, 0.05), (6, 1, 0.15), (10, 1, 0.15), (13, 1, 0.15), (13, 1, 0.2), (13, 1, 0.25), (12, 1, 0.2),
             (12, 1, 0.25)]
    for (p, k) in ((13, 1), (13, 2), (10, 1)):
        am = ql.ladder_quantities(u, delta, p, ql.ladder_rule(u, p, k))['alpha_max']
        cases += [(p, k, 0.97 * am), (p, k, 1.03 * am)]
    for (p, k, alpha) in cases:
        lad = ql.ladder_rule(u, p, k)
        q = ql.ladder_quantities(u, delta, p, lad)
        g = ql.ladder_policy(m, p, lad)
        W1 = ql.policy_values(U1, g, g, delta)
        W2 = ql.policy_values(U2, g, g, delta)
        pos = ql.return_path_positions(m, p, lad)
        watch = np.zeros(m * m, dtype=np.bool_)
        watch[list(pos)] = True
        pp = p * m + p
        Q1 = np.repeat((W1 - 10.0)[:, None], m, axis=1)
        Q2 = np.repeat((W2 - 10.0)[:, None], m, axis=1)
        Q1[np.arange(m * m), g] = W1
        Q2[np.arange(m * m), g] = W2
        for a in range(m):
            if a != p:
                Q1[pp, a] = U1[a, p] + delta * W1[a * m + p]
                Q2[pp, a] = U2[p, a] + delta * W2[p * m + a]
        mu_star = q['mu_star'](alpha)
        if q['alpha_max'] is None:
            exp = 'mu_min<=0'
        elif alpha < q['alpha_max']:
            exp = 'below' if q['cond_S'] else 'below,(S)fails'
        else:
            exp = 'above'
        if exp.startswith('below') and q['cond_S']:
            gam = (q['mu_min'] - mu_star) / 3
            rho = 1 - alpha * (1 - delta)
            L = (k + 3) + math.ceil(math.log((mu_star + gam) / gam) / math.log(1 / rho))
            bound = f"L = {L}, bound {1 - (1 + 4 * L) * sum_eps2:.3f}"
        else:
            bound = "no bound"
        res = []
        for seed in (1, 2):
            first, maxe, mine, on, nd = ql.session_power_schedule(U1, U2, Q1.copy(), Q2.copy(), g, g, W1, W2, watch,
                                                                  pp, alpha, delta, t1, theta, tmax, seed, pp)
            share = on / (first + 1 if first >= 0 else tmax)
            res.append(f"{seed}: {'none' if first < 0 else first}, {maxe:.4f}, {mine:.4f}, {-mu_star:.4f}, {share:.5f}, {nd}")
        out(f"   {p:2d} {k}  {'-'.join(map(str, lad)):6s}  {alpha:.5f}  {q['alpha_max']:.5f}   "
            f"{'yes' if q['cond_S'] else 'no '}  {exp:9s}| " + ' | '.join(res) + f" | {bound}")
    out("   (share at (p,p) is computed up to the first change)")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    lines = []
    part1(lines.append)
    part2(lines.append)
    with open(os.path.join(RESULTS, 'lockin_test.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
