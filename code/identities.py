"""Symbolic check (SymPy, exact) of the closed forms of the learning-rate threshold.

1. Fixed point of the kicked value (Proposition 6.2, proof of (a)), k = 1..5: in the run of rival experiments, player 1's
   entries e(o), e(r_1 r_1), ..., e(r_k r_k) and the kicked value K of e(pp) satisfy, at a fixed point of the updates
   (e(pp) repaired to 0 before each kick):
       K = -alpha lambda + alpha delta e(o),   e(o) = (1-alpha) e(o) + alpha delta e(r_1 r_1),
       e(r_h r_h) = (1-alpha) e(r_h r_h) + alpha delta e(r_{h+1} r_{h+1}) (h < k),   e(r_k r_k) = (1-alpha) e(r_k r_k) + alpha delta K.
   The unique solution is K = -mu_star = -alpha lambda / (1 - alpha delta^(k+2)), e(r_h r_h) = delta^(k+1-h) K,
   e(o) = delta^(k+1) K. The linear part of the recursion of one excursion is also checked to be non-negative with
   row sums at most rho = 1 - alpha (1 - delta) (in exact rational arithmetic, for 200 random parameter points).
2. The values of the configuration, k = 1..5: v - delta V_1 = X = pi(p) + delta PUN, mu(a) = X - pi_dev(a|p),
   lambda(b) = X - pi_hit(p|b), from the Bellman equations of the configuration.
3. The form in primitives: mu_min - mu_star = (1 - a') [ (delta PUN - GAIN) - a'/(1-a') (pi_dev* - pi_hit_min) ],
   a' = alpha / (1 - alpha delta^(k+2)).
4. The alpha_max identity: mu_min (1 - alpha delta^(k+2)) - alpha lambda_max = (lambda_max + mu_min delta^(k+2)) (alpha_max - alpha).
5. The prisoner's dilemma (Corollary 6.3), k = 1, p = C, r_1 = D: mu = delta (R-P) - (T-R), lambda = (R-S) + delta (R-P),
   mu_star = alpha lambda / (1 - alpha delta^3), alpha_max = mu / (lambda + mu delta^3).
6. The ratio of the sufficient margin (1+delta) E (Theorem 5.1, gamma -> 0) to the necessary margin
   alpha lambda - alpha delta E (Theorem 4.1 (iv)) at lambda = lambda_bar, E = alpha lambda_bar / (1 - alpha delta):
   (1 + delta) / (1 - 2 alpha delta).
7. Theorem 4.1 (iv) written out: alpha lambda - alpha delta E = alpha lambda - alpha^2 delta lambda_bar / (1 - alpha delta).

Output: ../results/identities.txt.   Usage: python -I identities.py
"""
import os
import random

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')

alpha, delta, lam, pip, pdev, phit, pdevs, phitmin = sp.symbols(
    'alpha delta lambda pi_p pi_dev pi_hit pi_dev_star pi_hit_min', real=True)
R, P, S, T = sp.symbols('R P S T', real=True)


def is_zero(expr):
    return sp.simplify(sp.together(sp.expand(expr))) == 0


def check_fixed_point(k):
    K = sp.Symbol('K')
    eo = sp.Symbol('e_o')
    er = sp.symbols(f'e_r1:{k + 1}')
    eqs = [sp.Eq(K, -alpha * lam + alpha * delta * eo),
           sp.Eq(eo, (1 - alpha) * eo + alpha * delta * er[0])]
    for h in range(k - 1):
        eqs.append(sp.Eq(er[h], (1 - alpha) * er[h] + alpha * delta * er[h + 1]))
    eqs.append(sp.Eq(er[k - 1], (1 - alpha) * er[k - 1] + alpha * delta * K))
    sol = sp.solve(eqs, [K, eo, *er], dict=True)
    assert len(sol) == 1
    sol = sol[0]
    mu_star = alpha * lam / (1 - alpha * delta ** (k + 2))
    ok = is_zero(sol[K] + mu_star)
    ok = ok and is_zero(sol[eo] - delta ** (k + 1) * sol[K])
    for h in range(1, k + 1):
        ok = ok and is_zero(sol[er[h - 1]] - delta ** (k + 1 - h) * sol[K])
    return ok


def excursion_matrix(k, a, d):
    """Linear part of one excursion of the rival run, acting on (e(o), e(r_1), ..., e(r_k)) of the previous excursion:
    K = alpha delta e(o)_old (+ constant); e(o) <- (1-a) e(o) + a d e(r_1); e(r_h) <- (1-a) e(r_h) + a d e(r_{h+1});
    e(r_k) <- (1-a) e(r_k) + a d K (reading the new kick). Updates happen in this order, each reading old values of
    the later states."""
    n = k + 1
    M = sp.zeros(n, n)
    # kick row (not a state of the vector): K = a d e(o)
    Krow = sp.zeros(1, n)
    Krow[0] = a * d
    for v in range(n):
        M[v, v] = 1 - a
        if v < n - 1:
            M[v, v + 1] = a * d
        else:
            M[v, :] = M[v, :] + a * d * Krow
    return M


def check_values(k):
    """Bellman equations of the configuration: v = pi_p + delta v; W(r_k r_k) = pi_p + delta v;
    W(r_h r_h) = pi(r_{h+1}) + delta W(r_{h+1} r_{h+1}); W(o) = pi(r_1) + delta W(r_1 r_1) = V_1."""
    pr = sp.symbols(f'pi_r1:{k + 1}')
    v = pip / (1 - delta)
    Wr = [None] * k
    Wr[k - 1] = pip + delta * v
    for h in range(k - 2, -1, -1):
        Wr[h] = pr[h + 1] + delta * Wr[h + 1]
    V1 = pr[0] + delta * Wr[0]
    V1_closed = sum(delta ** h * pr[h] for h in range(k)) + delta ** k * v
    PUN = sum(delta ** h * (pip - pr[h]) for h in range(k))
    X = pip + delta * PUN
    ok = is_zero(V1 - V1_closed) and is_zero(v - delta * V1 - X)
    mu_a = v - (pdev + delta * V1)          # deviation a at (p,p), then the state (a,p) is "other"
    lam_b = v - (phit + delta * V1)         # rival plays b at (p,p)
    ok = ok and is_zero(mu_a - (X - pdev)) and is_zero(lam_b - (X - phit))
    # 3. form in primitives
    GAIN = pdevs - pip
    mu_min = X - pdevs
    lam_max = X - phitmin
    ap = alpha / (1 - alpha * delta ** (k + 2))
    mu_star = ap * lam_max
    ok3 = is_zero((mu_min - mu_star) - (1 - ap) * ((delta * PUN - GAIN) - ap / (1 - ap) * (pdevs - phitmin)))
    ok3 = ok3 and is_zero(mu_min - (delta * PUN - GAIN))
    # 4. alpha_max identity
    amax = mu_min / (lam_max + mu_min * delta ** (k + 2))
    ok4 = is_zero(mu_min * (1 - alpha * delta ** (k + 2)) - alpha * lam_max
                  - (lam_max + mu_min * delta ** (k + 2)) * (amax - alpha))
    return ok, ok3, ok4


def main():
    os.makedirs(RESULTS, exist_ok=True)
    lines = []
    out = lines.append
    out("Symbolic check of the closed forms (SymPy " + sp.__version__ + ", exact arithmetic)")
    out("")
    allok = True
    for k in range(1, 6):
        a = check_fixed_point(k)
        b, c, d = check_values(k)
        allok = allok and a and b and c and d
        out(f"k = {k}: fixed point K = -mu_star, e(r_h) = delta^(k+1-h) K, e(o) = delta^(k+1) K: {a}; "
            f"values v - delta V_1 = X, mu = X - pi_dev, lambda = X - pi_hit: {b}; form in primitives: {c}; "
            f"alpha_max identity: {d}")
    # non-negativity and row sums of the excursion map, on a grid of rational parameters
    rng = random.Random(12)
    worst = None
    okm = True
    for _ in range(200):
        k = rng.randint(1, 5)
        a = sp.Rational(rng.randint(1, 99), 100)
        d = sp.Rational(rng.randint(0, 99), 100)
        M = excursion_matrix(k, a, d)
        rho = 1 - a * (1 - d)
        rows = [sum(M[v, :]) for v in range(k + 1)]
        okm = okm and all(x >= 0 for x in M) and all(r <= rho for r in rows)
        gap = min(rho - r for r in rows)
        worst = gap if worst is None else min(worst, gap)
    allok = allok and okm
    out(f"Linear part of one excursion of the rival run: non-negative with row sums <= rho in 200 exact rational cases "
        f"(k = 1..5, alpha, delta on a grid of hundredths): {okm}; smallest slack {worst}")
    # 5. prisoner's dilemma
    mu_pd = (R + delta * (R - P)) - T
    lam_pd = (R + delta * (R - P)) - S
    ok5 = is_zero(mu_pd - (delta * (R - P) - (T - R))) and is_zero(lam_pd - ((R - S) + delta * (R - P)))
    mu_star_pd = alpha * lam_pd / (1 - alpha * delta ** 3)
    amax_pd = mu_pd / (lam_pd + mu_pd * delta ** 3)
    ok5 = ok5 and is_zero(sp.solve(sp.Eq(mu_pd, alpha * lam_pd / (1 - alpha * delta ** 3)), alpha)[0] - amax_pd)
    allok = allok and ok5
    out(f"Prisoner's dilemma (k = 1, pi(p) = R, pi(r_1) = P, pi_dev* = T, pi_hit_min = S): mu = delta(R-P) - (T-R), "
        f"lambda = (R-S) + delta(R-P), mu = mu_star at alpha = mu/(lambda + mu delta^3): {ok5}")
    ok5b = is_zero(mu_star_pd - alpha * ((R - S) + delta * (R - P)) / (1 - alpha * delta ** 3))
    allok = allok and ok5b
    out(f"   mu_star = alpha ((R-S) + delta (R-P)) / (1 - alpha delta^3): {ok5b}")
    # 6. ratio
    lb = sp.Symbol('lambda_bar', positive=True)
    E = alpha * lb / (1 - alpha * delta)
    ratio = sp.simplify(((1 + delta) * E) / (alpha * lb - alpha * delta * E))
    ok6 = is_zero(ratio - (1 + delta) / (1 - 2 * alpha * delta))
    # 7. Theorem 4.1 (iv) written out
    ok7 = is_zero((alpha * lam - alpha * delta * E) - (alpha * lam - alpha ** 2 * delta * lb / (1 - alpha * delta)))
    allok = allok and ok6 and ok7
    out(f"Ratio of the sufficient margin (1+delta) E to the necessary margin alpha lambda_bar - alpha delta E: "
        f"{ratio}; equals (1+delta)/(1-2 alpha delta): {ok6}")
    out(f"alpha lambda - alpha delta E = alpha lambda - alpha^2 delta lambda_bar/(1 - alpha delta): {ok7}")
    out("")
    out(f"All identities hold: {allok}")
    with open(os.path.join(RESULTS, 'identities.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    assert allok


if __name__ == '__main__':
    main()
