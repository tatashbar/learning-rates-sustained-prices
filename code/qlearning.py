"""Shared library: memory-one Q-learning of two players, the logit pricing game, policy values and cycles.

Model (Section 3 of the paper). Two players with finite action sets A_1 = {0..m1-1}, A_2 = {0..m2-1}. The state is
the pair of last actions, coded s = a1 * m2 + a2. Player i keeps a table Q_i[s, a]. The greedy action at s is the
first maximiser of Q_i[s, .] (smallest index among ties). In period t player i plays the greedy action, except that
with probability eps_t it draws an action uniformly from A_i (a "draw"); then only the entry (s_t, a_i,t) of each
table is updated:
    Q_i[s, a_i] <- (1 - alpha) Q_i[s, a_i] + alpha * ( u_i(s') + delta * max_a Q_i[s', a] ),   s' = (a_1, a_2).
All computations are in double precision. The functions marked "numba" are compiled with numba (no cache files are
written).
"""
import numpy as np
from numba import njit

# ----------------------------------------------------------------------------------------------------------------
# The logit pricing game of Calvano, Calzolari, Denicolo and Pastorello (2020), baseline parameters
# ----------------------------------------------------------------------------------------------------------------
LOGIT = dict(a=2.0, a0=0.0, mu=0.25, c=1.0)
DELTA = 0.95          # discount factor of the baseline
M_PRICES = 15         # number of grid prices
XI = 0.1              # the grid extends 10 percent of (p_M - p_N) beyond the Nash and monopoly prices


def logit_profit(p_own, p_rival, a=2.0, a0=0.0, mu=0.25, c=1.0):
    """Stage profit of a firm charging p_own when the rival charges p_rival (two firms, outside good a0)."""
    e_own = np.exp((a - p_own) / mu)
    e_riv = np.exp((a - p_rival) / mu)
    return (p_own - c) * e_own / (e_own + e_riv + np.exp(a0 / mu))


def _bisect(fun, lo, hi, n=200):
    """Root of a continuous function with fun(lo) < 0 < fun(hi), by bisection to machine precision."""
    flo = fun(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if (fun(mid) < 0) == (flo < 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def logit_benchmarks(a=2.0, a0=0.0, mu=0.25, c=1.0):
    """Symmetric Nash price p_N and joint-profit (monopoly) price p_M of the continuous two-firm game, from the
    first-order conditions:  p - c = mu / (1 - s(p)),  with s the own share (Nash) or the total share (monopoly)."""
    def own_share(p):
        e = np.exp((a - p) / mu)
        return e / (2 * e + np.exp(a0 / mu))

    def total_share(p):
        return 2 * own_share(p)

    p_n = _bisect(lambda p: (p - c) * (1 - own_share(p)) - mu, c, c + 10 * mu)
    p_m = _bisect(lambda p: (p - c) * (1 - total_share(p)) - mu, c, c + 10 * mu)
    return p_n, p_m


def logit_game(m=M_PRICES, xi=XI, **par):
    """Grid of m equally spaced prices from p_N - xi (p_M - p_N) to p_M + xi (p_M - p_N).
    Returns a dict with prices, U1[a1, a2], U2[a1, a2], p_N, p_M, pi_N, pi_M (profits at the continuous benchmarks)."""
    kw = dict(LOGIT)
    kw.update(par)
    p_n, p_m = logit_benchmarks(**kw)
    prices = np.linspace(p_n - xi * (p_m - p_n), p_m + xi * (p_m - p_n), m)
    U1 = np.array([[logit_profit(prices[i], prices[j], **kw) for j in range(m)] for i in range(m)])
    return dict(prices=prices, U1=U1, U2=U1.T.copy(), pN=p_n, pM=p_m,
                piN=logit_profit(p_n, p_n, **kw), piM=logit_profit(p_m, p_m, **kw))


def profit_gain(avg_profit, piN, piM):
    """Profit gain (pi - pi_N) / (pi_M - pi_N): 0 at the Nash profit, 1 at the monopoly profit."""
    return (avg_profit - piN) / (piM - piN)


# ----------------------------------------------------------------------------------------------------------------
# Policies, values, margins and impacts (definitions of the paper)
# ----------------------------------------------------------------------------------------------------------------
def successor(g1, g2, m2):
    """Greedy successor map f(s) = (g_1(s), g_2(s)) as an array of state codes."""
    return g1 * m2 + g2


def policy_values(U, g1, g2, delta):
    """W_i for the payoff matrix U of player i: the unique solution of W(s) = u_i(f(s)) + delta W(f(s))."""
    m2 = U.shape[1]
    n = len(g1)
    f = successor(g1, g2, m2)
    P = np.zeros((n, n))
    P[np.arange(n), f] = 1.0
    r = U[g1, g2]
    return np.linalg.solve(np.eye(n) - delta * P, r)


def cycle_from(g1, g2, s, m2):
    """The cycle of f that the f-orbit of s enters, as a list of states in the order of play."""
    seen = {}
    path = []
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = int(g1[s]) * m2 + int(g2[s])
    return path[seen[s]:]


def dev_state(i, s, a, g1, g2, m2):
    """dev_i(s, a): player i plays a at s, the other player plays its policy action."""
    return a * m2 + int(g2[s]) if i == 0 else int(g1[s]) * m2 + a


def deviation_quantities(U1, U2, g1, g2, delta, cyc):
    """For a pair of policies and a cycle c of f: margins mu_i(s,a), impacts lambda_i(s,b) and the returning flags
    for all s on c.  Returns dict with
      W        : [W_1, W_2]
      mu       : list of (i, s, a, mu_i(s,a), returning)          for a != g_i(s)
      lam      : dict (i, s) -> array of lambda_i(s, b) over b != g_j(s)   (impact on i of j's deviation)
      lam_bar  : [lambda_bar_1, lambda_bar_2] = max |lambda_i(s,b)| over s on c, b != g_j(s)."""
    m1, m2 = U1.shape
    W = [policy_values(U1, g1, g2, delta), policy_values(U2, g1, g2, delta)]
    U = [U1, U2]
    g = [g1, g2]
    sizes = [m1, m2]
    cset = set(cyc)
    mu = []
    lam = {}
    lam_bar = [0.0, 0.0]
    for s in cyc:
        for i in (0, 1):
            j = 1 - i
            for a in range(sizes[i]):
                if a == g[i][s]:
                    continue
                d = dev_state(i, s, a, g1, g2, m2)
                a1, a2 = divmod(d, m2)
                D = U[i][a1, a2] + delta * W[i][d]
                ret = set(cycle_from(g1, g2, d, m2)) == cset
                mu.append((i, s, a, W[i][s] - D, ret))
            vals = []
            for b in range(sizes[j]):
                if b == g[j][s]:
                    continue
                d = dev_state(j, s, b, g1, g2, m2)
                a1, a2 = divmod(d, m2)
                vals.append(W[i][s] - (U[i][a1, a2] + delta * W[i][d]))
            lam[(i, s)] = np.array(vals)
            lam_bar[i] = max(lam_bar[i], float(np.max(np.abs(vals))))
    return dict(W=W, mu=mu, lam=lam, lam_bar=lam_bar)


def theorem_A_checks(U1, U2, g1, g2, delta, alpha, cyc, tol=1e-9):
    """Conditions of Theorem 4.1 for the candidate family K = {c}:
      all_return  : every unilateral deviation from c returns to c            (part (i));
      share_return: share of unilateral deviations from c that return;
      one_shot    : mu_i(s,a) >= 0 for every s on c, i, a != g_i(s)           (no profitable one-shot deviation);
      cond_iv     : for every RETURNING deviation (s,i,a):  mu_i(s,a) >= 0 and
                    mu_i(s,a) >= alpha lambda_i(s,b) - alpha delta E_i for all b != g_j(s),
                    E_i = alpha lambda_bar_i / (1 - alpha delta)                (part (iv), exact form);
      cond_i_iv   : all_return and cond_iv.
    The tolerance tol absorbs rounding in the linear solves."""
    q = deviation_quantities(U1, U2, g1, g2, delta, cyc)
    E = [alpha * q['lam_bar'][i] / (1 - alpha * delta) for i in (0, 1)]
    n_ret = sum(1 for x in q['mu'] if x[4])
    one_shot = all(x[3] >= -tol for x in q['mu'])
    cond_iv = True
    for (i, s, a, mu, ret) in q['mu']:
        if not ret:
            continue
        need = max(0.0, alpha * float(np.max(q['lam'][(i, s)])) - alpha * delta * E[i])
        if mu < need - tol:
            cond_iv = False
            break
    all_ret = n_ret == len(q['mu'])
    return dict(all_return=all_ret, share_return=n_ret / len(q['mu']), one_shot=one_shot, cond_iv=cond_iv,
                cond_i_iv=all_ret and cond_iv, mu_min=min(x[3] for x in q['mu']), E=E, lam_bar=q['lam_bar'])


# ----------------------------------------------------------------------------------------------------------------
# Price and ladder in a symmetric two-player game (Proposition 6.2)
# ----------------------------------------------------------------------------------------------------------------
def ladder_policy(m, p, ladder):
    """Configuration L(p; r_1..r_k) for a symmetric game with m actions (both players use the same policy):
    play p after (p,p); r_{h+1} after (r_h, r_h) for h < k; p after (r_k, r_k); r_1 after every other state."""
    k = len(ladder)
    assert len(set(ladder) | {p}) == k + 1, "ladder prices must be distinct and different from p"
    g = np.full(m * m, ladder[0], dtype=np.int64)
    g[p * m + p] = p
    for h, r in enumerate(ladder):
        g[r * m + r] = ladder[h + 1] if h + 1 < k else p
    return g


def ladder_quantities(u, delta, p, ladder):
    """Closed forms of Proposition 6.2 for a symmetric game with own-payoff matrix u[x, y] (own action x, rival y).
    Returns dict with X, PUN, GAIN, pi_p, pi_dev_star, a_star, pi_hit_min, b_star, pi_hit_max, mu_min, lam_max,
    cond_S (lambda(b) >= 0 for all b != p) and the function mu_star(alpha) and alpha_max (None if mu_min <= 0)."""
    m = u.shape[0]
    k = len(ladder)
    pi_p = u[p, p]
    PUN = sum(delta ** h * (pi_p - u[r, r]) for h, r in enumerate(ladder))
    X = pi_p + delta * PUN
    others = [x for x in range(m) if x != p]
    a_star = max(others, key=lambda a: (u[a, p], -a))
    b_star = min(others, key=lambda b: (u[p, b], b))
    pi_dev_star = u[a_star, p]
    pi_hit_min = u[p, b_star]
    pi_hit_max = max(u[p, b] for b in others)
    mu_min = X - pi_dev_star
    lam_max = X - pi_hit_min
    den = lam_max + mu_min * delta ** (k + 2)
    amax = mu_min / den if (mu_min > 0 and den > 0) else None
    return dict(k=k, X=X, PUN=PUN, GAIN=pi_dev_star - pi_p, pi_p=pi_p, pi_dev_star=pi_dev_star, a_star=a_star,
                pi_hit_min=pi_hit_min, b_star=b_star, pi_hit_max=pi_hit_max, mu_min=mu_min, lam_max=lam_max,
                cond_S=bool(pi_hit_max <= X), alpha_max=amax,
                mu_star=lambda alpha: alpha * lam_max / (1 - alpha * delta ** (k + 2)))


def ladder_rule(u, p, k):
    """The ladder used for the logit tables: the k actions other than p with the lowest symmetric payoff u[r, r],
    ordered from the lowest payoff upwards (r_1 has the lowest symmetric payoff). Ties broken by the smaller index."""
    m = u.shape[0]
    order = sorted((x for x in range(m) if x != p), key=lambda x: (u[x, x], x))
    return order[:k]


def return_path_positions(m, p, ladder):
    """States of R_c for the configuration and their position h' on the return path (0 for the cycle state (p,p),
    1 for a state reached by a unilateral deviation, h+1 for (r_h, r_h))."""
    pos = {p * m + p: 0}
    for a in range(m):
        if a != p:
            pos[a * m + p] = 1
            pos[p * m + a] = 1
    for h, r in enumerate(ladder, start=1):
        pos[r * m + r] = h + 1
    return pos


# ----------------------------------------------------------------------------------------------------------------
# Compiled kernels (numba)
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=False)
def argmax_first(row):
    """First maximiser of a vector (numba)."""
    b = 0
    v = row[0]
    for k in range(1, row.shape[0]):
        if row[k] > v:
            v = row[k]
            b = k
    return b


@njit(cache=False)
def rowmax(row):
    v = row[0]
    for k in range(1, row.shape[0]):
        if row[k] > v:
            v = row[k]
    return v


@njit(cache=False)
def update(U1, U2, Q1, Q2, alpha, delta, s, a1, a2):
    """One period: both players play (a1, a2) at state s; both tables are updated; returns the new state (numba)."""
    m2 = U1.shape[1]
    s2 = a1 * m2 + a2
    Q1[s, a1] = (1 - alpha) * Q1[s, a1] + alpha * (U1[a1, a2] + delta * rowmax(Q1[s2]))
    Q2[s, a2] = (1 - alpha) * Q2[s, a2] + alpha * (U2[a1, a2] + delta * rowmax(Q2[s2]))
    return s2


@njit(cache=False)
def greedy_ok(Q1, Q2, g1, g2, watch):
    """Index of the first watched state at which a greedy action differs from (g1, g2), or -1 (numba)."""
    for s in range(watch.shape[0]):
        if watch[s]:
            if argmax_first(Q1[s]) != g1[s] or argmax_first(Q2[s]) != g2[s]:
                return s
    return -1


@njit(cache=False)
def advance(U1, U2, Q1, Q2, alpha, delta, s, nsteps, forced_player, forced_action, g1, g2, watch):
    """Plays nsteps periods from state s. In the first period player forced_player (0 or 1; -1 for none) plays
    forced_action; otherwise both play greedy actions of their own tables. After every update the greedy actions at
    the watched states are compared with (g1, g2). Returns (state, period of the first difference or -1,
    state of the first difference or -1) (numba)."""
    for t in range(nsteps):
        a1 = argmax_first(Q1[s])
        a2 = argmax_first(Q2[s])
        if t == 0 and forced_player == 0:
            a1 = forced_action
        elif t == 0 and forced_player == 1:
            a2 = forced_action
        s = update(U1, U2, Q1, Q2, alpha, delta, s, a1, a2)
        bad = greedy_ok(Q1, Q2, g1, g2, watch)
        if bad >= 0:
            return s, t, bad
    return s, -1, -1


@njit(cache=False)
def session_exp_schedule(U1, U2, Q1, Q2, alpha, beta, delta, seed, tmax, conv_len, s0):
    """One session under eps_t = exp(-beta t) (numba). Each period: draw for player 1, then for player 2
    (uniform(0,1) < eps_t, then a uniform action). Stops when the greedy policies have not changed for conv_len
    periods, or at tmax. Returns (periods run, time of the last policy change, final state, converged)."""
    np.random.seed(seed)
    m1 = U1.shape[0]
    m2 = U1.shape[1]
    n = m1 * m2
    g1 = np.empty(n, dtype=np.int64)
    g2 = np.empty(n, dtype=np.int64)
    for k in range(n):
        g1[k] = argmax_first(Q1[k])
        g2[k] = argmax_first(Q2[k])
    s = s0
    last = 0
    t = 0
    while t < tmax:
        eps = np.exp(-beta * t)
        a1 = g1[s]
        a2 = g2[s]
        if np.random.random() < eps:
            a1 = np.random.randint(m1)
        if np.random.random() < eps:
            a2 = np.random.randint(m2)
        s2 = update(U1, U2, Q1, Q2, alpha, delta, s, a1, a2)
        n1 = argmax_first(Q1[s])
        n2 = argmax_first(Q2[s])
        if n1 != g1[s] or n2 != g2[s]:
            g1[s] = n1
            g2[s] = n2
            last = t
        s = s2
        t += 1
        if t - last >= conv_len:
            return t, last, s, True
    return t, last, s, False


@njit(cache=False)
def session_power_schedule(U1, U2, Q1, Q2, g1, g2, W1, W2, watch, cyc_state, alpha, delta, t1, theta, tmax, seed,
                           s0):
    """Random experiments with eps_t = (t + t1)^(-theta), both players learning (numba). Stops at the first period
    after which a greedy action at a watched state differs from (g1, g2), or at tmax.
    Returns (time of the first change or -1, max |Q_i(x, g_i(x)) - W_i(x)| over watched x, min over time of
    Q_1(c, g_1(c)) - W_1(c) and Q_2(...) at the cycle state c, number of periods at c, number of draws)."""
    np.random.seed(seed)
    m1 = U1.shape[0]
    m2 = U1.shape[1]
    s = s0
    first = -1
    maxe = 0.0
    mine = 0.0
    on = 0
    ndraw = 0
    for t in range(tmax):
        eps = (t + t1) ** (-theta)
        a1 = argmax_first(Q1[s])
        a2 = argmax_first(Q2[s])
        if np.random.random() < eps:
            a1 = np.random.randint(m1)
            ndraw += 1
        if np.random.random() < eps:
            a2 = np.random.randint(m2)
            ndraw += 1
        if s == cyc_state:
            on += 1
        s_old = s
        s = update(U1, U2, Q1, Q2, alpha, delta, s, a1, a2)
        if watch[s_old]:
            e1 = Q1[s_old, g1[s_old]] - W1[s_old]
            e2 = Q2[s_old, g2[s_old]] - W2[s_old]
            if abs(e1) > maxe:
                maxe = abs(e1)
            if abs(e2) > maxe:
                maxe = abs(e2)
            if s_old == cyc_state:
                if e1 < mine:
                    mine = e1
                if e2 < mine:
                    mine = e2
            if argmax_first(Q1[s_old]) != g1[s_old] or argmax_first(Q2[s_old]) != g2[s_old]:
                first = t
                break
    return first, maxe, mine, on, ndraw
