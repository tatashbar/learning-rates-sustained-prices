"""Sessions of two Q-learning firms in the logit pricing game under the exploration schedule eps_t = exp(-beta t),
compared with the conditions of Theorem 4.1.

Set-up of Calvano et al. (2020): logit demand (a = 2, a_0 = 0, mu = 1/4, c = 1), 15 grid prices, delta = 0.95,
one-period memory. Initial tables: Q_i(s, a) = (average over the rival's prices of pi_i(a, b)) / (1 - delta) at every
state s. Initial state drawn uniformly. A session ends when the greedy policies have not changed for 100,000
consecutive periods ("converged"), or after 60/beta periods.

Session n (n = 1, 2, ...) uses seed n for the draws of the session (numba's generator: for each period, a uniform
number for firm 1 and, if it is below eps_t, a uniform price; then the same for firm 2) and numpy's RandomState(n)
for the initial state.

For each converged session, with g the limit policies and c the cycle of f reached from the final state:
  profit gain          (average profit over c, both firms) - pi_N, divided by pi_M - pi_N;
  constant-price limit c has length 1 (and "symmetric" if both firms charge the same price there);
  return share         share of the unilateral deviations (s, i, a), s on c, a != g_i(s), whose f-orbit enters c;
  every one returns    return share = 1 (Theorem 4.1 (i) with K = {c});
  one-shot             mu_i(s, a) >= 0 for all s on c, i, a != g_i(s): no profitable one-shot deviation on path,
                       followed by the deviator's own policy;
  condition (iv)       for every returning deviation (s, i, a): mu_i(s, a) >= 0 and
                       mu_i(s, a) >= alpha lambda_i(s, b) - alpha delta E_i for all b != g_j(s),
                       E_i = alpha lambda_bar_i / (1 - alpha delta)  (the exact form of Theorem 4.1 (iv));
  (i) and (iv)         every deviation returns and condition (iv) holds.
Standard errors: s.d./sqrt(n) for means, sqrt(q (1 - q) / n) for shares q.

Theorem 4.1 assumes sum eps_t = infinity, which fails for exp(-beta t): the comparison describes where the frozen limits
of this schedule stand relative to the conditions; it is not a test of the theorem.

Outputs: ../results/simulation_table.csv, ../results/simulation_table.txt, ../results/simulation_sessions.csv
(with --quick: the same names with the suffix _quick, 10 sessions per cell).
Usage: python -I simulate_pricing.py [--quick]
"""
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True      # no cache files in the code folder
sys.path.insert(0, HERE)
import qlearning as ql  # noqa: E402

RESULTS = os.path.join(HERE, '..', 'results')
DELTA = ql.DELTA
CONV_LEN = 100_000
CELLS = [(0.05, 4e-5, 100), (0.15, 4e-5, 100), (0.25, 4e-5, 100),
         (0.05, 4e-6, 100), (0.15, 4e-6, 200), (0.25, 4e-6, 100),
         (0.15, 1e-6, 100)]
N_WORKERS = 3


def calvano_tables(U1, U2, delta):
    m1, m2 = U1.shape
    q1 = U1.mean(axis=1) / (1 - delta)
    q2 = U2.mean(axis=0) / (1 - delta)
    return np.tile(q1, (m1 * m2, 1)), np.tile(q2, (m1 * m2, 1))


def one_session(args):
    alpha, beta, seed = args
    game = ql.logit_game()
    U1, U2 = game['U1'], game['U2']
    m = U1.shape[0]
    Q1, Q2 = calvano_tables(U1, U2, DELTA)
    s0 = int(np.random.RandomState(seed).randint(m * m))
    t, last, s, conv = ql.session_exp_schedule(U1, U2, Q1, Q2, alpha, beta, DELTA, seed, int(60 / beta), CONV_LEN, s0)
    g1 = np.argmax(Q1, axis=1)
    g2 = np.argmax(Q2, axis=1)
    cyc = ql.cycle_from(g1, g2, int(s), m)
    avg = np.mean([(U1[x // m, x % m] + U2[x // m, x % m]) / 2 for x in cyc])
    chk = ql.theorem_A_checks(U1, U2, g1, g2, DELTA, alpha, cyc)
    const = len(cyc) == 1
    sym = const and (cyc[0] // m == cyc[0] % m)
    return dict(alpha=alpha, beta=beta, seed=seed, converged=bool(conv), periods=int(t), last_change=int(last),
                cycle=' '.join(f"{x // m}-{x % m}" for x in cyc), cycle_length=len(cyc),
                gain=ql.profit_gain(avg, game['piN'], game['piM']), constant=const, symmetric_constant=sym,
                sym_price_index=(cyc[0] // m) if sym else -1,
                share_return=chk['share_return'], all_return=chk['all_return'], one_shot=chk['one_shot'],
                cond_iv=chk['cond_iv'], cond_i_iv=chk['cond_i_iv'], mu_min=chk['mu_min'])


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), (x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float('nan'))


def share_se(b):
    b = np.asarray(b, dtype=float)
    q = b.mean()
    return q, math.sqrt(q * (1 - q) / len(b))


COLS = [('gain', 'mean profit gain', mean_se), ('constant', 'constant-price limits', share_se),
        ('symmetric_constant', 'symmetric constant-price limits', share_se),
        ('share_return', 'share of unilateral deviations that return', mean_se),
        ('all_return', 'every unilateral deviation returns', share_se),
        ('one_shot', 'no profitable one-shot deviation on path', share_se),
        ('cond_iv', 'condition (iv) for the returning deviations', share_se),
        ('cond_i_iv', 'every deviation returns and condition (iv)', share_se)]


def main(quick=False):
    os.makedirs(RESULTS, exist_ok=True)
    suffix = '_quick' if quick else ''
    tasks = []
    for alpha, beta, n in CELLS:
        nn = 10 if quick else n
        tasks += [(alpha, beta, seed) for seed in range(1, nn + 1)]
    # longest sessions first, for a better spread over the workers
    tasks.sort(key=lambda a: a[1])
    with Pool(N_WORKERS) as pool:
        res = pool.map(one_session, tasks, chunksize=1)
    res.sort(key=lambda r: (CELLS.index(next(c for c in CELLS if c[0] == r['alpha'] and c[1] == r['beta'])), r['seed']))
    keys = list(res[0].keys())
    with open(os.path.join(RESULTS, f'simulation_sessions{suffix}.csv'), 'w', newline='\n') as fh:
        fh.write(','.join(keys) + '\n')
        for r in res:
            fh.write(','.join(f"{r[k]:.10f}" if isinstance(r[k], float) else str(int(r[k]) if isinstance(r[k], (bool, np.bool_)) else r[k])
                              for k in keys) + '\n')
    lines = []
    out = lines.append
    out("Sessions under eps_t = exp(-beta t), logit game (two firms, 15 prices, delta = 0.95); converged sessions only")
    out("Columns: value (standard error)")
    head = ['alpha', 'beta', 'sessions', 'converged'] + [c[1] for c in COLS]
    csv_head = ['alpha', 'beta', 'sessions', 'converged']
    for key, _, _ in COLS:
        csv_head += [key, key + '_se']
    csv_rows = []
    for alpha, beta, n in CELLS:
        R = [r for r in res if r['alpha'] == alpha and r['beta'] == beta]
        C = [r for r in R if r['converged']]
        row = [f"{alpha}", f"{beta:g}", str(len(R)), str(len(C))]
        csv_row = [f"{alpha}", f"{beta:g}", str(len(R)), str(len(C))]
        for key, _, fn in COLS:
            v, se = fn([r[key] for r in C])
            row.append(f"{v:.3f} ({se:.3f})")
            csv_row += [f"{v:.6f}", f"{se:.6f}"]
        sp = [r['sym_price_index'] for r in C if r['symmetric_constant']]
        hist = np.bincount(sp, minlength=15) if sp else np.zeros(15, dtype=int)
        row.append('symmetric limit prices (index:count) ' + ' '.join(f"{i}:{c}" for i, c in enumerate(hist) if c))
        out('')
        out(f"alpha = {alpha}, beta = {beta:g}: sessions {len(R)}, converged {len(C)}, "
            f"mean time of the last policy change {np.mean([r['last_change'] for r in C]):.0f}")
        for h, v in zip(head[4:], row[4:]):
            out(f"   {h}: {v}")
        out(f"   {row[-1]}")
        csv_rows.append(csv_row)
    with open(os.path.join(RESULTS, f'simulation_table{suffix}.csv'), 'w', newline='\n') as fh:
        fh.write(','.join(csv_head) + '\n')
        for r in csv_rows:
            fh.write(','.join(r) + '\n')
    with open(os.path.join(RESULTS, f'simulation_table{suffix}.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(quick='--quick' in sys.argv[1:])
