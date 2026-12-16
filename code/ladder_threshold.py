"""Learning-rate threshold alpha_max(p; ladder) of Proposition 6.2 in the two-firm logit pricing game.

Game: logit demand of Calvano et al. (2020), a = 2, a_0 = 0, mu = 1/4, c = 1, 15 grid prices, delta = 0.95.
Price p with a punishment ladder r_1..r_k (k distinct grid prices different from p): both firms charge p after
(p,p), r_{h+1} after (r_h,r_h), p after (r_k,r_k) and r_1 after every other state.

Ladder rule used for the table: r_1, ..., r_k are the k grid prices other than p with the lowest symmetric profit
pi(r) = pi(r; r), ordered from the lowest profit upwards (r_1 has the lowest symmetric profit).

Closed forms (Proposition 6.2):  X = pi(p) + delta PUN,  PUN = sum_h delta^(h-1) (pi(p) - pi(r_h)),
  mu_min = X - pi_dev*,  lambda_max = X - pi_hit_min,  mu_star = alpha lambda_max / (1 - alpha delta^(k+2)),
  alpha_max = mu_min / (lambda_max + mu_min delta^(k+2)),
condition (S): pi_hit_max <= X.  Where (S) fails the value is marked with a star: it is then only the necessity
bound (policies cannot settle on the configuration for alpha > alpha_max), not a sharp threshold.
Where mu_min <= 0 the configuration is never a settled outcome and no threshold is printed.

Outputs: ../results/ladder_threshold.csv and ../results/ladder_threshold.txt (paths relative to this file).
Usage: python -I ladder_threshold.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True      # no cache files in the code folder
sys.path.insert(0, HERE)
import qlearning as ql  # noqa: E402

RESULTS = os.path.join(HERE, '..', 'results')
DELTA = ql.DELTA


def main():
    os.makedirs(RESULTS, exist_ok=True)
    game = ql.logit_game()
    u = game['U1']
    prices = game['prices']
    m = len(prices)
    piN, piM = game['piN'], game['piM']
    lines = []
    out = lines.append
    out("Learning-rate threshold alpha_max(p; ladder), two-firm logit game (Calvano et al. 2020 baseline), delta = 0.95")
    out(f"p_N = {game['pN']:.6f}, p_M = {game['pM']:.6f}, pi_N = {piN:.6f}, pi_M = {piM:.6f}")
    out("Ladder rule: r_1..r_k = the k grid prices other than p with the lowest symmetric profit, lowest first.")
    out("A star: condition (S) fails (pi_hit_max > X); the value is then only the necessity bound.")
    out("A dash: mu_min <= 0 (a one-shot deviation from p does not lose; the configuration is never a settled outcome).")
    out("")
    out("index  price   gain    | k=1      k=2      k=3      k=4      | ladders (indices)")
    rows = []
    for p in range(m):
        gain = ql.profit_gain(u[p, p], piN, piM)
        cells = []
        lads = []
        for k in (1, 2, 3, 4):
            lad = ql.ladder_rule(u, p, k)
            q = ql.ladder_quantities(u, DELTA, p, lad)
            am = q['alpha_max']
            cells.append('   -    ' if am is None else f"{am:.4f}{' ' if q['cond_S'] else '*'}  ")
            lads.append('-'.join(str(r) for r in lad))
            rows.append(dict(index=p, price=prices[p], gain=gain, k=k, ladder=' '.join(str(r) for r in lad),
                             X=q['X'], mu_min=q['mu_min'], lam_max=q['lam_max'], pi_hit_max=q['pi_hit_max'],
                             cond_S=q['cond_S'], alpha_max=am))
        out(f"{p:5d}  {prices[p]:.4f} {gain:+.3f}  | {' '.join(cells)}| {' / '.join(lads)}")
    out("")

    # worked example: the monopoly grid price
    p = max(range(m), key=lambda x: u[x, x])
    out(f"Worked example: the grid price with the highest symmetric profit, index {p}, price {prices[p]:.4f}, "
        f"profit gain {ql.profit_gain(u[p, p], piN, piM):.4f}")
    for k in (1, 2):
        lad = ql.ladder_rule(u, p, k)
        q = ql.ladder_quantities(u, DELTA, p, lad)
        out(f"  k = {k}, ladder {lad} (prices {', '.join(f'{prices[r]:.4f}' for r in lad)}):")
        out(f"    pi(p) = {q['pi_p']:.6f}; symmetric profits on the ladder: "
            f"{', '.join(f'{u[r, r]:.6f}' for r in lad)}")
        out(f"    best deviation a* = index {q['a_star']} (price {prices[q['a_star']]:.4f}), pi_dev* = {q['pi_dev_star']:.6f}")
        out(f"    most damaging rival price b* = index {q['b_star']} (price {prices[q['b_star']]:.4f}), "
            f"pi_hit_min = {q['pi_hit_min']:.6f}; pi_hit_max = {q['pi_hit_max']:.6f}")
        out(f"    PUN = {q['PUN']:.6f}, GAIN = {q['GAIN']:.6f}, delta PUN - GAIN = mu_min = {q['mu_min']:.6f}")
        out(f"    X = {q['X']:.6f}, lambda_max = {q['lam_max']:.6f}, condition (S): {'holds' if q['cond_S'] else 'fails'}")
        out(f"    alpha_max = {q['alpha_max']:.6f}")
        for alpha in (0.05, 0.15, 0.25):
            mu_star = q['mu_star'](alpha)
            ap = alpha / (1 - alpha * DELTA ** (k + 2))
            out(f"    alpha = {alpha}: mu_star = {mu_star:.6f}, a' = {ap:.6f}, "
                f"a'/(1-a') (pi_dev* - pi_hit_min) = {ap / (1 - ap) * (q['pi_dev_star'] - q['pi_hit_min']):.6f}; "
                f"mu_min {'>' if q['mu_min'] > mu_star else '<='} mu_star")
    out("")

    # upper bound on the settled price for one-step ladders (prices without a star)
    out("For k = 1: largest profit gain among prices with (S) and alpha < alpha_max, for a given alpha:")
    for alpha in (0.05, 0.10, 0.124, 0.15, 0.2, 0.25):
        ok = [ql.profit_gain(u[r['index'], r['index']], piN, piM) for r in rows
              if r['k'] == 1 and r['cond_S'] and r['alpha_max'] is not None and alpha < r['alpha_max']]
        out(f"  alpha = {alpha}: {max(ok):.3f}" if ok else f"  alpha = {alpha}: none")
    for k in (2, 3, 4):
        thr = [r['alpha_max'] for r in rows if r['k'] == k and r['index'] == p]
        out(f"For k = {k}: the monopoly grid price is admissible for alpha < {thr[0]:.4f}")

    with open(os.path.join(RESULTS, 'ladder_threshold.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(lines) + '\n')
    with open(os.path.join(RESULTS, 'ladder_threshold.csv'), 'w', newline='\n') as fh:
        fh.write('index,price,profit_gain,k,ladder,X,mu_min,lambda_max,pi_hit_max,condition_S,alpha_max\n')
        for r in rows:
            am = '' if r['alpha_max'] is None else f"{r['alpha_max']:.10f}"
            fh.write(f"{r['index']},{r['price']:.10f},{r['gain']:.10f},{r['k']},{r['ladder']},{r['X']:.10f},"
                     f"{r['mu_min']:.10f},{r['lam_max']:.10f},{r['pi_hit_max']:.10f},{int(r['cond_S'])},{am}\n")
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
