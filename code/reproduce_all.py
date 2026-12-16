"""Runs all programs one after the other and stops at the first failure.

Usage: python -I reproduce_all.py [--quick]
With --quick the simulations use 10 sessions per cell and write files with the suffix _quick; the other programs
run in full (they take a few minutes at most).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = ['identities.py', 'ladder_threshold.py', 'threshold_iteration.py', 'lockin_test.py', 'simulate_pricing.py']


def main():
    quick = '--quick' in sys.argv[1:]
    for prog in PROGRAMS:
        cmd = [sys.executable, '-I', os.path.join(HERE, prog)]
        if quick and prog == 'simulate_pricing.py':
            cmd.append('--quick')
        print(f"=== {prog}{' --quick' if len(cmd) == 4 else ''}", flush=True)
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            print(f"{prog} failed with exit code {r.returncode}")
            sys.exit(r.returncode)
    print("All programs finished; outputs are in ../results")


if __name__ == '__main__':
    main()
