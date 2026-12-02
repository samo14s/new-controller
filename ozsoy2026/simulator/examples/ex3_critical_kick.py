"""The critical kick of the cut of Section 4.2, with the search protocol of the article.

The critical kick dv*(theta) is the smallest velocity kick, added at phase
theta of a tooth period at revolution 100 of a face-entry run, after which
the cut ends in chatter (judged over the following 300 revolutions).  As in
src/c1_unsafe_zone.py of the full repository, kicks of 0.1 mm/s * 2^k (up to
1.64 m/s, then 3 m/s) are tried upwards, and the first interval that ends in
chatter is bisected six times in log(dv); the result is the upper end of the
final bracket (resolution about 1 %).

Expected (stored with the article; full repository, results/c1_basin.npz, 2500 rpm, 0.9 a_lim):
  with the 9 V clip, phase 0:          7.288 mm/s  (article: 7.29 mm/s)
  with the 9 V clip, all 16 phases:    minimum 7.210, median 8.300 mm/s
  without the clip:                    no kick up to 3 m/s ends in chatter

    python examples/ex3_critical_kick.py                 # phase 0, about 15 runs (20-30 s)
    python examples/ex3_critical_kick.py --phases all    # 16 phases (a few minutes)
    python examples/ex3_critical_kick.py --phases 0,8 --jobs 2
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "..", "src")):     # package folder, or src/ of the full repository
    if os.path.exists(os.path.join(_p, "tdsim.c")):
        sys.path.insert(0, os.path.abspath(_p))
        break

import numpy as np                      # noqa: E402
import params as P                      # noqa: E402
from tdsim import simulate              # noqa: E402
from tdboundary import classify_run     # noqa: E402
from zoa import a_lim                   # noqa: E402

RPM, G, FRAC = 2500.0, 1500.0, 0.9
VMAX = P.F_MAX / P.GA_GAIN                                   # 9 V
SPR = P.STEPS_PER_REV
ND = SPR // P.N_TEETH
N_PHASE, KICK_REV, WINDOW = 16, 100, 300
DV_LO, DV_HI, N_BISECT = 1e-4, 3.0, 6                        # m/s
DV_GRID = np.append(DV_LO * 2.0 ** np.arange(15), DV_HI)     # 1e-4 ... 1.64, 3 m/s
STORED = [7.2882, 7.4478, 7.8623, 8.2998, 8.5739, 8.7616, 8.7616, 8.5739,   # mm/s, phases 0-15
          8.5739, 8.4815, 8.2998, 8.2998, 8.1219, 7.6938, 7.3676, 7.2097]


def chatters(a, vmax, ks, dv):
    """Face entry, kick dv at step ks, judged over the 300 revolutions after the kick."""
    r = simulate(RPM, a, G, vmax=vmax, store=True, nrev=KICK_REV + WINDOW, edge=True,
                 kick_step=ks, kick_dv=dv, nreg=0)
    st = (ks // ND + 1) * ND
    return not classify_run(r["x"][st:], SPR, r["diverged"])["stable"]


def critical_kick(phase, vmax=VMAX):
    """Smallest kick (m/s) that ends in chatter; inf if none up to 3 m/s, nan if the
    cut does not settle with the smallest kick."""
    a = FRAC * a_lim(RPM, G)
    ks = KICK_REV * SPR + (phase * ND) // N_PHASE
    if chatters(a, vmax, ks, DV_LO):
        return np.nan
    for k in range(1, len(DV_GRID)):
        if chatters(a, vmax, ks, DV_GRID[k]):
            break
    else:
        return np.inf
    lo, hi = np.log(DV_GRID[k - 1]), np.log(DV_GRID[k])
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        if chatters(a, vmax, ks, np.exp(mid)):
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phases", default="0", help="comma-separated phases 0-15, or 'all'")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes")
    ap.add_argument("--no-free", action="store_true", help="skip the run without the clip")
    args = ap.parse_args()
    phases = list(range(N_PHASE)) if args.phases == "all" else [int(p) for p in args.phases.split(",")]
    print(f"{RPM:.0f} rpm, g = {G:.0f} V s/m, a = {FRAC} a_lim = {FRAC * a_lim(RPM, G) * 1e3:.2f} mm, 9 V clip")
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            dv = pool.map(critical_kick, phases)
    else:
        dv = [critical_kick(p) for p in phases]
    for p, d in zip(phases, dv):
        print(f"  phase {p:2d}: critical kick {d * 1e3:7.3f} mm/s   (stored {STORED[p]:.3f})")
    if len(phases) == N_PHASE:
        print(f"  minimum {np.min(dv) * 1e3:.3f}, median {np.median(dv) * 1e3:.3f} mm/s "
              f"(stored 7.210 and 8.300)")
    if not args.no_free:
        a = FRAC * a_lim(RPM, G)
        out = chatters(a, 0.0, KICK_REV * SPR, DV_HI)
        print(f"  without the clip, a kick of {DV_HI:.0f} m/s at phase 0: {'CHATTER' if out else 'settles'} "
              f"(stored: no kick up to 3 m/s ends in chatter)")


if __name__ == "__main__":
    main()
