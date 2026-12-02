"""Section 4.2 of the article and its figure (Fig. 3 of the standard-length
version, Fig. 4 of the full-length one): the same linearly stable cut, kicked
just below and just above its critical kick.

Cut: 2500 rpm, DVF gain g = 1500 V s/m, depth a = 0.9 a_lim = 15.51 mm,
command clipped at |V| <= 9 V (27 N).  The cut is settled by a face entry
(full engagement after 40 revolutions); at revolution 100 the workpiece
velocity is kicked by dv at the start of a tooth period (phase 0 of 16).

Expected (stored with the article; full repository, paper/figures/figure_numbers.json, fig03):
  dv = 7.0 mm/s  returns to the forced orbit: over the last revolution
                 x from -26.0 to -18.6 um, V from -6.24 to 5.49 V
  dv = 7.6 mm/s  clipped chatter: x from -393 to 356 um, V at -9 and +9 V
(the critical kick of this phase is 7.29 mm/s; examples/ex3_critical_kick.py)

    python examples/ex1_two_outcomes.py        # a few seconds; writes output/ex1_two_outcomes.png
"""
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
from tdsim import simulate, SOURCE_SHA  # noqa: E402
from tdboundary import classify_run     # noqa: E402
from zoa import a_lim                   # noqa: E402

RPM, G, FRAC = 2500.0, 1500.0, 0.9
VMAX = P.F_MAX / P.GA_GAIN              # 9 V
SPR = P.STEPS_PER_REV                   # 512 steps per revolution
ND = SPR // P.N_TEETH                   # steps per tooth period
KICK_REV, WINDOW = 100, 300             # kick at revolution 100, judged over the next 300
KICKS = (7.0e-3, 7.6e-3)                # m/s


def run(dv, vmax=VMAX):
    """Face entry, kick dv at the start of a tooth period, full surface memory (nreg = 0)."""
    a = FRAC * a_lim(RPM, G)
    ks = KICK_REV * SPR                                   # phase 0: start of a tooth period
    out = simulate(RPM, a, G, vmax=vmax, store=True, nrev=KICK_REV + WINDOW, edge=True,
                   kick_step=ks, kick_dv=dv, nreg=0)
    st = (ks // ND + 1) * ND                              # judge from the next tooth period on
    stable = classify_run(out["x"][st:], SPR, out["diverged"])["stable"]
    return out, ks, stable


def main():
    al = a_lim(RPM, G)
    print(f"simulator source {SOURCE_SHA[:12]}  (article results: 09c87373c43f)")
    print(f"{RPM:.0f} rpm, g = {G:.0f} V s/m: a_lim = {al * 1e3:.2f} mm, cut at {FRAC} a_lim = {FRAC * al * 1e3:.2f} mm, "
          f"|V| <= {VMAX:.0f} V")
    runs = []
    for dv in KICKS:
        out, ks, stable = run(dv)
        last = slice(-SPR, None)                           # last revolution
        x, v = out["x"][last] * 1e6, out["vcmd"][last]
        print(f"  kick {dv * 1e3:.1f} mm/s: {'returns to the forced orbit' if stable else 'CHATTER'}; "
              f"last revolution x {x.min():.1f} .. {x.max():.1f} um, V {v.min():.2f} .. {v.max():.2f} V")
        runs.append((dv, out, ks, stable))
    out, _, stable = run(KICKS[1], vmax=0.0)
    print(f"  without the clip, kick {KICKS[1] * 1e3:.1f} mm/s: "
          f"{'returns to the forced orbit' if stable else 'CHATTER'} (peak demand {out['max_demand']:.2f} V)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot")
        return
    T = 60.0 / RPM
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True, layout="constrained")
    for j, (dv, out, ks, stable) in enumerate(runs):
        t = out["t"] - out["t"][ks]
        w = (t >= -T) & (t <= 30 * T)
        ax[0, j].plot(t[w], out["x"][w] * 1e6, "k", lw=0.7)
        ax[1, j].plot(t[w], out["vcmd"][w], "k", lw=0.7)
        for s in (1, -1):
            ax[1, j].axhline(s * VMAX, color="tab:red", ls="--", lw=0.8)
        for q in range(2):
            ax[q, j].axvline(0.0, color="grey", ls=":", lw=0.8)
        ax[0, j].set_title(f"kick {dv * 1e3:.1f} mm/s: " + ("forced orbit" if stable else "clipped chatter"))
        ax[1, j].set_xlabel("time after the kick (s)")
    ax[0, 0].set_ylabel("displacement x (um)")
    ax[1, 0].set_ylabel("command V (V)")
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    png = os.path.join(ROOT, "output", "ex1_two_outcomes.png")
    fig.savefig(png, dpi=150)
    print("plot:", png)


if __name__ == "__main__":
    main()
