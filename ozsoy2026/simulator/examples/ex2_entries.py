"""Sections 4.1 and 4.3 of the article: the same cut, entered in different ways.

Cut of Section 4.2: 2500 rpm, g = 1500 V s/m, a = 0.9 a_lim = 15.51 mm.  The linear
limit says the cut is stable, but with the 9 V clip a step entry from rest
saturates the command and ends in chatter, while a face entry or a feed ramp
reaches the forced orbit; without the clip the step entry settles too.

Expected (stored map of the entry limits; full repository, results/c1_map.csv, 2500 rpm):
  step entry, 9 V clip     limit 0.754 a_lim  -> chatter at 0.9 a_lim
  step entry, no clip      limit 1.017 a_lim  -> settles
  face entry, 9 V clip     limit 1.001 a_lim  -> settles
  feed ramp, 9 V clip      limit 1.001 a_lim  -> settles
Each run is judged by the chatter classifier D1 over the 300 revolutions after
the entry (tdboundary.classify).

    python examples/ex2_entries.py             # a few seconds; writes output/ex2_entries.png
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
from tdboundary import classify         # noqa: E402
from zoa import a_lim                   # noqa: E402

RPM, G, FRAC = 2500.0, 1500.0, 0.9
VMAX = P.F_MAX / P.GA_GAIN              # 9 V
ENTRIES = [                             # name, clip, entry options of tdsim.simulate
    ("step entry, 9 V clip", VMAX, {}),
    ("step entry, no clip", 0.0, {}),
    ("face entry, 9 V clip", VMAX, {"edge": True}),
    ("feed ramp, 9 V clip", VMAX, {"ramp_f": 10.0, "f0": 0.0}),
]


def main():
    a = FRAC * a_lim(RPM, G)
    print(f"{RPM:.0f} rpm, g = {G:.0f} V s/m, a = {a * 1e3:.2f} mm ({FRAC} a_lim)")
    results = []
    for name, vmax, entry in ENTRIES:
        c = classify(RPM, a, G, vmax, nreg=0, **entry)       # nreg = 0: full surface memory
        r = c["run"]
        print(f"  {name:22s} {'CHATTER' if c['chatter'] else 'settles'}   "
              f"peak demand |g x'| {r['max_demand']:6.2f} V, peak |V| {r['max_v']:5.2f} V")
        results.append((name, c))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot")
        return
    fig, ax = plt.subplots(len(results), 1, figsize=(8, 7), sharex=True, layout="constrained")
    for k, (name, c) in enumerate(results):
        r = c["run"]
        n = len(r["x"])
        if r["diverged"]:                    # histories after the abort (|x| > 1 cm) are not filled
            n = int(np.flatnonzero(r["x"])[-1]) + 1
        rev = r["t"][:n] * RPM / 60.0
        ax[k].plot(rev, r["x"][:n] * 1e6, "k", lw=0.5)
        note = " (run stopped at |x| > 1 cm)" if r["diverged"] else ""
        ax[k].set_title(f"{name}: {'chatter' if c['chatter'] else 'settles'}{note}", fontsize=9)
        ax[k].set_ylabel("x (um)")
    ax[-1].set_xlabel("revolutions")
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    png = os.path.join(ROOT, "output", "ex2_entries.png")
    fig.savefig(png, dpi=150)
    print("plot:", png)


if __name__ == "__main__":
    main()
