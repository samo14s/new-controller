"""Quick self-check of the simulator (about 5-10 s, the first build included).

Builds the two C libraries if needed, then checks the integrator against
closed-form and exact references and reproduces stored results of the
article.  Prints one line per check and exits with status 1 if any fails.

    python check_simulator.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "..", "src")):     # package folder, or src/ of the full repository
    if os.path.exists(os.path.join(_p, "tdsim.c")):
        sys.path.insert(0, os.path.abspath(_p))
        break

t_start = time.time()
import numpy as np                                     # noqa: E402
import params as P                                     # noqa: E402
import tdsim                                           # noqa: E402  (compiles tdsim.c on first use)
from tdsim import simulate                             # noqa: E402
from tdboundary import classify, classify_run          # noqa: E402
from zoa import a_lim                                  # noqa: E402

ARTICLE_BUILD = "09c87373c43f"       # simulator build recorded with the maps and basins of Section 4
VMAX = P.F_MAX / P.GA_GAIN           # 9 V
SPR = P.STEPS_PER_REV
ND = SPR // P.N_TEETH
results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


print(f"built and loaded in {time.time() - t_start:.1f} s; source {tdsim.SOURCE_SHA[:12]}")
check("source of the article's runs", tdsim.SOURCE_SHA[:12] == ARTICLE_BUILD,
      f"tdsim.c hash {tdsim.SOURCE_SHA[:12]} (article: {ARTICLE_BUILD})")

# 1. mean cutting force over the tooth period against the closed form
r = simulate(2000, 1e-3, 0.0, store=True, nrev=20, spr=2048)
mean = r["fcut"][10 * 2048:20 * 2048].mean()
exact = -(P.N_TEETH * 1e-3 * P.FZ / (2 * np.pi)) * (P.K_TC * np.pi / 4 + P.K_RC / 2)
check("mean cutting force", abs(mean / exact - 1) < 5e-3, f"{mean:.4f} N against {exact:.4f} N (closed form)")

# 2. the command clip
r = simulate(2500, 10e-3, 3000.0, vmax=VMAX, store=True, nrev=20)
ok = r["max_v"] <= VMAX + 1e-12 and np.allclose(r["vcmd"][:-1], np.clip(-3000.0 * r["v"][:-1], -VMAX, VMAX))
check("voltage clip", ok, f"peak |V| {r['max_v']:.3f} V with a demand of {r['max_demand']:.1f} V")

# 3. held-force scheme against its exact (zero-order-hold) discretisation
try:
    from tdsim import simulate_exact_python
    x = simulate(1300, 5e-3, 600.0, store=True, nrev=5, fmode=0, nsub=8)["x"]
    xr, _ = simulate_exact_python(1300, 5e-3, 600.0, nrev=5)
    err = np.abs(x - xr).max() / np.abs(xr).max()
    check("RK4 against exact discretisation", err < 1e-6, f"relative error {err:.1e}")
except ImportError:
    print("[skip] RK4 against exact discretisation: needs scipy")

# 4. stage-wise force at 512 steps per revolution against 4096
x = simulate(1300, 5e-3, 600.0, store=True, nrev=10)["x"]
xr = simulate(1300, 5e-3, 600.0, store=True, nrev=10, spr=4096)["x"][::8]
err = np.abs(x - xr).max() / np.abs(xr).max()
check("512 against 4096 steps per revolution", err < 1e-2, f"relative difference {err:.1e}")

# 5. linear stability limit (zero-order approximation)
al = a_lim(2500.0, 1500.0)
check("linear limit at 2500 rpm, g = 1500", abs(al * 1e3 - 17.2359) < 2e-3, f"{al * 1e3:.4f} mm (stored 17.2359)")

# 6. Section 4.2 of the article (two outcomes): kicks of 7.0 and 7.6 mm/s at phase 0 after a face entry
a = 0.9 * al
ks = 100 * SPR
outcome = {}
for dv in (7.0e-3, 7.6e-3):
    r = simulate(2500.0, a, 1500.0, vmax=VMAX, store=True, nrev=400, edge=True, kick_step=ks, kick_dv=dv, nreg=0)
    st = (ks // ND + 1) * ND
    outcome[dv] = (classify_run(r["x"][st:], SPR, r["diverged"])["stable"], r["x"][-SPR:] * 1e6, r["vcmd"][-SPR:])
stable, x, v = outcome[7.0e-3]
ok = stable and abs(x.min() + 26.0) < 0.1 and abs(x.max() + 18.6) < 0.1 and abs(v.min() + 6.24) < 0.01 \
    and abs(v.max() - 5.49) < 0.01
check("two outcomes (Section 4.2), kick 7.0 mm/s", ok, f"{'forced orbit' if stable else 'chatter'}, x {x.min():.1f}..{x.max():.1f} um, "
      f"V {v.min():.2f}..{v.max():.2f} V (stored: orbit, -26.0..-18.6 um, -6.24..5.49 V)")
stable, x, v = outcome[7.6e-3]
ok = (not stable) and 300 < max(-x.min(), x.max()) < 450 and min(-v.min(), v.max()) > VMAX - 1e-9
check("two outcomes (Section 4.2), kick 7.6 mm/s", ok, f"{'forced orbit' if stable else 'clipped chatter'}, x {x.min():.0f}..{x.max():.0f} um, "
      f"V {v.min():.2f}..{v.max():.2f} V (stored: chatter, -393..356 um, -9..9 V)")

# 7. the entry decides: step entry chatters, face entry settles (same cut)
step = classify(2500.0, a, 1500.0, VMAX, nreg=0)["chatter"]
face = classify(2500.0, a, 1500.0, VMAX, nreg=0, edge=True)["chatter"]
check("entries at 0.9 a_lim", step and not face,
      f"step entry {'chatter' if step else 'settles'}, face entry {'chatter' if face else 'settles'} "
      f"(stored limits 0.754 and 1.001 a_lim)")

n_fail = results.count(False)
print(f"{len(results) - n_fail} of {len(results)} checks passed in {time.time() - t_start:.0f} s")
sys.exit(1 if n_fail else 0)
