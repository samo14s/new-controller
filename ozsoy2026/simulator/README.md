# Time-domain milling simulator with clipped active damping

This package contains the time-domain simulator behind every simulated result of the article *Beyond linear stability lobes: saturation-induced finite-amplitude instability and basin-aware gain scheduling in actively damped milling*. The article describes the simulator and how it was verified in its appendix on the time-domain simulator: Appendix A of the full-length version, or Section S9 of the Supplementary Material of the standard-length version. Section numbers below are the same in both versions; figure numbers differ, so figures are named by their section.

The simulator models a single flexible mode of the workpiece milled by a helical end mill. A proof-mass actuator damps the vibration under direct velocity feedback (DVF), and its command is clipped at the voltage the actuator can deliver. On top of the plain model, the simulator offers:

- three ways of entering the cut: a step entry, a face entry and a feed ramp;
- velocity kicks and full-state perturbations;
- a full memory of the machined surface;
- the delayed difference terms of the article's Section 7 (DVF + D);
- a comb delay, tooth runout and a loop delay.

The numerical core is in C (`tdsim.c`). It is called from Python through `ctypes` (`tdsim.py`).

## Contents

| File | Role |
|---|---|
| `tdsim.c` | Simulator core: RK4 integration of the closed loop and the regenerative cutting force |
| `tdsim.py` | Python interface: `simulate()`. It compiles `tdsim.c` on first import. |
| `params.py` | Parameters of the case study, from Tables 1 and 2 of Ozsoy, Sims and Ozturk (2026) |
| `structure.py` | Structure, actuator and DVF loop: transfer functions and state-space model |
| `zoa.py` | Linear stability limit `a_lim(rpm, g)` (zero-order approximation) |
| `tdboundary.py` | Chatter classifier D1 (`classify_run`, `classify`) and the depth search `boundary` |
| `check_simulator.py` | Self-check, about 5-10 s: checks against references and reproduces stored results of the article |
| `examples/ex1_two_outcomes.py` | The figure of Section 4.2: the same cut, two outcomes after a kick |
| `examples/ex2_entries.py` | Step entry, face entry and feed ramp at the same depth (Sections 4.1 and 4.3) |
| `examples/ex3_critical_kick.py` | Critical kick of that cut, with the search used in the article (Sections 4.1, 4.2 and 4.4) |
| `MANIFEST.txt` | SHA-256 of every file |

The six modules are byte-identical copies of `src/` in the article's repository. The first 12 digits of the SHA-256 of `tdsim.c`, `09c87373c43f`, are the build identifier stored with the article's results that record one, except `results/c4_robust.npz` (supplement to Section 7), which records the previous build `ef99df6ee7ed`: the same code without the full surface memory `nreg=0`. `check_simulator.py` and `examples/ex1_two_outcomes.py` print this identifier.

## Requirements

- Python 3.8 or later.
- NumPy.
- Matplotlib 3.5 or later (examples only).
- SciPy (optional; used for one reference check).
- A C compiler available as `gcc`:
  - **Linux:** install `gcc`.
  - **macOS:** the Xcode command-line tools provide `gcc`.
  - **Windows:** use WSL.

Tested with Python 3.13, NumPy 2.5, Matplotlib 3.11, SciPy 1.18 and GCC 13.3 on Linux.

The first `import tdsim` compiles `tdsim.c` twice, next to the source, into `_tdsim.so` (plain DVF) and `_tdsim_comb.so` (with the delayed terms, runout and loop delay). This takes a few seconds and needs write access to the folder. It is repeated whenever `tdsim.c` is newer than the libraries. The files of the archive are dated 1 January 2026, so after restoring or replacing `tdsim.c` from an archive, delete `_tdsim.so` and `_tdsim_comb.so`: otherwise the old libraries stay in use while the build identifier, computed from the source, changes.

If the compiler rejects `-march=native` (older Apple clang on Apple silicon, for example), build the two libraries once by hand in this folder:

```sh
gcc -O3 -shared -fPIC -DCOMB=0 -o _tdsim.so tdsim.c -lm
gcc -O3 -shared -fPIC -DCOMB=1 -o _tdsim_comb.so tdsim.c -lm
```

## Quick start

```sh
pip install -r requirements.txt
python check_simulator.py              # builds the libraries; 9 checks (8 without SciPy), about 5-10 s
python examples/ex1_two_outcomes.py    # the figure of Section 4.2; plot in output/
```

```python
import params as P                       # run from this folder, or add it to sys.path
from zoa import a_lim
from tdboundary import classify

rpm, g = 2500.0, 1500.0                  # spindle speed (rpm), DVF gain (V s/m)
a = 0.9 * a_lim(rpm, g)                  # 15.51 mm: 0.9 of the linear limit
vmax = P.F_MAX / P.GA_GAIN               # clip at 9 V (27 N)

print(classify(rpm, a, g, vmax, nreg=0)["chatter"])             # step entry: True
print(classify(rpm, a, g, vmax, nreg=0, edge=True)["chatter"])  # face entry: False
```

The linear limit says this cut is stable. With the 9 V clip, a step entry from rest saturates the command and ends in chatter, whereas a face entry settles.

## Model

The equations below use the following symbols:
- `x`: displacement of the workpiece at the cutting point, normal to the feed (the flexible direction).
- `q`: internal coordinate of the actuator.
- `V`: command voltage.
- `T`: tooth period.
- `phi`: angle of a tooth element.

```
m x'' + c x' + k x = f_cut + f_act
q'' + a1 q' + a0 q = V,            f_act = ga (V - a1 q' - a0 q)
V = sat(-g x', Vmax)               (DVF with a hard clip; Vmax = 0 means no clip)
h = fz sin(phi) - (x(t) - x(t - T)) cos(phi)   per tooth and axial layer, 0 if h <= 0
f_cut = -sum (Kt sin(phi) - Kr cos(phi)) dz h
```

- **Discretisation.** The cutting force is summed over the 4 teeth and 30 axial layers of the helical tool. A revolution has 512 steps, so a tooth period is 128 steps. Each step is integrated by two RK4 sub-steps. The force is re-evaluated at every RK4 stage (`fmode=1`, the default), with the delayed displacement taken from a cubic Hermite interpolant of the stored history. `fmode=0` holds the force over a step instead; that textbook scheme lowers the simulated limit by up to 9 %.
- **Divergence.** A run stops when `|x|` exceeds 1 cm. It then returns `diverged=True`, which is counted as chatter. The stored histories stay at zero after the stop (only `t` is filled), so check `diverged` before reading them, for example over the last revolution.
- **Parameters.** The values in `params.py` come from Ozsoy, Sims and Ozturk, J. Manuf. Process. 171 (2026):

  | Quantity | Value |
  |---|---|
  | Natural frequency | 129.3 Hz |
  | Stiffness | 1.34e7 N/m |
  | Damping ratio | 1.34 % |
  | Actuator force constant | 3 N/V |
  | `a1` | 15.834 1/s |
  | `a0` | 2785.6 1/s² |
  | Peak actuator force | 27 N (`Vmax` = 9 V) |
  | Tool | 16 mm, 4 teeth, 45° helix |
  | `Kt` | 660 MPa |
  | `Kr` | 180 MPa |
  | `fz` | 0.05 mm |
  | Cut | half immersion, down milling |

  The damping ratio of 1.34 % is the value that reproduces the curves computed in that paper; its Table 1 gives 1.45 %, which `params.set_damping(0.0145)` selects. The flexible direction is taken normal to the feed. `params.py` states the source of each value. To change another value, edit `params.py` before the modules are imported: the mass `M` and the damping `C` are computed there from `K`, `FN` and the damping ratio, and the other modules copy several constants at import, so a value assigned to a `params` attribute at run time reaches some modules but not others (`simulate` but not `a_lim`, for example). `params.set_damping` is the run-time switch; call it in every worker process.

## `tdsim.simulate`

```python
simulate(rpm, a, g, vmax=0.0, store=False, nrev=50, nsub=2, spr=512, nlay=30, fz=P.FZ,
         fmode=None, ramp_a=0.0, ramp_f=0.0, f0=0.0, edge=False, kick_step=-1, kick_dv=0.0,
         clip_on=0, nreg=1, pert=None, g2=0.0, kd=0.0, comb_delay=1.0, runout=0.0,
         runout_phase=0.0, loop_delay=0.0)
```

All quantities are in SI units: m, s, V and V s/m. The axial depth is `a`, in m.

| Argument | Meaning |
|---|---|
| `vmax` | Clip on the applied command `\|V\|`, in V; 0 means no clip |
| `nrev`, `spr`, `nsub`, `nlay` | Revolutions, steps per revolution, RK4 sub-steps per step, axial layers. `spr` must be a multiple of the number of teeth. |
| `nreg` | Chip memory. 1: `x(t - T)` only, the default. 2 to 8: the least chip over that many passes. **0: the full surface memory**, where the chip is cut against the deepest earlier pass at the same angle. |
| `edge` | Face entry: the tool enters a workpiece face normal to the feed and is fully engaged after 40 revolutions |
| `ramp_f`, `f0` | Feed ramp: the feed per tooth rises from `f0*fz` to `fz` over `ramp_f` revolutions |
| `ramp_a` | Depth ramp over `ramp_a` revolutions (idealised; not with `nreg=0`) |
| `kick_step`, `kick_dv` | Velocity kick `kick_dv` (m/s) added to `x'` at step `kick_step`. A negative step means no kick. For revolution `r` and phase `p` of 16: `kick_step = r*spr + (p*(spr//4))//16`. |
| `pert` | Full-state perturbation at `kick_step`: a dict with the deviations `x`, `v`, `q`, `qd` of the state and `hx`, `hv` of the stored `x` and `x'` at 0, 1, ..., `spr//4` steps back (arrays of length `spr//4 + 1`, whose first entries are ignored: `x` and `v` set the current values) |
| `clip_on` | First step at which the clip applies |
| `g2`, `kd` | Delayed terms: `V = sat(-g x' - g2 (x' - x'(t-T)) - kd (x - x(t-T)), vmax)`. The article's DVF + D is `g = g1`, `g2`, `kd = 0`. |
| `comb_delay` | Delay of those terms in tooth periods: 1 is exact; 4 is a spindle-period comb |
| `runout`, `runout_phase` | Eccentric radial runout of the teeth, in m and rad (needs `nreg != 1`). The settled cut then repeats once per revolution, not once per tooth period, so `classify` and `boundary` call it chatter; judge such runs once per revolution with `classify_run(x, spr, diverged, N=1)`, as the article did |
| `loop_delay` | Loop delay in s, at least one step: the command uses the motion at `t - loop_delay` |

`simulate` returns a dict with these keys:

| Key | Meaning |
|---|---|
| `max_demand` | Largest command demanded before the clip, `\|g x'\|` plus any delayed terms |
| `max_fact` | Largest actuator force `\|f_act\|`, in N |
| `max_x` | Largest displacement `\|x\|`, in m |
| `max_v` | Largest applied command `\|V\|`, in V |
| `diverged` | Whether the run stopped because `\|x\|` exceeded 1 cm |

With `store=True` it also returns `spr` and these histories, each of length `nrev*spr + 1`:

| Key | Meaning |
|---|---|
| `t` | Time, in s |
| `x` | Displacement, in m |
| `v` | Velocity, in m/s |
| `fact` | Actuator force, in N |
| `fcut` | Cutting force, in N |
| `vcmd` | Applied command, in V |

The second library is loaded automatically when any of `g2`, `kd`, `comb_delay`, `runout` or `loop_delay` departs from its default.

**The article's runs use the full surface memory, `nreg=0` (Section 4.1 of the article).** The only exception it states is the off-axis runs of certificate C3, which use `nreg=4`. In the full repository, some other stored results were also simulated with `nreg=1` or `nreg=4`, for example the published condition of Section 3.1 (`src/objective.py`, default `nreg=1`) and the simulator checks of the supplement to Section 7 (`results/c4_robust.npz`, `nreg=1` and `nreg=4`). Without the full memory, clipped chatter can grow spuriously beyond 1 cm after a kick or an entry transient: with the default `nreg=1` the clipped step entry of the quick start stops at 1 cm, whereas with `nreg=0` it ends in bounded chatter.

## Classifying a run and searching a limit (`tdboundary`)

- **`classify_run(x, spr, diverged)`** applies the chatter classifier D1 to a stored displacement history. A cut is stable when the once-per-tooth differences of `x` decay over the second half of the window. It returns `stable` and the fitted growth factor.
- **`classify(rpm, a, g, vmax, **options)`** runs the cut and judges the 300 revolutions after the entry, the kick or the switch-on of the clip. The `options` are those of `simulate`. It returns `chatter` and the run itself under `run`.
- **`boundary(rpm, g, vmax, a_lo, a_hi, growth, **options)`** returns the largest depth below which every scanned depth is stable. It scans upwards and then bisects; when no depth up to `a_hi` chatters it returns `a_hi`, which is then only a lower bound on the limit. The article's entry limits used `a_lo = 0.25 a_lim`, `a_hi = 1.05 a_lim` and `growth = 1.08`.

D1 can place step-entry limits near the linear limit too high: by 0.05-1.5 % where long runs checked it, by at least 4.4 % at 2000 rpm, near the forced resonance, where the limit reaches the top of the depth ladder (1.05 a_lim), and, judging from the unclipped step-entry limits, which should lie at the linear limit, by up to about 3 % at 2040-2480 rpm. It does not bias kick-based results or clipped limits well below the linear limit.

## Reproducing results of the article

| Script | Article | Expected output (stored with the article) |
|---|---|---|
| `check_simulator.py` | Simulator appendix | 9 checks pass (8 without SciPy) |
| `examples/ex1_two_outcomes.py` | Section 4.2 and its figure | 7.0 mm/s returns to the forced orbit (x −26.0 to −18.6 µm, V −6.24 to 5.49 V). 7.6 mm/s ends in clipped chatter (x −393 to 356 µm, V ±9 V). |
| `examples/ex2_entries.py` | Sections 4.1 and 4.3 | At 0.9 a_lim and 2500 rpm, the clipped step entry chatters; it settles without the clip. The face entry and the feed ramp settle. |
| `examples/ex3_critical_kick.py` | Sections 4.2 and 4.4 | The critical kick at phase 0 is 7.288 mm/s. Over 16 phases the minimum is 7.210 mm/s and the median 8.300 mm/s (`--phases all`). Without the clip, no kick up to 3 m/s ends in chatter. |

On one core of our machine, a 400-revolution run of this cut takes about 1 to 1.5 s. The larger campaigns of the article are in the full repository, under `src/`:
- the maps over 251 speeds;
- the basins at four speeds;
- the certificates;
- the Monte Carlo studies (under `verification/paper/`).

They take hours on 3 to 4 cores and keep a cache of finished jobs. For many runs in parallel, use processes (`multiprocessing`) and set `OMP_NUM_THREADS=1`.

## Licence and citation

[To be completed by the authors before public release: the licence (e.g. MIT or BSD-3-Clause), the reference of the published article and the address of the full repository cited above and in the examples.]
