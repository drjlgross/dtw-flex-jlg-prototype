# Liquid handling: from the twin to the robot (levels 3 and 4)

Di Hu

**Status.** Level 3: environment built, twin not yet within tolerance. Level 4: not started; it needs
real plates. Every number on this page is SIMULATED, from a twin whose physics is ASSUMED until real
plates are fitted. Nothing here has run on a robot, and no code here talks to one.

## What is here

| File | What it does |
|---|---|
| `flexbench/lhmodel.py` | The liquid-handling twin: one plate run on the Flex 8-channel 1000 uL head, per-well volume, concentration and reading, seconds and tips; `EXPERT`, `maker_default`, `score` |
| `flexbench/envelope.json`, `flexbench/envelope.py` | The action envelope: fixed limits for every liquid-class field per plate, with a reason for each; `guard(lc, task)` clamps and explains (plain code, never learned) |
| `flexbench/lhproto.py` | `render(task, lc)`: a Flex protocol (apiLevel 2.20, `flex_8channel_1000`) that performs the task with exactly those settings, every parameter explicit |
| `flexbench/lhenv.py` | `LiquidHandlingEnv`: residual actions on the expert class, through the guard, scored by the twin; dev and hidden task sets with fixed seeds |
| `flexbench/lhpolicy.py` | `ResidualPolicy`, `train_cem`, baselines `expert`, `naive`, `oracle`, `evaluate`, and the CLI `train`, `eval`, `propose` |
| `flexbench/lhpolicy_trained.json` | The policy trained for the results below (SIMULATED) |
| `flexbench/calibrate.py` | `fit(observations, prior)`: Theta from read plates, with intervals; reads a plate CSV with `ingest.read_plate_csv` |
| `flexbench/gap.py` | `compute(...)`: the sim-to-real gap (twin error / spread of repeat real runs, dimensions fixed before any run); `runs_needed()` names the real plates |

## The twin

From the maker, not assumed (opentrons_shared_data 10.1.0):

- liquid height from volume: the inner-well geometry of the Corning 96-well flat plate, the NEST 2 mL
  deep-well plate and the NEST 12-well reservoir (checked against the maker's own frustum math);
- flow rates, delays, push-out and air gaps of the maker's liquid classes (water and glycerol_50,
  version 3) for this pipette and Flex filter tips;
- the pipette's default flow per tip and its push-out travel (79.52 uL).

My doctrine as written: the expert class (`lhmodel.EXPERT`). Aspirate 1.0 mm above the bottom; dispense low but
above the liquid (0.8 mm over the surface) where a tip goes back to a shared trough; dilution carries in
the liquid, halfway down plus 0.5 mm, as the dye plan does; push-out 10 percent of the stroke; no dwell
for water-like liquids; the maker's flows; 5 mixes at 60 percent of the well for dilutions.

The settings the committed assay protocols use (`lhpolicy.committed()`) differ from that in 2 ways: the
push-out is capped at 5 uL and left out where the tip ends in the liquid, and water-like liquids move at the
slower flows of `labware.FLOW`. That is the baseline a trained policy has to beat.

ASSUMED, to be fitted: every coefficient of the physics. Per stroke and channel the twin models
under-aspiration when the tip is near or above the remaining liquid, occlusion near the bottom, flow and
viscosity (CV and viscous lag), droplet retention and push-out recovery, dispense height (contact, wicked
off just above the surface, hanging drops and splashes higher up, bubbles when push-out or an air gap is
blown under the liquid), incomplete mixing in serial dilutions, carryover on the tip's outside,
per-channel bias on the 8-channel head, evaporation (edges faster), cells settling in the trough and
shear at high flow, drips of low surface tension liquids, and robot time from flows and moves. The 20
parameters to fit are `lhmodel.Theta` (with priors); the rest are constants in `lhmodel.py`, each
commented.

## Rewards (bounded in [0, 1])

- Uniform plate (low CV, low bias): quality = exp(-CV / 5%) x exp(-|bias| / 5%), from the reading.
- Serial dilution (expected dose range, low variability across replicate rows): quality = range covered
  x exp(-mean |log2 error| / 0.25) x exp(-mean replicate CV / 10%), over the points the reading can
  quantify (at least 0.03 above the blank); range covered is the longest run of points within 1.4-fold
  of plan.
- Small costs: 0.10 per robot hour and 0.05 per 96 tips. Reward = quality minus costs, clipped to
  [0, 1], so headroom = 1 - reward.

## The envelope

`envelope.json` holds the limits per plate type with a reason and a source for each field. Mine:
aspirate height never below 0.8 mm on flat plates and the tip always 0.5 mm under the liquid that stays
in the well; push-out at most 20 percent; delays at most 2 s; at most 5 mix cycles. The maker's: the
plunger's 79.52 uL push-out travel and the default flow per tip. The rest are marked draft and wait for
my word: flows at least 10 uL/s, dispense heights within the well less 2 mm, pre-wet at most 3
cycles, air gap at most 20 uL, mix 20 to 80 percent of the well, at least 2 mixes in a dilution, and
the deep-well floor of 1.0 mm. Every action of the policy passes through `guard`; `lhproto.render`
refuses a class the guard would change, so a protocol file always lies inside the envelope.

## Training and results (SIMULATED)

Training: cross-entropy method on a linear residual policy (17 features x 11 actions), 30 iterations,
32 candidates, each scored on the same 12 dev episodes (4 plates each, one instrument and liquid drawn
from the priors per episode); the policy with the best validation score is kept. 18 dev tasks (uniform fills and
serial dilutions of water, dye, DMSO, cells and a viscous liquid, in the 96-well and deep-well plates).
315 s of CPU at nice 5. Validation (24 dev episodes): 0.589 against the expert's 0.498.

Evaluation on the 7 hidden tasks, never used in training, 8 hidden seeds each: 56 paired episodes, 4
plates each, every policy on the same instruments, liquids and plate noise as the expert. Mean reward
and the paired difference from the expert with its 95 percent t interval:

| Settings | Mean reward | Difference from expert [95% interval] |
|---|---|---|
| expert (my doctrine as written: the maker's flows, push-out 10 percent with no cap) | 0.498 | 0 |
| naive (maker's defaults, guarded) | 0.359 | -0.139 [-0.195, -0.083] |
| committed (the settings the assay protocols use) | 0.580 | +0.082 [+0.058, +0.106] |
| policy (trained residual) | 0.581 | +0.083 [+0.056, +0.110] |
| oracle (true parameters known) | 0.604 | +0.106 [+0.076, +0.137] |

The policy against the committed settings: +0.001 [-0.014, +0.016]. In the twin, the trained residual does
as well as the settings the protocols already use, and no better. Most of its gain over the expert comes
from the push-out cap and the slower flows the expert leaves out. It beats the committed settings on 1
hidden task, the viscous dilution (0.356 against 0.286), where the committed rule keeps the maker's flows.

Per hidden task (difference from the expert):

| Hidden task | Expert | Policy | Oracle |
|---|---|---|---|
| dye plate: 11-point 2-fold, 100 uL | 0.473 | +0.046 [+0.004, +0.089] | +0.067 [+0.026, +0.107] |
| uniform dye 100 uL, 96-well | 0.626 | +0.043 [-0.003, +0.089] | +0.055 [+0.011, +0.100] |
| uniform DMSO 30 uL, 96-well | 0.474 | +0.108 [+0.026, +0.191] | +0.139 [+0.066, +0.213] |
| uniform cells 100 uL, 96-well | 0.664 | -0.012 [-0.013, -0.010] | +0.023 [+0.011, +0.035] |
| uniform water 600 uL, deep-well | 0.658 | +0.015 [+0.004, +0.026] | +0.009 [-0.012, +0.031] |
| dilution viscous 2-fold 8 points 120 uL, 96-well | 0.200 | +0.155 [+0.063, +0.248] | +0.213 [+0.069, +0.356] |
| dilution water 2-fold 11 points 500 uL, deep-well | 0.389 | +0.226 [+0.198, +0.254] | +0.238 [+0.215, +0.261] |

What the policy changed on its first plate, before any feedback: slower aspiration (716 to about
200-330 uL/s for water-like liquids), little or no push-out on most tasks (push-out blown into the liquid
makes bubbles in the twin) but more for DMSO, the aspirate height down to the 0.8 mm floor, the dispense
0.2 to 1.6 mm higher, short delays (0.1 to 1 s), 1 pre-wet cycle for some tasks, an 8 uL air gap for DMSO
(drips), and 3 mixes instead of 5 in the water-like dilutions. In 214 of its 224 hidden plates the guard clamped at least one setting (most often the
aspirate height at its floor and the dispense flow at the maker's maximum): the policy leans on the
limits I set, which says the twin would reward going further than I allow. On cells it is slightly worse
than the expert. Reproduce: `python -m flexbench.lhpolicy eval`.

## What this does not show

- The policy was trained on an assumed model. Its gain over the expert is a gain in the twin; the size
  of every effect it exploits (aspiration speed against CV, bubbles from push-out under the liquid,
  drips of DMSO, viscous mixing) is a prior, not a measurement.
- The oracle knows the twin's true parameters; it is an upper reference inside the twin, not something
  a real run can reach.
- Level 3 needs an environment whose twin is within tolerance (level 2c). This twin has not been
  compared with a single real plate, so the environment is built and the twin is not yet within
  tolerance.
- Level 4 needs at least 20 paired runs on hardware (expert and policy on the same day, same reagents),
  in 2 sessions a week apart, with the paired difference and its 95 percent interval reported the same
  way as above. None has been run.
- A fitted parameter that the plates only just identify keeps much of its prior, and its bootstrap interval
  can miss the truth. In the recovery test, 4 simulated uniform plates identify k_disp at a ratio of 0.70
  (the cutoff): the fit gives 1.15 for a true 2.0, with a bootstrap interval of 0.71 to 1.59. The reader's
  units change none of this: the same plates read at a gain of 1, 1.7 or 5 give the same fit.

## What the first real plates will change

- My dye plate (11-point 2-fold dilution in 8 replicate rows with a water column, run as
  committed in `protocols/dye_96_p1000.py`; `calibrate.dye_run()` describes those settings to the twin)
  can be fitted the moment its CSV exists: `calibrate.fit_dye_plate(path)`. In simulation that one plate
  pins down the reader's gain and the overall noise scale and says something about mixing, but little
  else: the dispense-height, flow, push-out and evaporation sensitivities stay at their priors
  (`calibrate.identifiability` reports this per parameter), and no reading alone gives the absolute
  volume, which needs a weighed plate. `gap.compute` on it reports "not enough data" (1 session), and
  `python -m flexbench.lhpolicy propose --measured plate.csv` writes the next round's settings sheet.
- The designed plates in `gap.runs_needed()` (uniform plates at the expert height and high above the
  liquid, a weighed water plate, the dye plate as committed, with the expert class and with the maker's
  defaults; 3 sessions on different days, 21 runs) identify the row biases and the dispense-height
  effect and give the spread of repeat runs that sets the tolerance. The gap's dimensions and units are
  fixed in `gap.DIMS` before any run: volume per well (uL), plate CV (percent), reading relative to its
  reference, run or per-step time (s), and for dilutions the log2 error and the replicate CV per point;
  `gap.agreement` checks that twin and robot ran the same commands with the same errors at each step.
- Then: the policy is retrained on Theta drawn from the fitted posterior instead of the priors; the
  twin's predictions for the held-out conditions are written down before the next session; `gap.compute`
  decides level 2c; and only then do paired runs (`python -m flexbench.lhpolicy propose`) count toward
  level 4. If the first plates show that a direction the policy uses (slower aspiration, less push-out
  in the liquid) does nothing on the real head, the twin's coefficient goes to near zero and the policy
  stops using it.

## Commands

```
python -m flexbench.lhpolicy train                 # retrain with the committed settings: out/lhpolicy/policy.json
python -m flexbench.lhpolicy eval                 # hidden tasks: expert, naive, committed, policy, oracle
python -m flexbench.lhpolicy propose --protocols  # next real round: settings sheet and protocols
python -m flexbench.lhpolicy propose --measured plate.csv   # adapt to the last real dye plate
```

`propose` writes `proposal.json` and `proposal.csv` under `out/lhpolicy/proposal/`: for each plate the
expert's and the policy's settings, the envelope limits for each field and the twin's SIMULATED
prediction. I run them with water or dye; nothing is sent to a robot.
