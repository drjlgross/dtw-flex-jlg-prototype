# Sim to real: dye and water runs from the six-workflow plan on a Flex

A 3D twin of the Opentrons Flex that replays each protocol of the six-workflow plan as it was
simulated and, for the 4 that ran, as it ran, command by command. Live page:
<https://di-omics.github.io/flex-assay-bench/sim-to-real/>

Each protocol has up to three versions side by side:

- **Plan**: the engine's simulation of the published plan (`operator-plan/roadmap/` at commit 46d226a).
- **File that ran**: the engine's simulation of the protocol file the Flex was given, with that
  run's own settings.
- **Flex**: the robot's own command log for the run.

Select an assay to see its biological question and intended readout. Choose a transfer or mix to
see its purpose, its rehearsal material and the affected wells. The 5 runs filmed by both
cameras were started and resumed from a Python script through PyLabRobot's connection to the Flex's
HTTP API. I loaded the labware and liquids by hand, and the Flex's own engine ran the pipetting
commands.

The deck, labware and wells come from Opentrons' definitions and the labware offsets stored on the
robot. Each step shows the well, volume, height above the well bottom, flow rate, push-out and tips,
how long it took on the Flex and a model time; for the filmed runs, also its time in the
full-length camera recordings. Wells fill with dye and water as the run goes.

## The story in 5 steps

1. The twin came first: a 3D twin of the Flex (`twin/`) and the plan with each protocol simulated
   (`operator-plan/`), public about 30 minutes before the first run's first command.
2. Then the real Flex: 9 dye and water runs of 4 protocols from 3:40 PM to 7:10 PM. No cells,
   peptides or assay reagents were used, and nothing was read out. A clean pass of all 4 is about
   84 minutes of robot time, before the incubations a real assay adds.
3. The gap was in the plan: every logged command matched the simulation of the file that ran; the
   plates, the heights and the mixing had to change. IP-One took 5 runs (3 stopped early, 2
   finished), and the last 4 runs all finished.
4. The real runs tuned the twin: its time model is fitted on the robot's logs and predicts each
   finished run's motion time within 13% on runs it did not see.
5. The last mile is the liquid: delivered volumes were not measured. Next: the same files with
   rhodamine B as the dye, read on a plate reader, so the twin's liquid model can be tuned on
   measured plates, and then the RL policy (`docs/rl_bridge.md`), which has picked pipetting
   settings only in simulation so far.

## What the runs show

- 9 dye and water runs of 4 protocols (IP-One, cAMP Gs, beta-arrestin, plasma stability): 6 finished and 3 were
  stopped early. A 10th run (the plan's IP-One file) was stopped before its first command and is
  left out. cAMP Gi, gastric and intestinal stability were not run: their twins are simulations.
  The page counts 7 protocols where the plan counts 6 workflows, because cAMP Gs and cAMP Gi have
  separate tabs.
- All 2,158 commands in the Flex's logs matched the engine's simulation of the file that ran,
  command for command; 3 of them were cancelled when their run was stopped. They include 1,536
  completed aspirates and dispenses.
- The gap sat in the plan. Every run used Corning 360 uL flat plates in place of NEST 200 uL. From
  the second IP-One version on, the files paused for loading by hand and pushed out only on the last
  stroke of each mix. The finished IP-One runs, cAMP Gs and beta-arrestin ran at new heights; plasma
  kept the plan's. In IP-One, a push-out on every stroke (the plan and the first version) forces the
  head out of the well to reset its plunger 89 times over the full file; the first run made 81 of
  those before it was stopped. The second version does it 12 times, and at the same volumes and flow
  rates the median aspirate in the dilution plate fell from 2.9 s to 1.5 s.
- A timing model per command type (a fixed cost, plunger time, distance moved and plunger-reset
  lifts), fitted on the other runs and never on the run it predicts, lands within 13% of each
  finished run's motion time. A lift costs about 1.3 s. The 2 finished IP-One runs used the same
  file and settings, so each was predicted partly from the other.

## Limits

- No plate reader: well volumes on the page are what the commands moved, not measurements.
  Instead, 7 of the 9 runs were filmed by the deck camera, 5 of them also by a GoPro.
- The head's path between logged positions is drawn by the twin; the log records each command, not
  the path between them.
- The calibration probe would not seat, so labware positions use the offsets already stored on the
  robot, with no fresh position check.
- Clock times are local time (UTC-8). GoPro times carry the alignment uncertainty shown on each step.

## Files

- `index.html`: the page (three.js r128 from cdnjs). It reads `twin-data.json`.
- `assay-steps.js`: labels the assay role of each command from its route and workflow.
  Run `node --test sim-to-real/assay-steps.test.cjs` from the repository root to verify the labels.
- `twin-data.json`: a JSON array, one record per line. The first is `meta` (deck, labware
  definitions, the timing model, the workflows); then the plan simulations (`plan-<workflow>`), the
  Flex runs (keyed by the first 8 characters of the run id) and the simulation-only twins
  (`<workflow>-sim`). Each record has `steps`, one per engine command: `o` command type, `s` slot,
  `w` well, `x` tip-end position of channel A in deck mm, `h` height above the well bottom (mm),
  `v` volume (uL), `f` flow rate (uL/s), `p` push-out (uL), `t` start and end in seconds from the
  run's first command, `st` status, `m` 1 when the Flex ran the same command as the simulation,
  `e` model seconds.
- `build_twin.py`: rebuilds `twin-data.json`. It needs the run exports, the protocol files that ran
  and the GoPro offsets, which are kept outside this repo; the plan side comes from git. Usage is in
  its docstring.
- `footage/`: the Flex deck camera's view of the 5 runs that both cameras filmed, cropped to the
  deck, at 8x with still stretches cut (H.264, no sound). The page plays each clip under the twin
  and keeps the 2 in step. The GoPro view and the full-length recordings are kept outside this repo.
- `preview.png`: the picture shown when the page's link is shared.

To view the page locally, from the repo root: `python -m http.server 8000`, then open
`http://localhost:8000/sim-to-real/`. That server cannot seek inside a video file, so the footage
may not play there and does not follow the twin; the published page does both.
