# dtw-flex bridge (v0 prototype)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A budget-capped, noisy Opentrons Flex cell assay in place of DrugTargetWorld's noiseless `clamp()` oracle.**
The assay is grounded in macrophage efferocytosis and inflammation resolution driving ischemic heart
disease and remodeling.

This repo vendors two upstream projects and adds an adapter, `dtw_bridge/`, between them:

- **`DrugTargetWorld/`**: a benchmark for causal target discovery in cardiovascular disease. Targets are anonymized
  (`PROT_xxxx`) and interventions come from an idealized `request-experiment` CLI.
- **`flex-assay-bench/`**: a sim-to-real digital twin and simulator for Opentrons Flex liquid handling.
- **`dtw_bridge/`**: compiles candidate IDs into a Flex protocol, then reads the simulated plate with a hidden-truth
  oracle.

Neither upstream directory is modified. Only DrugTargetWorld's README and docs are vendored, because its generator
and oracle are not public yet.

## Status

- Everything is SIMULATED. No protocol here has run on a robot.
- All biology is a placeholder: the 8-protein panel, roles, effect sizes, proxy fidelity and correlations were chosen
  by hand, not from the literature. A literature pass is the first item in
  [future_updates.md](future_updates.md), and results say nothing about real biology until it is done.
- Robot minutes come from the bench's timing model. Pipetting CV is the bench's simulated value.
- The budget cap is recorded per plate. A running spend ledger is not implemented.
- The CLI mirrors the documented `request-experiment` flags and has not been tested against the real tool.

## Quick start

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e "flex-assay-bench[test]" pyyaml
.venv/bin/python dtw_bridge/test_smoke.py
```

`test_smoke.py` is the one-command check. It compiles three plates, runs the oracle on each, and prints a summary table.

## Commands

| Command | What it does |
|---|---|
| `python dtw_bridge/dtw_to_flex.py --proteins IMM_PROT_01 ... --direction inhibit --output dtw_bridge/protocols/run_001.py` | compile a protocol and a layout and cost manifest |
| `python dtw_bridge/plate_reader_oracle.py --manifest dtw_bridge/protocols/run_001.manifest.json` | simulate the plate and write `dtw_bridge/outputs/run_001.readout.json` |
| `python dtw_bridge/test_smoke.py` | end to end: compile, read, check leakage, calibration and biology |

## The plate

Every plate is a 96-well assay plate with a fixed geometry:

| Columns | Contents |
|---|---|
| 1–8 | up to 4 candidates, duplicate rows, 8-point 3-fold series from 3000 nM |
| 9–10 | `SPIKE_LOW`, `SPIKE_MED`, `SPIKE_HIGH` calibrators, plus matrix blanks |
| 11–12 | vehicle and isotype controls |

The series is made at 2x in a deep-well plate, then stamped onto seeded cells. The oracle reads columns 9–12 to compute
live `% recovery` (QC window 80–120%) and the limit of detection (vehicle and isotype mean + 3 SD) on every plate.

## Design rules

Four properties are load-bearing.

**Strict anonymization.** Real gene symbols exist only in `dtw_bridge/oracle/private_ground_truth.json`. The compiler,
the priors, generated protocols, manifests and readouts never contain them, and `test_smoke.py` scans every artifact.
`plate_reader_oracle.py` is the only module that reads the truth file, and it aborts before writing if its report
would leak a gene symbol or role label.

**Declarative priors.** Biological assumptions live in `dtw_bridge/priors/macrophage_ihd_v0.yaml`, apart from the code,
so an outer calibration loop can mutate them: `proxy_fidelity`, `off_target_bleed`, `pipetting_cv`, noise, the
dose-response shape, the spike calibration and the budget. The YAML holds no per-protein roles.

**No fake costs.** Robot time, tip use and per-well volume CV come from the bench simulator, and every protocol must
pass `opentrons_simulate` and match the bench's strokes.

**Sequential build.** The compiler, the oracle and the smoke test were built and reviewed one at a time.

## Layout

```
dtw_bridge/
  dtw_to_flex.py          protocol compiler (reads only the priors)
  plate_reader_oracle.py  hidden-truth plate reader (the only reader of the truth file)
  test_smoke.py           end-to-end test
  priors/                 macrophage_ihd_v0.yaml
  oracle/                 private_ground_truth.json  (PRIVATE)
  protocols/              compiled protocols and manifests
  outputs/                anonymized plate-reader reports
DrugTargetWorld/          upstream, vendored unmodified
flex-assay-bench/         upstream, vendored unmodified
future_updates.md         running list of deferred work
```

## Roadmap

See [future_updates.md](future_updates.md): literature-based panel and weights, a spend ledger, and measured
liquid-handling values.

## Credits

- DrugTargetWorld: Bruna Gomes's group.
- flex-assay-bench: Di Hu / OpenRSI.

## License

The code and documentation in this repo's own files (`dtw_bridge/`, `README.md`, `future_updates.md`) are released
under the [MIT License](LICENSE).

The vendored upstream directories keep their own licenses, which are also MIT:
[`DrugTargetWorld/LICENSE`](DrugTargetWorld/LICENSE) and [`flex-assay-bench/LICENSE`](flex-assay-bench/LICENSE).
The root license does not replace them.
