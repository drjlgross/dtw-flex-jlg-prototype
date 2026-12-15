# Future updates

Running list of work deferred from the v0 build. Add new entries at the bottom.

## 1. Literature pass and data extraction for the baseline panel and weights

**Status:** open. This blocks the panel from being used for anything beyond the v0 smoke test.

**Problem:** the eight proteins in `dtw_bridge/oracle/private_ground_truth.json`, their roles (driver, reverse-causality trap, bystander), the weights `w` and the observational correlations are all v0 placeholders. They were chosen from general background knowledge, without a literature search or any data extraction. The same applies to the module-level `proxy_fidelity` values and the other numbers in `dtw_bridge/priors/macrophage_ihd_v0.yaml`.

**To do:**
- Run a structured literature pass on macrophage efferocytosis and inflammation resolution in ischemic heart disease and remodeling.
- Extract effect sizes from the sources, for example Mendelian randomization estimates, trial results and perturbation studies.
- Use the extraction to justify or replace the choice of genes, role assignments and effect directions.
- Use it to set the `w` magnitudes and observational correlations.
- Use it to set the `proxy_fidelity` values and the off-target bleed.
- Record a citation for every number so the provenance is auditable.
- Re-check the contested calls, especially the role of the galectin-3 gene (LGALS3), whose causal status is disputed.

**Do not skip this step before the panel goes anywhere:** until then, results from the oracle say nothing about real biology.

## 2. Enforce the budget cap with a running spend ledger

**Status:** open. `dtw_to_flex.py` records the per-plate price and the cap in each manifest but does not track cumulative spend, so nothing stops a caller compiling more than `max_plates` plates.

**To do:** add a ledger (and a `--balance` flag mirroring `request-experiment --balance`) that refuses to compile past the cap in `macrophage_ihd_v0.yaml`.

## 3. Replace placeholder liquid-handling assumptions with measured values

**Status:** open. The dead volumes (10 uL stock wells, 1500 uL trough), the 30 uL stock add, the 2x dilution-plate stamp scheme, the 120 min incubation, and the t50/t200 tip split are v0 design choices. Pipetting CV comes from the bench's simulator, not from a robot, and robot minutes come from its timing model.
