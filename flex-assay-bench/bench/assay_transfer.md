# From the Flex simulation to an interpretable plate

The first physical question is whether the predicted plate and the measured plate agree. A successful protocol-engine check establishes the sequence of commanded strokes. Concentration recovery, assay signal and elapsed time to passing QC each require their own observation.

## Choose the correct dye profile

For the model comparison, keep the frozen Opus/Astra protocol, standards and scorer together. Its camera method estimates dye concentration at a specified fill volume. Independent volume evidence needs a separate measurement. Use physical observations for measured fields in an assay packet.

| Property | Model comparison protocol | This repo's default dye plate |
| --- | --- | --- |
| Location of working stock or highest dye | Column 1, undiluted | Column 11, half stock |
| Direction and weakest point | 1 -> 11, ends at 1/1024 | 11 -> 1, ends at 1/2048 |
| Water blank | Column 12 | Column 12 |
| Final well volume | 80 uL | 100 uL |
| Tips per plate | 184 | 96 |
| Physical scoring path | Frozen `plate_race` ledger and independently qualified standards | `flexbench ingest` with this repo's own hand-standard map |

Swapping the scoring paths changes the expected concentration at every dose column. Match the run ID, protocol hash, plate ID, orientation and expected map before interpreting results. Store original photos, raw reader exports and command logs with those IDs. [Frozen comparison protocol and operator guide](https://github.com/di-omics/ot-flex-automation/tree/c1eecdef59a88e8f8a40e557164a02babb1c1d5a/bench)

Use `python -m flexbench engine-check` for a computer-only rehearsal. In the 2 dye protocols, the runtime parameter `dry_run` (Skip pauses) skips operator pauses; the assay protocols have no such switch. Starting any protocol on a real Flex still executes the liquid-handling commands.

## First assay runs

Start with one reference-only IP-One comparison at a site with a compatible reader. Qualify standards, the optical negative, vehicle and reference response on an independently prepared comparison plate. Predeclare criteria for recovery, readable range and replicate agreement before reviewing the Flex plate. Compare reference log EC50 and Emax only when controls pass and the dose range supports the fit. Repeat on an independent plate or day before attributing a difference to the robot. The dye gate of 15% is specific to the comparison's dye dilution. [Assay Guidance Manual, HTS Assay Validation](https://www.ncbi.nlm.nih.gov/books/NBK83783/)

| Branch in this repo | Physical evidence needed before interpreting a response |
| --- | --- |
| IP-One Gq | Plate IDs, time-resolved 620 and 665 nm channels, IP1 standards, donor-only optical control, vehicle and reference agonist. The raw competitive ratio decreases with increasing IP1. [IP-One manual](https://resources.revvity.com/pdfs/rvty_ls_manual_62IPAPEB-62IPAPEC-62IPAPEJ.pdf) |
| cAMP Gs and Gi | Use the kit-specific cAMP standard curve and receptor-appropriate reference. For Gi, confirm the forskolin condition locally. Compare a complete-detection basal control with a forskolin-only control before interpreting inhibition. The existing donor-only well measures optical background. The default map does not supply a separate complete-detection basal condition for this comparison. [Gs manual](https://resources.revvity.com/pdfs/rvty_ls_manual_62AM4PEB-62AM4PEC-62AM4PEJ.pdf); [Gi manual](https://resources.revvity.com/pdfs/rvty_ls_manual_62AM9PEB-62AM9PEC-62AM9PEJ.pdf) |
| PathHunter beta-arrestin | Link day-one plating and day-two detection to the same physical plate. Record cell lot, actual elapsed intervals, vehicle, reference response and raw luminescence in RLU. Confirm the ADRB2 kit's cell-line-specific timing and plate. [PathHunter eXpress manual](https://www.cosmobio.co.jp/product/uploads/document/DRX_70-255-PathHunter-eXpress-Beta-Arrestin-Human-and-Ortholog-Assay_REV6_1.pdf) |

Count the concentrations actually delivered. The HTRF assay plates devote a column to the optical control and provide ten nonzero dose levels plus vehicle. If eleven active doses are required for the cell comparison, revise the HTRF plate map first. One option is a 384-well layout with separate positions for the eleventh dose, vehicle, optical controls and standards. Check the transferred doses in simulation. The current beta-arrestin plate already provides eleven nonzero levels plus vehicle. Qualify the actual assay plates and reader settings at the site.

## Capture the measured channels

Keep the instrument's original export and normalize a copy to a tidy CSV. HTRF uses `plate_id,well,620,665`. PathHunter uses `plate_id,well,rlu`. Archive the exact plan when preparing the robot protocol, alongside its file hash. After the run, reconcile the protocol, physical plates and completed commands. For a 96-well IP-One assay with separate assay and standards plates, import the readings against that archived plan.

```sh
python -m flexbench.reader_packet --plan executed-plan.json \
  --assay-plate-id ASSAY001 --standards-plate-id STD001 --run-id FLEX001 \
  --input counts.csv --out intake.json
```

The 384-well HTRF plans embed the standards on the assay plate. For a 96-well beta-arrestin plate, provide the separate `--day1-run-id` and `--day2-run-id`. For an offline rehearsal, `--assay ip1 --format 96` reconstructs the default design. A complete intake returns 0. Missing, duplicate or invalid planned readings produce a diagnostic packet and return 1. Review coverage and identifiers before fitting a curve. Keep HTRF ratios in ratio units when standards fail. Quantitative release requires validated standards and a qualified reference response.

## When to test an adaptive policy

For the model comparison, give Opus 5.5 and Astra 6.2 the same simulator output and public references. Seal each model's prediction of the readable levels and weakest-column bias before revealing local calibration or plate measurements. Freeze the protocol and pass rule. Both arms start without RL, with up to three physical starts each. Record shared calibration time separately. Score time from each arm's bench availability through its first passing QC, per-level error and coverage, and real starts including aborts. If both first plates pass unchanged, the forecasts can still be scored and the measured times characterize the shared procedure. Comparing model-driven recovery requires an opportunity to make a corrective decision.

The arm-robotics gap includes contact dynamics, friction and camera pose during motion. The Flex shares mechanical uncertainties such as tip seating and labware height. Its additional gaps include how much liquid actually moved, mixing, cell state, incubation timing, and the mapping from plate to reader signal. An apparently correct stroke can lead to an incorrect concentration or an uninformative readout. [Peng et al., physical robot transfer study](https://xbpeng.github.io/projects/SimToReal/); [Assay validation guidance](https://www.ncbi.nlm.nih.gov/books/NBK83783/)

The current model gets one follow-up experiment. Compare a fixed rule and a one-step information-gain policy for choosing a repeat versus a new concentration, with the same observations and well budget. Consider a sequential RL environment when multiple decisions can change the remaining material, future observations or recovery options. Estimate error distributions on calibration plates. Reserve independent plates, days or lots for evaluation and give every policy the same physical budget. [Kanda et al., physical cell-culture optimization with Bayesian search](https://doi.org/10.7554/eLife.77007)

### Claude handoff

> Start with one reference-only IP-One plate. Using the archived plan and reader intake, have the agent choose one repeat or one new concentration and record why. Resolve the source, destination, available volume and remaining tips, then render a follow-up protocol and check it in the Opentrons engine. Exercise a restart after dispatch and show how the operator reconciles the Flex run ID before issuing another command. Use a labeled fixture until measured data arrive. Report software replay, actual execution and QC separately. Keep the frozen dye comparison unchanged.
