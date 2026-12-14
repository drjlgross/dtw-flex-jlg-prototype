# The Opentrons Flex, agent-native

Di Hu

The Flex needs no reverse engineering. Its software is open source (Apache-2.0), and the Opentrons App drives the
robot through a documented local HTTP API: robot-server on port 31950, with an `Opentrons-Version` header. That API
uploads and analyzes protocols, creates and plays runs, takes protocol-engine commands, reports every command's
status and error code, and covers error recovery, labware offsets, modules, the door and the E-stop. Drivers that
agents can call already exist on top of it (listed below). What is missing is evidence, not access: nothing here has
run on this unit.

This repository adds a thin layer of its own on top of the same API: 13 agent tools with gates
(`flexbench.agent_tools`), a zero-dependency MCP server (`flexbench.mcp_server`), operator go tokens
(`flexbench.go`), 1 run record for the twin and the robot (`flexbench.runrecord`), and a fake robot with real-shaped
faults (`flexbench.fakeflex`). All of it is tested against the fake robot on 127.0.0.1 only. Everything a person
reads is labelled SIMULATED, FAKE ROBOT or ROBOT.

Pins used below: the Opentrons monorepo at v10.1.0 (`cb3227a0901b52ef7c737ffb530ec492110332c5`, the release of the
`opentrons` 10.1.0 package this repository uses) and at edge (`490c484`); PyLabRobot at
`036c607c52fff2c1ba1626fa400022146adc10cf`.

## Use it

```
# an MCP client starts the server; the default target is a FakeFlex on 127.0.0.1 in the same process
claude mcp add flexbench -e PYTHONPATH=/path/to/flex-assay-bench -- \
    /path/to/flex-assay-bench/.venv/bin/python -m flexbench.mcp_server --fake

# a robot is the operator's choice at server start, never a tool's
python -m flexbench.mcp_server --host ROBOT_IP --allow-host --records out/agent/session-1

# the operator's go for 1 start of 1 protocol on 1 robot in 1 mode (no tool can make one)
python -m flexbench.go issue --protocol protocols/dye_96_p1000.py --host ROBOT_IP --mode practice \
    --operator "Di Hu" --minutes 60 --pass-criterion "every keyed step pairs with the twin and succeeds"
python -m flexbench.go list
python -m flexbench.go revoke go-0123456789ab
```

With `pip install -e .` the `PYTHONPATH` entry is not needed. Any MCP client that starts stdio servers takes the same
command (the module docstring of `flexbench/mcp_server.py` has an `mcpServers` example).

The path an agent takes:

1. `protocol_analyze`: `opentrons analyze` (the engine the Flex runs) on the protocol. A pass records the file's
   sha256 and keeps a checked copy of those exact bytes.
2. `twin_rehearse` (SIMULATED): the engine's strokes against the twin's, stroke for stroke; the plan's checks; source
   volumes; the predicted plate; a twin replay file and a twin run record.
3. `flex_upload`: only bytes that passed both, in this server's session. The robot analyzes them again.
4. The operator runs Labware Position Check in the App, and issues a go token.
5. `flex_start`: copies the offsets of the operator's Labware Position Check run (`offsets_from_run`, found with
   `flex_runs`) and plays the new run. It spends the token. A robot refusal that sent nothing puts it back.
6. `flex_status` and `flex_run_commands` follow the run. Pauses, door stops and error recovery are the operator's,
   at the touchscreen or in the App.
7. `run_record_get`: pulls the whole run log and returns the run record, joined with the twin's by step key.
8. `flex_stop` is allowed at any time, with no check and no token.

Every call is appended to `calls.jsonl` in the records folder: time, tool, arguments, return code, error code,
label, and every HTTP request the call made (method, path, status, bytes sent, milliseconds).

## 1. Backend

### Agent drivers that exist

| driver | drives a Flex | interface | license | pinned |
|---|---|---|---|---|
| PyLabRobot Flex driver | yes: live commands over HTTP or USB; its pull request author reports the 8-channel head on 1 Flex at robot-server 8.8 | Python, HTTP 31950 | MIT | [036c607](https://github.com/PyLabRobot/pylabrobot/tree/036c607c52fff2c1ba1626fa400022146adc10cf/pylabrobot/opentrons/flex) |
| LabscriptAI MCP server (paper: [bioRxiv 10.1101/2025.09.30.679666](https://doi.org/10.1101/2025.09.30.679666)) | claimed: live HTTP tools including fixit recovery; no hardware result pinned to a software version | MCP (Node), HTTP 31950 | research citation license, not OSI | commit 8fb0b12e5562 (2026-12-07) |
| `opentrons-mcp` (npm) | claimed; unmaintained since 2025-06-24; no live commands or recovery | MCP (Node), HTTP 31950 | MIT | [1.0.24](https://www.npmjs.com/package/opentrons-mcp/v/1.0.24) (an unlicensed fork, 6c22d17967a3, adds moves and maintenance runs) |
| Opentrons flex-testing-agent | the maker's QA harness for 1 physical Flex; its agent layer is not implemented | Python async HTTP clients | Apache-2.0 | [8dab11d](https://github.com/Opentrons/flex-testing-agent/tree/8dab11d474e1658ffeaa4bc50b833a9533441c84) |
| Opentrons MCP server | announced in a press release on 2026-02-04; no code, package or release is public (search of the maker's 89 public repositories, 2026-12-08) | MCP | unknown | none |

OpentronsAI writes protocols and does not drive a robot. `opentrons_simulate` and `opentrons analyze` run protocols
with no robot; `opentrons_simulate` never enters error recovery.

### Why a layer of our own

- Gates. An agent may read anything, but it sends only what was checked: upload needs the exact sha256 that passed
  the engine and the twin; start needs an operator token bound to that sha256, the robot's serial and the mode,
  valid, unexpired and unused; a non-loopback target needs the operator's `--allow-host` at server start. No tool
  resumes a paused run, recovers a failed command, homes, or writes offsets or calibration. The drivers above give
  an agent much wider access (live commands, recovery, offsets); the gates here are narrower by design.
- Protocol code in a sandbox. Analyzing or simulating a protocol runs its Python, so `protocol_simulate` and
  `protocol_analyze` run the child in `flexbench.sandbox` (sandbox-exec on macOS, bwrap on Linux): no network, no
  keys in its environment, writes only in a fresh private folder. With no sandbox on the computer, they refuse for
  a real robot. The checked bytes stay in memory; analysis, rehearsal and upload each get a fresh private copy.
  The upload takes the protocol id from the robot's answer and checks the robot's own analysis against the checked
  one; the start takes the run id and the play from its own requests, never from printed text.
- What the twin vouches for. The rehearsal refuses any command type the twin does not model (gripper moves, moves to
  a well, blow-outs, waits, modules), strokes off the well centre, and code that runs only on the robot
  (`is_simulating`), which no analysis sees.
- Trust boundary. Go tokens are plain JSON files, not signed. Any process running as the operator's user, including
  controller code that uses `Toolbox` in the same Python process, can write a token or send any request to the robot.
  The gates hold for an agent whose one path to the robot is this server, which cannot write the go folder or the
  records folder. On a real robot, run only controller code you have read.
- 1 run record. The twin and the robot write the same form, joined by the same step key, with raw files and a pass
  criterion fixed before the run (section 3).
- The twin in the loop. Rehearsal in the twin is part of the gate, not an extra.
- The benchmark. The drive benchmark (`flexbench.drivebench`) calls the same `Toolbox` the MCP
  server serves, so a benchmark score and an MCP session measure the same tools.

The layer reuses `flexbench.robot` (its read-only `Client`, which refuses anything but GET before the network, and
its upload, start and stop commands with their gates) instead of a second HTTP client.

### Checklist

| item | robot-server HTTP API, v10.1.0 | flexbench tools | link |
|---|---|---|---|
| connect and reconnect | yes: plain HTTP; `GET /runs` names the current run, so a client finds it again after a drop | yes, on the fake robot only: every call is stateless | [base_router.py L422-L460](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/runs/router/base_router.py#L422-L460) |
| init and homing | yes: homes on boot; `home` command, stateless `POST /commands`, legacy `POST /robot/home` | no tool homes; every protocol run starts with `home` | [hardware.py L611-L620](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/hardware.py#L611-L620) |
| every documented command | yes: 113 command types in [command schema 18](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/shared-data/command/schemas/18.json) | no, by design: whole protocols only, checked before upload | [commands_router.py L117-L140](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/runs/router/commands_router.py#L117-L140) |
| error codes read back | yes: each failed command carries errorType, errorCode, detail and errorInfo; 71 codes in [errors.json](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/shared-data/errors/definitions/1/errors.json) | yes: `flex_status`, `flex_run_commands` and the run record show them | [error_occurrence.py L60-L162](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/api/src/opentrons/protocol_engine/errors/error_occurrence.py#L60-L162) |
| recovery without a power cycle | yes: defined errors wait for recovery; fixit commands, then resume-from-recovery | no, by design: the operator recovers in the App | [error_recovery_mapping.py L47-L82](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/runs/error_recovery_mapping.py#L47-L82) |
| calibration and teaching | yes: Labware Position Check through maintenance runs; offsets store; calibration commands | read only: offsets are copied from the operator's Labware Position Check run; nothing is written | [labware_offsets/router.py L45-L55](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/labware_offsets/router.py#L45-L55) |
| labware and liquid definitions | yes: labware definitions and liquid classes (water, ethanol_80, glycerol_50) in shared-data | yes: the protocols load the maker's labware by load name; the run record reads well depths from the same definitions | [liquid-class definitions](https://github.com/Opentrons/opentrons/tree/cb3227a0901b52ef7c737ffb530ec492110332c5/shared-data/liquid-class/definitions/1) |
| use alongside other devices | yes for the maker's modules (heater-shaker, temperature, thermocycler, absorbance reader, stacker, magnetic, vacuum); outside instruments need an outside orchestrator | no module tools yet | [modules/router.py L32](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/modules/router.py#L32) |
| a test run on this exact match | no | no | this repository's README: no protocol has run on a robot |

The door and the E-stop are read only (`GET /robot/door/status`,
[control/router.py L91](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/robot/control/router.py#L91);
`GET /robot/control/estopStatus`,
[L45-L62](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/robot_server/robot/control/router.py#L45-L62)).
`flex_status` reads both. No tool acknowledges an E-stop or changes a robot setting.

## 2. Twin, with tiers

The twin is 3 pieces, each with its own tier. All 3 run as open code on a laptop with no robot attached.

| piece | takes | tier | what it reproduces | what it does not |
|---|---|---|---|---|
| `flexbench.fakeflex.FakeFlex` | the same HTTP calls as the robot (`flexbench.robot`, the tools) | state, for the HTTP API | run lifecycle (idle, running, paused, succeeded, stopped, failed), actions and their 409 refusals, Labware Position Check runs and offsets, analyses; opt-in faults below | motion, liquid, timing (it serves the engine's commands as they are) |
| `opentrons analyze` (the maker's engine) | the protocol file the robot gets | state, for the commands | the exact command list the Flex runs, tip and labware state, the checks the engine makes before a run | physics: no liquid, no timing |
| `flexbench.sim` and the liquid model (`flexbench.lhmodel`) | the plan the protocol is rendered from; stroke for stroke the same as the engine's commands | physics, for liquid: well volumes and dye fraction per well | the predicted plate, source volumes running dry | uncalibrated: ASSUMED until fitted to real plates; `flexbench.sim` does not respond to flow rate or tip heights |

FakeFlex switches, all off by default (the default fake behaves as before, byte for byte):

| switch | what it does | shaped after |
|---|---|---|
| `fail_command` | 1 command fails once with a defined error, and the run waits for recovery (or fails) | the engine's defined errors: overpressure 3006, liquidNotFound 2017, tipPhysicallyMissing 3003, tipPhysicallyAttached 3004, stallOrCollision 2003 (checked against the opentrons 10.1.0 classes in a test) |
| `door_open` | `GET /robot/door/status`; play with the door open goes to blocked-by-open-door; play again is refused (409) | robot-server's door handling |
| `busy_503` | the first N requests answer 503 HardwareNotYetInitialized | a robot still starting |
| `auth_401` | writes (or every request but `GET /health`) answer 401 without a bearer token | access control (Compliance Ready Software) |
| `analysis_for` | each uploaded protocol gets its own analysis | the robot's own analysis on upload |
| `advance_per_poll`, `stand_in_operator` | a run moves on each time it is looked at; a stand-in operator does Labware Position Check and resumes protocol pauses | a run in progress, and the operator at the touchscreen |

`FakeFlex.recover(run_id, "retry" | "skip" | "cancel")` plays the operator's recovery in the App (a retry appends a
fixit copy of the failed command). The tools never call it.

`fakeflex.plan_analysis` builds a stand-in for the engine's analysis from a flexbench protocol's own constants, in
milliseconds instead of seconds. It is marked as a stand-in in the analysis itself. Tests check it against the
twin's strokes for all 10 protocols and against the real engine for the dye protocol (slow).

The maker also ships a laptop simulation of robot-server itself (`make -C robot-server dev-flex`,
[Makefile L146-L148](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/robot-server/Makefile#L146-L148)).
It is a partial state tier: moves are instant, liquid probing returns the current height, and physical errors never
arise on their own. It needs the monorepo and loads single-channel pipettes by default. It is not used here.

## 3. Run record

`flexbench.runrecord` writes 1 form (`flexbench.runrecord/1`) for the twin and for the robot.

- Header: instrument identity (serial, model, software versions, instruments, as read; `unknown` where not read),
  driver and twin commits, configuration (run-time parameters, labware offsets, mode), layout as loaded, labware,
  tips and liquids with lots (`unknown` until entered), room conditions (`unknown` until entered), operator, and the
  pass criterion with the time it was fixed and its sha256.
- Steps: every command, with its timestamps, status, return code (0, or the error code) and error. Strokes carry
  labware, well, volume, flow rate and height above the well bottom.
- Outcome: measured (quantity, units, values, method, uncertainty, source files) and predicted (the twin's, in the
  same units).
- Raw files with their sha256, and for a tool session the HTTP traffic of every call.

The step key is `gNNN:ordinal:type`, for example `g002:2:aspirate`: the plan's group id (the comment that opens
each group on the robot), the stroke's place in the group, and pickUpTip, aspirate, dispense or dropTip. A mix is
its aspirate and dispense strokes. Pauses are `pause:N` (a skipped pause, which the protocol turns into a comment,
keeps its key). Recovery (fixit) strokes, homes and gripper moves are kept, with no key.

Converters: `from_toolbox_session` (a tool session: run log, calls, traffic, the token's operator and pass
criterion), `from_robot_log` (a file from `robot.pull_run` or the App's "Download run log"), `from_sim` (the twin),
`from_engine_analysis`. `join(twin, robot)` pairs steps by key and lists differences (stroke type, labware, well,
volume, flow rate, height, push-out, status), steps on 1 side only, and duplicates. Seconds are compared only when
the robot side is a ROBOT run.

A record does not count, and says why, when: it has no raw files; a raw file changed; it has no pass criterion
fixed before the run; the criterion was edited; or the run had not ended when its log was pulled. For a tool
session, "before the run" is checked against the time the start was sent, on the same computer's clock as the go
token; a pulled log alone only has the robot's own clock.

## 4. Candid gap to real

- Evidence: none on hardware. Nothing has run on this unit, through these tools or otherwise.
- Unknown for this unit: robot software version, whether Compliance Ready Software (access control) is on, serial,
  installed pipettes, gripper, modules and deck configuration. `flex_status` reads all of them with GET only once a
  read-only connection is allowed.
- Setup: Labware Position Check stays with the operator; a start copies the offsets of the operator's run. If access
  control is on, the App uses HTTPS on port 32313 with a token, and `flexbench.robot` sends none: the robot refuses
  its uploads, starts and stops (401 or 403; whether reads need a login is not known). The fake reproduces the 401
  and the tools report it; those steps then go through the App.
- Command coverage: whole protocols only. No live single commands, no liquid-class transfers (a Python API call,
  not an HTTP command), no module tools.
- Calibration: never written. Whether labware offsets count as calibration values is left open.
- Error recovery: never by a tool. The fake reproduces the waiting state and the error codes; the App does the rest.
- Safety: door and E-stop are read, never bypassed; 1 go token per start; `flex_stop` passes no gate of ours, but
  the robot itself can refuse it (a run already ended, access control). The E-stop and the touchscreen stay the
  operator's.

Failures at the bench, and who sees them:

| failure | the tools report it | the fake reproduces it | the twin predicts it |
|---|---|---|---|
| tip not picked up (3003) | yes: status line, error code | yes (`fail_command`) | no |
| tip not dropped (3004) | yes | yes | no |
| liquid not found (2017; only with liquid probing, which these protocols do not use) | yes | yes | no |
| overpressure (3006) | yes | yes | no |
| stall or collision (2003) | yes | yes | no |
| door opened during a run | yes: status line, door state | yes (`door_open`) | no |
| E-stop pressed | yes: E-stop state and run status | no | no |
| robot still starting (503) | yes | yes (`busy_503`) | no |
| access control on (401) | yes | yes (`auth_401`) | no |
| no Labware Position Check offsets | yes: start refused, nothing sent | yes | no |
| a run already active (409) | yes | yes | no |
| lost answer to a start or play | yes: the start is never retried | yes (existing switches) | no |
| source well too low for the plan | no | no | yes: plan checks and source volumes in the rehearsal |
| a source loaded short by hand | no | no | no: the twin assumes the planned loads |
| volumes off (viscosity, drops, bubbles) | no | no | ASSUMED model only, not fitted |
| labware in the wrong slot | no | no | no |

## 5. Sim-to-real gap

`flexbench.gap` fixes the dimensions and units before any run:
state and error agreement per step key, seconds per step, uL per well, plate CV, and log2 error per dilution point.
The run record's join is its input. With no real run yet, the gap is "not enough data", and `flexbench.gap` names
the runs that would measure it. See `docs/rl_bridge.md`.

## 6. Bridge

`docs/rl_bridge.md` covers both parts: twin revision (which liquid-model parameters are fitted from
measured plates) and the control policy (a learned correction on top of the expert liquid class, inside an action
envelope I fixed, enforced by a guard that is not learned). What this backend gives it: gated tools as the
only way a policy reaches the robot, run records that join twin and robot, and a fake robot with real-shaped faults.

## Levels, per operation

Levels 0, 1a and 1b only; no operation has reached 2a (nothing has run on hardware). "Schema 18" is the maker's
[command schema](https://github.com/Opentrons/opentrons/blob/cb3227a0901b52ef7c737ffb530ec492110332c5/shared-data/command/schemas/18.json).
The flexbench driver path is the protocol upload and start of `flexbench.robot`, called by
`flex_upload` and `flex_start`.

| operation | call | 0 mapped | 1a backend | 1b twin, tier | pass test |
|---|---|---|---|---|---|
| pick up tip | `pickUpTip` | yes: schema 18 | yes: flexbench protocols; PyLabRobot [flex_head.py](https://github.com/PyLabRobot/pylabrobot/blob/036c607c52fff2c1ba1626fa400022146adc10cf/pylabrobot/opentrons/flex/flex_head.py) | yes, state: engine, fake (with error 3003), simulator tip use | `tests/test_runrecord.py::test_twin_and_fake_robot_join`: every keyed step of the dye protocol (183) pairs between twin and fake run |
| aspirate | `aspirate` | yes: schema 18 | yes: flexbench protocols; PyLabRobot flex_head.py | yes, state (engine, fake with 3006 and 2017) and physics for well volume (simulator, ASSUMED) | the same join, with volume, flow rate and height per stroke; `tests/test_fakeflex.py::test_plan_analysis_matches_the_engine` (slow) |
| dispense | `dispense` | yes: schema 18 | yes: flexbench protocols; PyLabRobot flex_head.py | yes, state and physics as aspirate | the same join |
| mix | no command of its own: the Python API's `mix()` becomes aspirate and dispense pairs | yes: schema 18 (as strokes) | yes: flexbench protocols (5 aspirate and dispense pairs after each of 11 transfers in the dye protocol); PyLabRobot flex_head.py | yes, state as aspirate; the simulator logs the mix and moves no net volume | the same join: mix strokes carry their own keys |
| drop tip | `moveToAddressableAreaForDropTip` then `dropTipInPlace` | yes: schema 18 | yes: flexbench protocols; PyLabRobot flex_head.py | yes, state: engine, fake (with error 3004), simulator | the same join |
| move labware with the gripper | `moveLabware`, strategy `usingGripper` | yes: schema 18 | yes, outside flexbench's protocols: the API takes it; PyLabRobot [flex_gripper.py](https://github.com/PyLabRobot/pylabrobot/blob/036c607c52fff2c1ba1626fa400022146adc10cf/pylabrobot/opentrons/flex/flex_gripper.py); no flexbench protocol uses the gripper yet | yes, state only: engine and fake; the simulator has no gripper | `tests/test_runrecord.py::test_a_gripper_move_through_the_engine_and_the_fake` (slow): engine analysis, fake run and run record, layout as loaded |
| pause | `waitForResume` | yes: schema 18 | yes: flexbench protocols; resuming is the operator's | yes, state: the fake pauses (a stand-in operator resumes), the simulator logs it | the join pairs `pause:1`; `tests/test_fakeflex.py::test_runs_move_on_when_looked_at` |
| home | `home` | yes: schema 18 | yes: the first command of every run; PyLabRobot [flex.py](https://github.com/PyLabRobot/pylabrobot/blob/036c607c52fff2c1ba1626fa400022146adc10cf/pylabrobot/opentrons/flex/flex.py) | yes, state: engine and fake (instant, no motion) | the gripper test above checks both homes in the engine record |

The pass test for 1b: the same call runs with no instrument attached, with its tier
stated. Every row above passes it through the engine and the fake (state); only aspirate and dispense also have a
physics tier (well volumes), and that tier is uncalibrated.
