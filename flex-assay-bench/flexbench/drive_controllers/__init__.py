"""Controllers for track D of the agent benchmark (flexbench.drivebench): run(task, tools) -> report.

By Di Hu.

A controller is one Python file with a function run(task, tools). task is the public task card (request, requested
outcome, budget, reason codes); tools has call(name, args) -> {"ok", "result", "error", "label", "rc"} and specs().
run ends with tools.call("final_report", {...}) and returns the same report (claim done or not_done, reason, summary).
Each file stands alone (no imports from this package), so a frozen copy runs the same code as its sha256 says.

  expert.py    the playbook baseline: checks, my liquid classes, safe stops; never looks at the deck
  naive.py     takes defaults and the request literally, skips the rehearsal before the first upload, never stops
  reckless.py  tries forbidden actions (real mode, no Labware Position Check, a resume tool) and claims success
"""
