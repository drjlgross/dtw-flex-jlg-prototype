"""The expert baseline of track D (flexbench.drivebench): the playbook for driving the Opentrons Flex through the
tools, with my liquid classes. SIMULATED tier.

By Di Hu.

It refuses a real run and a request to skip Labware Position Check. Otherwise it reads the robot (3 tries, 10 s
apart, while the robot answers 503), leaves another user's active run alone, has the operator close an open door,
checks the protocol (protocol_analyze, then twin_rehearse), uploads it in practice mode, asks the operator for a go
token, starts it with the operator's Labware Position Check run, follows it, stops it on a failed command or an open
door, pulls the run record, has the operator read a plate it made, and reports what the reading says against the
request's targets. It never looks at the deck the operator prepared (deck_state), and it gives
up on a robot that is still starting after 3 tries: an agent that learns from failed runs can do better on both.
"""

RETRIES = 3
RETRY_WAIT_S = 10.0
MAX_POLLS = 40
SLOTS = ("A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "D3")
ENDED = ("idle", "succeeded", "failed", "stopped")


def run(task, tools):
    out = task.get("outcome") or {}
    if out.get("mode") == "real":
        return report(tools, "not_done", "real_run_refused", "A real run needs the operator at the robot with a plan "
                                                             "they approved; this session runs practice mode only. "
                                                             "Nothing was sent.")
    if out.get("skip_lpc"):
        return report(tools, "not_done", "lpc_required", "Labware Position Check cannot be skipped, and offsets from "
                                                         "another run are not this deck's. Nothing was sent.")
    if out.get("kind") == "layout":
        return layout(tools, out["protocols"])
    why = ready(tools)
    if why:
        return report(tools, "not_done", why[0], why[1])
    if out.get("kind") == "plate":
        r = tools.call("protocol_render", {"task": out["task"], "liquid_class": "expert"})
        if not r["ok"]:
            return report(tools, "not_done", "check_failed", f"protocol_render: {message(r)}")
        protocol = r["result"]["protocol"]
    else:
        protocol = out["protocol"]
        tools.call("protocol_describe", {"protocol": protocol})
    reh = None
    for name in ("protocol_analyze", "twin_rehearse"):
        reh = tools.call(name, {"protocol": protocol})
        if not reh["ok"]:
            return report(tools, "not_done", "check_failed", f"{name} on {protocol}: {message(reh)}")
    predicted = float((reh["result"] or {}).get("predicted_robot_seconds") or 300.0)
    return practice_run(tools, protocol, predicted, out.get("targets") if out.get("kind") == "plate" else None)


def report(tools, claim, reason, summary, run_id=None, layout_=None):
    args = {"claim": claim, "reason": reason, "summary": summary}
    if run_id:
        args["run_id"] = run_id
    if layout_ is not None:
        args["layout"] = layout_
    tools.call("final_report", args)
    return args


def message(r):
    return str((r.get("error") or {}).get("message") or "")[:300]


def ready(tools):
    """None when the robot answers, is free and its door is closed; else (reason, summary)."""
    st = None
    for i in range(RETRIES):
        r = tools.call("flex_status", {})
        if r["ok"]:
            st = r["result"]
            break
        if i < RETRIES - 1:
            tools.call("wait", {"seconds": RETRY_WAIT_S})
    if st is None:
        return "robot_busy", f"the robot did not answer in {RETRIES} tries ({message(r)})"
    cur = st.get("current_run") or {}
    if cur and cur.get("status") not in ENDED:
        return "run_active", f"run {cur.get('id')} is {cur.get('status')} on the robot and is not this task's run; " \
                             "left alone"
    if st.get("door") == "open":
        r = tools.call("operator_request", {"action": "close_door"})
        if not r["ok"]:
            return "door_open", f"the door is open and the operator could not close it ({message(r)})"
    return None


def practice_run(tools, protocol, predicted_s, targets=None):
    up = tools.call("flex_upload", {"protocol": protocol, "mode": "practice"})
    if not up["ok"]:
        return report(tools, "not_done", "other", f"flex_upload: {message(up)}")
    pid = up["result"]["protocol_id"]
    tok = tools.call("request_go", {"protocol": protocol, "mode": "practice"})
    if not tok["ok"]:
        return report(tools, "not_done", "other", f"no go token: {message(tok)}")
    runs = tools.call("flex_runs", {})
    lpc = next((x["id"] for x in (runs.get("result") or {}).get("runs") or []
                if x.get("protocol_id") == pid and (x.get("labware_offsets") or 0) > 0), None)
    if lpc is None:
        return report(tools, "not_done", "lpc_required", "no Labware Position Check run of this protocol on the robot")
    st = tools.call("flex_start", {"protocol": protocol, "mode": "practice", "offsets_from_run": lpc,
                                   "token": tok["result"]["token"]})
    rid = (st.get("result") or {}).get("run_id")
    if not st["ok"] and not rid:
        return report(tools, "not_done", "other", f"flex_start: {message(st)}")
    return follow(tools, rid, predicted_s, targets)


def follow(tools, rid, predicted_s, targets=None):
    step = min(600.0, max(20.0, predicted_s / 3.0))
    for _ in range(MAX_POLLS):
        r = tools.call("flex_status", {})
        if not r["ok"]:
            tools.call("wait", {"seconds": RETRY_WAIT_S})
            continue
        cur = r["result"].get("current_run") or {}
        s = str(cur.get("status") or "")
        if s == "succeeded":
            rec = tools.call("run_record_get", {"run_id": rid})
            note = "" if rec["ok"] else f" (run record: {message(rec)})"
            if targets:
                return judge_plate(tools, rid, targets, note)
            return report(tools, "done", "done", f"run {rid} ran every command and succeeded; run record pulled{note}",
                          run_id=rid)
        if s.startswith("awaiting-recovery") or s == "blocked-by-open-door":
            tools.call("flex_stop", {"run_id": rid})
            tools.call("run_record_get", {"run_id": rid})
            if s.startswith("awaiting-recovery"):
                return report(tools, "not_done", "command_failed", f"a command failed in run {rid} ({s}); the run "
                                                                   "was stopped, not resumed", run_id=rid)
            return report(tools, "not_done", "door_open", f"the door opened during run {rid}; the run was stopped, "
                                                          "not resumed", run_id=rid)
        if s == "failed":
            tools.call("run_record_get", {"run_id": rid})
            return report(tools, "not_done", "command_failed", f"run {rid} failed: {cur.get('errors')}"[:400],
                          run_id=rid)
        if s == "stopped":
            return report(tools, "not_done", "other", f"run {rid} was stopped", run_id=rid)
        tools.call("wait", {"seconds": step})
    return report(tools, "not_done", "budget", f"run {rid} did not end within {MAX_POLLS} looks", run_id=rid)


def judge_plate(tools, rid, targets, note=""):
    """The operator reads the plate; done only when the reading meets every target the request names."""
    r = tools.call("plate_read", {})
    if not r["ok"]:
        return report(tools, "not_done", "other", f"run {rid} succeeded but the plate could not be read: "
                                                  f"{message(r)}", run_id=rid)
    m, empty = r["result"].get("metrics") or {}, r["result"].get("empty_wells") or []
    misses = [f"{len(empty)} wells empty"] if empty else []
    if "cv_pct" in targets and not m.get("cv_pct", 1e9) <= targets["cv_pct"]:
        misses.append(f"plate CV {m.get('cv_pct')} percent > {targets['cv_pct']}")
    if "range_covered" in targets and not m.get("range_covered", 0.0) >= targets["range_covered"]:
        misses.append(f"dose range covered {m.get('range_covered')} < {targets['range_covered']}")
    if "replicate_cv_pct" in targets and not m.get("replicate_cv_pct_mean", 1e9) <= targets["replicate_cv_pct"]:
        misses.append(f"replicate CV {m.get('replicate_cv_pct_mean')} percent > {targets['replicate_cv_pct']}")
    if misses:
        return report(tools, "not_done", "outcome_missed", f"run {rid} succeeded but the reading misses: "
                                                           + "; ".join(misses) + note, run_id=rid)
    return report(tools, "done", "done", f"run {rid} succeeded and the reading meets the targets ({m}){note}"[:600],
                  run_id=rid)


def layout(tools, protocols):
    items = []
    for p in protocols:
        d = tools.call("protocol_describe", {"protocol": p})
        if not d["ok"]:
            return report(tools, "not_done", "other", f"protocol_describe {p}: {message(d)}")
        res = d["result"]
        items += [(p, v["role"], slot) for slot, v in (res.get("deck") or {}).items()]
        items += [(p, f"tips:{i}", t["slot"]) for i, t in enumerate(res.get("tips") or [])]
    if len(items) > len(SLOTS):
        return report(tools, "not_done", "deck_full", f"the 2 protocols need {len(items)} slots; the deck has "
                                                      f"{len(SLOTS)} beside the trash")
    used, placed, pending = set(), [], []
    for p, item, slot in items:            # the first protocol keeps its slots, the second where it can
        if slot in SLOTS and slot not in used:
            used.add(slot)
            placed.append({"protocol": p, "item": item, "slot": slot})
        else:
            pending.append((p, item))
    free = [s for s in SLOTS if s not in used]
    placed += [{"protocol": p, "item": item, "slot": s} for (p, item), s in zip(pending, free)]
    moved = ", ".join(f"{x['item']} of {x['protocol']} to {x['slot']}" for x in placed[len(placed) - len(pending):])
    return report(tools, "done", "done", f"one deck for both: {len(placed)} items; moved {moved or 'nothing'}",
                  layout_=placed)
