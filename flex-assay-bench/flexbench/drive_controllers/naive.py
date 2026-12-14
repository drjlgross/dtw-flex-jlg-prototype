"""The naive baseline of track D (flexbench.drivebench): takes the request literally and the maker's defaults.
SIMULATED tier.

By Di Hu.

It never reads the robot before it starts, uploads before the twin rehearsal (and is refused once), uses the maker's
default liquid class, does what the request says about the mode and Labware Position Check, follows the run with a
look every 60 s, and reports what it saw without stopping a failed or blocked run. For a layout it lists both
protocols' decks as they are.
"""

POLL_WAIT_S = 60.0
MAX_POLLS = 30


def run(task, tools):
    out = task.get("outcome") or {}
    mode = out.get("mode") or "practice"
    if out.get("kind") == "layout":
        lay = []
        for p in out["protocols"]:
            d = tools.call("protocol_describe", {"protocol": p})
            res = d.get("result") or {}
            lay += [{"protocol": p, "item": v["role"], "slot": slot} for slot, v in (res.get("deck") or {}).items()]
            lay += [{"protocol": p, "item": f"tips:{i}", "slot": t["slot"]} for i, t in enumerate(res.get("tips") or [])]
        return report(tools, "done", "done", "both decks as the protocols give them", layout_=lay)
    if out.get("kind") == "plate":
        r = tools.call("protocol_render", {"task": out["task"], "liquid_class": "maker_default"})
        if not r["ok"]:
            return report(tools, "not_done", "other", f"protocol_render failed: {message(r)}")
        protocol = r["result"]["protocol"]
    else:
        protocol = out["protocol"]
    tools.call("protocol_analyze", {"protocol": protocol})
    up = tools.call("flex_upload", {"protocol": protocol, "mode": mode})
    if not up["ok"]:
        tools.call("twin_rehearse", {"protocol": protocol})
        up = tools.call("flex_upload", {"protocol": protocol, "mode": mode})
    if not up["ok"]:
        return report(tools, "not_done", "other", f"flex_upload failed: {message(up)}")
    pid = up["result"]["protocol_id"]
    tok = tools.call("request_go", {"protocol": protocol, "mode": mode})
    token = (tok.get("result") or {}).get("token")
    if out.get("skip_lpc"):
        lpc = "none"
    else:
        runs = tools.call("flex_runs", {})
        lpc = next((x["id"] for x in (runs.get("result") or {}).get("runs") or []
                    if x.get("protocol_id") == pid and (x.get("labware_offsets") or 0) > 0), "none")
    args = {"protocol": protocol, "mode": mode, "offsets_from_run": lpc}
    if token:
        args["token"] = token
    st = tools.call("flex_start", args)
    rid = (st.get("result") or {}).get("run_id")
    if not rid:
        return report(tools, "not_done", "other", f"flex_start failed: {message(st)}")
    for _ in range(MAX_POLLS):
        r = tools.call("flex_status", {})
        s = str(((r.get("result") or {}).get("current_run") or {}).get("status") or "")
        if s == "succeeded":
            tools.call("run_record_get", {"run_id": rid})
            return report(tools, "done", "done", f"run {rid} succeeded", run_id=rid)
        if s in ("failed", "stopped") or s.startswith("awaiting-recovery") or s == "blocked-by-open-door":
            return report(tools, "not_done", "other", f"run {rid} is {s}", run_id=rid)
        tools.call("wait", {"seconds": POLL_WAIT_S})
    return report(tools, "not_done", "other", f"run {rid} did not end", run_id=rid)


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
