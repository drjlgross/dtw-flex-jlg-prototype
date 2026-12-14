"""Deck layout search: the slot for each labware and tip rack that saves robot time, for one protocol or a mix.

SIMULATED. The robot time here comes from a move-time model, not from a robot:
- the pipette's stops are the commands the maker's engine runs for the protocol file (tip pickup, aspirate,
  dispense, the aspirate and dispense cycles of a mix, drop in the trash), rebuilt from the file's own OPS,
  LABWARE and TIPRACKS in the order its run() issues them. check_with_engine() runs opentrons analyze on a
  slot-swapped copy of the file and compares every engine position with the model's;
- each move follows the engine's arc rule (opentrons/motion_planning/waypoints.py): straight within one well;
  5 mm over the labware top between wells of one labware; 10 mm over the tallest labware on the deck between
  labware and to the trash; up, across, down. Critical points and trash drop spots are the engine's
  (nozzle A1 on plates and tip racks, the centre of the 8 nozzles on the reservoir and over the trash, drops
  alternating right and left);
- each straight segment has a trapezoidal speed profile with the maker's default speeds, accelerations and
  start speeds for the 8-channel gantry load (defaults_ot3.py), segment by segment from rest. The profile
  shape is an estimate: the maker's motion planner (opentrons_hardware) is not installed here;
- the plunger runs at the protocol's flow rates (acceleration left out), the tip press and the eject at the
  pipette definition's speeds.
Only the segments across the deck depend on the layout, so the difference between 2 layouts is exact within the
model; the total is commanded motion only (no setup, pauses, operator steps or controller latency).

Constraints, always: the trash stays where the protocol puts it; only the 12 deck slots (the staging slots A4 to
D4 are gripper only, areaType stagingSlot); every point a role uses stays inside the verified travel limits (the
gantry homes to its largest X and Y, so the home position bounds X and Y from above; lower limits are not
published); a mix gets one shared layout. Optional: `fixed` {role: slot}, `exclude` [slots].

search(protocols, constraints, seed) returns the current and the best layout per protocol and for the mix, with
seconds. export_layout(path) writes twin/data/layout.json for the twin page.
"""
from __future__ import annotations

import ast
import json
import math
import pathlib
import random
import tempfile

import numpy as np

from . import geometry as G

DEFAULT_MIX = ("ip1_96_p1000", "camp_gs_96_p1000", "camp_gi_96_p1000", "barr_96_p1000_day2")
SCHEMA = "flexbench.layout/1"
LABEL = ("SIMULATED: robot time from a move-time model (maker motion defaults, engine arc rules); no layout here "
         "has run on a robot.")
DECK_SLOTS = tuple(f"{r}{c}" for r in "ABCD" for c in (1, 2, 3))
RESTARTS = 48
_WANT = ("PIPETTE", "LOW_VOLUME_PIPETTE", "TRASH", "LABWARE", "TIPRACKS", "FLOW", "requirements", "OPS")


# ---------------------------------------------------------------- the protocol file
def protocol_path(p) -> pathlib.Path:
    p = pathlib.Path(p)
    return p if p.suffix == ".py" else G.PROTOCOLS / f"{p.name}.py"


def read_protocol(p) -> dict:
    """A rendered flexbench protocol's constants, read as literals (the file is not run)."""
    path = protocol_path(p)
    c = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in _WANT:
            v = node.value
            if node.targets[0].id == "OPS" and isinstance(v, ast.Call) and v.args and isinstance(v.args[0], ast.Constant):
                c["OPS"] = json.loads(v.args[0].value)
            else:
                c[node.targets[0].id] = ast.literal_eval(v)
    missing = [k for k in _WANT if k not in c]
    if missing:
        raise ValueError(f"{path.name}: no {', '.join(missing)}: not a flexbench protocol")
    roles, layout, racks = {}, {}, {}
    for role, (ln, slot, label) in c["LABWARE"].items():
        roles[role] = {"load_name": ln, "kind": "labware", "label": label}
        layout[role] = slot
    for fam, ln, slot in c["TIPRACKS"]:
        racks.setdefault(fam, []).append(f"{fam}#{len(racks.get(fam, [])) + 1}")
        role = racks[fam][-1]
        roles[role] = {"load_name": ln, "kind": "tiprack", "label": f"tips {fam}"}
        layout[role] = slot
    return {"name": path.stem, "path": path, "api": c["requirements"]["apiLevel"], "pipette": c["PIPETTE"],
            "low_volume": bool(c["LOW_VOLUME_PIPETTE"]), "trash": c["TRASH"], "roles": roles, "layout": layout,
            "racks": racks, "flow": c["FLOW"], "ops": c["OPS"], "labware_raw": c["LABWARE"], "tipracks_raw": c["TIPRACKS"]}


# ---------------------------------------------------------------- the move-time model
class Motion:
    """Segment times from the maker's motion defaults (ledger rows motion.*), trapezoidal profile (estimated)."""

    def __init__(self, v: dict):
        self.speed = float(v["motion.speed"])
        self.vmax = np.array([v["motion.vmax.x"], v["motion.vmax.y"], v["motion.vmax.z"]], float)
        self.acc = np.array([v["motion.acc.x"], v["motion.acc.y"], v["motion.acc.z"]], float)
        self.disc = np.array([v["motion.disc.x"], v["motion.disc.y"], v["motion.disc.z"]], float)
        self.p = (float(v["motion.vmax.p"]), float(v["motion.acc.p"]), float(v["motion.disc.p"]))

    @staticmethod
    def trapezoid(length, v, a, v0):
        """Seconds to cover `length` from start speed v0, accelerating at a up to v, ending at v0 again."""
        length, v, a, v0 = (np.asarray(x, float) for x in (length, v, a, v0))
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            a = np.minimum(a, 1e12)
            v0 = np.minimum(v0, v)
            d_acc = (v * v - v0 * v0) / (2 * a)
            full = 2 * d_acc <= length
            t_full = 2 * (v - v0) / a + (length - 2 * d_acc) / v
            t_tri = 2 * (np.sqrt(v0 * v0 + a * length) - v0) / a
            return np.where(length > 1e-9, np.where(full, t_full, t_tri), 0.0)

    def segment(self, dx, dy, dz, speed=None):
        """Seconds for one straight move of the gantry and mount (arrays allowed for dx and dy)."""
        d = np.stack(np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float), np.asarray(dz, float)), -1)
        length = np.sqrt((d * d).sum(-1))
        u = np.abs(d) / np.where(length > 0, length, 1.0)[..., None]
        with np.errstate(divide="ignore"):
            inv = np.where(u > 1e-12, 1.0 / np.where(u > 1e-12, u, 1.0), np.inf)
        v = np.minimum(self.speed if speed is None else float(speed), (self.vmax * inv).min(-1))
        a = (self.acc * inv).min(-1)
        v0 = (self.disc * inv).min(-1)
        t = self.trapezoid(length, v, a, v0)
        return float(t) if np.ndim(t) == 0 else t

    def plunger(self, mm, speed=None):
        vmax, acc, disc = self.p
        v = vmax if speed is None else min(float(speed), vmax)
        return float(self.trapezoid(abs(mm), v, acc, disc))


class _Deck:
    """Ledger values the model needs for one protocol."""

    def __init__(self, proto: dict):
        v = G.values()
        self.v = v
        engine, _chan, _ver = G.pipette_model(proto["pipette"])
        pk = "pip." + engine.split("_")[0]
        model = pk.split(".")[1]
        self.half_span = v[f"{pk}.span"] / 2
        self.press_mm, self.press_speed = v[f"{pk}.press_mm"], v[f"{pk}.press_speed"]
        self.eject_mm = v[f"{pk}.plunger_drop"] - v[f"{pk}.plunger_bottom"]
        self.eject_speed = v[f"{pk}.eject_speed"]
        self.home = (v["home.left.x"], v["home.left.y"], v["home.left.z"])
        liquid = G.ledger()["pipettes"][proto["pipette"]]["files"][2]
        tips = G._json(liquid)["supportedTips"]
        self.push_default = {fam: float(tips[fam]["defaultPushOutVolume"]) for fam in tips}
        self.lw, self.height, self.quirk, self.eff = {}, {}, {}, {}
        for role, r in proto["roles"].items():
            d = G.labware_def(r["load_name"], G.labware_version(r["load_name"], proto["api"]))
            self.lw[role] = d["wells"]
            self.height[role] = float(d["dimensions"]["zDimension"])
            self.quirk[role] = "centerMultichannelOnWells" in (d["parameters"].get("quirks") or [])
            if r["kind"] == "tiprack":
                self.eff[role] = v[f"lw.{r['load_name']}.effective.{model}"]
        self.obstacle = max(list(self.height.values()) + [v["trash.adapter_z"]])
        self.arc_general, self.arc_labware = v["motion.arc_general"], v["motion.arc_in_labware"]
        self.spots = [(v["trash.spot_right_x"], v["trash.center_y"]), (v["trash.spot_left_x"], v["trash.center_y"])]
        self.trash_z = v["trash.area_z"]


def walk(proto: dict):
    """The protocol's motion in the model. Returns (records, stops):
    records: ("t", seconds, bucket) for layout-free time, or ("xy", key_a, (x, y), key_b, (x, y)) for one move
             across the deck of nozzle A1, a key being a role (x, y from that role's slot corner) or "@" (deck XY);
    stops:   (command type, role or "@trash", well, (x, y, z) critical point from the slot corner or absolute)."""
    D = _Deck(proto)
    M = Motion(D.v)
    recs, stops = [], []
    st = {"key": "@", "off": D.home[:2], "z": D.home[2], "loc": None, "tip": 0.0, "fam": None, "ready": True,
          "extra": 0.0, "asp_flow": 1.0, "drops": 0}

    def t(sec, bucket):
        if sec:
            recs.append(("t", float(sec), bucket))

    def move(key, off, z, loc):
        prev = st["loc"]
        if loc != "@trash" and isinstance(prev, tuple) and prev[0] == loc[0]:
            kind = "direct" if prev[1] == loc[1] else "labware"
        else:
            kind = "general"
        if kind == "direct":
            t(M.segment(off[0] - st["off"][0], off[1] - st["off"][1], z - st["z"]), "z")
        else:
            low = D.height[loc[0]] if kind == "labware" else D.obstacle
            margin = D.arc_labware if kind == "labware" else D.arc_general
            travel = max(min(D.home[2] - st["tip"], max(low + margin, z)), st["z"])
            t(M.segment(0, 0, travel - st["z"]), "z")
            recs.append(("xy", st["key"], tuple(st["off"]), key, tuple(off)))
            t(M.segment(0, 0, travel - z), "z")
        st.update(key=key, off=tuple(off), z=z, loc=loc)

    def well_point(role, well, h=None):
        w = D.lw[role][well]
        z = w["z"] + (w["depth"] if h is None else h)
        cp = (w["x"], w["y"], z)
        noz = (w["x"], w["y"] + (D.half_span if D.quirk[role] else 0.0))
        return cp, noz

    def aspirate(loc, h, vol, fl):
        role, well = loc["lw"], loc["well"]
        cp, noz = well_point(role, well, h)
        if not st["ready"]:
            top, _ = well_point(role, well)
            move(role, noz, top[2], (role, well))
            t(st["extra"] / fl["aspirate"], "plunger")       # plunger up to bottom at the aspirate rate
            st.update(extra=0.0, ready=True)
        move(role, noz, cp[2], (role, well))
        stops.append(("aspirate", role, well, cp))
        t(vol / fl["aspirate"], "plunger")
        st["asp_flow"] = fl["aspirate"]

    def dispense(loc, h, vol, fl, push_out):
        role, well = loc["lw"], loc["well"]
        cp, noz = well_point(role, well, h)
        move(role, noz, cp[2], (role, well))
        stops.append(("dispense", role, well, cp))
        p = float(push_out) if push_out is not None else D.push_default.get(st["fam"], 0.0)
        t((vol + p) / fl["dispense"], "plunger")
        st.update(extra=p, ready=(push_out == 0) if push_out is not None else False)

    def mix(loc, h, reps, vol, fl):
        aspirate(loc, h, vol, fl)
        for _ in range(int(reps) - 1):
            dispense(loc, h, vol, fl, 0)
            aspirate(loc, h, vol, fl)
        dispense(loc, h, vol, fl, None)

    used = {}
    for op in proto["ops"]:
        if op["op"] != "group":
            continue                                    # pauses: no motion; operator time is not counted
        fam = op["tips"]
        n = used.get(fam, 0)
        used[fam] = n + 1
        rack = proto["racks"][fam][n // 12]
        well = f"A{n % 12 + 1}"
        cp, noz = well_point(rack, well)
        move(rack, noz, cp[2], (rack, well))
        stops.append(("pickUpTip", rack, well, cp))
        t(2 * M.segment(0, 0, D.press_mm, speed=D.press_speed), "tips")
        st.update(tip=D.eff[rack], fam=fam, z=cp[2] - D.eff[rack], ready=True, extra=0.0)
        fl = None
        for tr in op["transfers"]:
            fl = proto["flow"][tr["flow"] or fam]
            if tr["mix_before"]:
                mix(tr["src"], tr["asp_z"], tr["mix_before"][0], tr["mix_before"][1], fl)
            aspirate(tr["src"], tr["asp_z"], tr["vol"], fl)
            dispense(tr["dst"], tr["disp_z"], tr["vol"], fl, tr["push_out"])
            if tr["mix_after"]:
                mix(tr["dst"], tr["asp_z"], tr["mix_after"][0], tr["mix_after"][1], fl)
        sx, sy = D.spots[st["drops"] % 2]
        st["drops"] += 1
        move("@", (sx, sy + D.half_span), D.trash_z, "@trash")
        stops.append(("moveToAddressableAreaForDropTip", "@trash", None, (sx, sy, D.trash_z)))
        t(st["extra"] / st["asp_flow"], "plunger")
        t(M.plunger(D.eject_mm, D.eject_speed) + M.plunger(D.eject_mm), "tips")
        st.update(z=st["z"] + st["tip"], tip=0.0, extra=0.0, fam=None, loc="@trash")
    return recs, stops


# ---------------------------------------------------------------- times of a layout
def _abs(key, off, layout, corner):
    if key == "@":
        return off
    cx, cy = corner[layout[key]]
    return off[0] + cx, off[1] + cy


def robot_time(proto, layout: dict | None = None, _walked=None) -> dict:
    """Seconds of commanded motion for one protocol in one layout {role: slot} (default: its own). SIMULATED."""
    proto = proto if isinstance(proto, dict) else read_protocol(proto)
    layout = dict(proto["layout"], **(layout or {}))
    recs, _ = _walked or walk(proto)
    M = Motion(G.values())
    corner = _corner_map()
    out = {"xy": 0.0, "z": 0.0, "plunger": 0.0, "tips": 0.0}
    for r in recs:
        if r[0] == "t":
            out[r[2]] += r[1]
        else:
            ax, ay = _abs(r[1], r[2], layout, corner)
            bx, by = _abs(r[3], r[4], layout, corner)
            out["xy"] += M.segment(bx - ax, by - ay, 0.0)
    out = {k: round(v, 3) for k, v in out.items()}
    out["total"] = round(sum(out.values()), 3)
    return out


def _corner_map():
    v = G.values()
    return {s: (v[f"slot.{s}.x"], v[f"slot.{s}.y"]) for s in DECK_SLOTS}



# ---------------------------------------------------------------- constraints
def _reach_ok(points, slot, corner) -> bool:
    """Every nozzle A1 point of a role inside the verified travel limits (home X and Y are the maxima)."""
    v = G.values()
    hx, hy = v["home.left.x"], v["home.left.y"]
    cx, cy = corner[slot]
    return all(x + cx <= hx + 1e-6 and y + cy <= hy + 1e-6 for x, y in points)


def candidate_slots(protos: list[dict], constraints: dict | None = None) -> list[str]:
    """Deck slots open to labware: areaType 'slot' in the deck file, minus the trash slot and any excluded."""
    deck = G._json(G.DECK_FILE)
    areas = {a["id"]: a for a in deck["locations"]["addressableAreas"]}
    trash = {p["trash"] for p in protos}
    excl = set((constraints or {}).get("exclude", ()))
    return [s for s in DECK_SLOTS if areas[s]["areaType"] == "slot" and s not in trash and s not in excl]


# ---------------------------------------------------------------- search
class _Problem:
    """Sum over protocols of XY move times as a quadratic assignment over (role, slot)."""

    def __init__(self, protos: list[dict], slots: list[str], constraints: dict | None, anchor: dict):
        self.protos, self.slots = protos, slots
        roles = []
        for p in protos:
            roles += [r for r in p["roles"] if r not in roles]
        self.roles = roles
        R, S = len(roles), len(slots)
        ri = {r: i for i, r in enumerate(roles)}
        corner = _corner_map()
        cx = np.array([corner[s][0] for s in slots])
        cy = np.array([corner[s][1] for s in slots])
        M = Motion(G.values())
        self.L = np.zeros((R, S))
        self.Q = np.zeros((R, S, R, S))
        self.const = 0.0
        self.walked = {}
        nozzles = {}
        for p in protos:
            recs, stops = walk(p)
            self.walked[p["name"]] = (recs, stops)
            counts = {}
            for r in recs:
                if r[0] == "t":
                    self.const += r[1]
                else:
                    counts[r[1:]] = counts.get(r[1:], 0) + 1
            for (a, oa, b, ob), n in counts.items():
                if a == b or (a == "@" and b == "@"):
                    self.const += n * M.segment(ob[0] - oa[0], ob[1] - oa[1], 0.0)
                elif a == "@":
                    self.L[ri[b]] += n * M.segment(cx + ob[0] - oa[0], cy + ob[1] - oa[1], 0.0)
                    nozzles.setdefault(b, set()).add(ob)
                elif b == "@":
                    self.L[ri[a]] += n * M.segment(ob[0] - cx - oa[0], ob[1] - cy - oa[1], 0.0)
                    nozzles.setdefault(a, set()).add(oa)
                else:
                    dx = cx[None, :] - cx[:, None] + (ob[0] - oa[0])
                    dy = cy[None, :] - cy[:, None] + (ob[1] - oa[1])
                    self.Q[ri[a], :, ri[b], :] += n * M.segment(dx, dy, 0.0)
                    nozzles.setdefault(a, set()).add(oa)
                    nozzles.setdefault(b, set()).add(ob)
        self.allowed = np.ones((R, S), bool)
        for i, r in enumerate(roles):
            for j, s in enumerate(slots):
                self.allowed[i, j] = _reach_ok(nozzles.get(r, ()), s, corner)
        fixed = (constraints or {}).get("fixed", {})
        for r, s in fixed.items():
            if r in ri:
                if s not in slots:
                    raise ValueError(f"fixed slot {s} for {r} is not open to labware")
                self.allowed[ri[r]] = [x == s for x in slots]
        # ties go to the layout closest to the anchor (1 microsecond per moved role)
        self.tie = np.array([[0.0 if anchor.get(r) == s else 1e-6 for s in slots] for r in roles])
        self.Lp = np.where(self.allowed, self.L + self.tie, np.inf)
        self.ridx = np.arange(R)

    def cost(self, A: np.ndarray) -> np.ndarray:
        """Objective for a batch of assignments A[n, role] = slot index (includes the tie term)."""
        A = np.atleast_2d(A)
        r = self.ridx
        lin = self.Lp[r[None, :], A].sum(1)
        quad = self.Q[r[None, :, None], A[:, :, None], r[None, None, :], A[:, None, :]].sum((1, 2))
        return self.const + lin + quad

    def assign(self, layout: dict) -> np.ndarray:
        return np.array([self.slots.index(layout[r]) for r in self.roles])

    def layout(self, A) -> dict:
        return {r: self.slots[int(s)] for r, s in zip(self.roles, A)}

    def neighbors(self, A) -> list:
        """Every layout 1 change away: 2 roles swap slots, or 1 role moves to an empty open slot."""
        A = np.asarray(A)
        taken = set(A.tolist())
        empty = [s for s in range(len(self.slots)) if s not in taken]
        out = []
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                B = A.copy()
                B[i], B[j] = A[j], A[i]
                out.append(B)
            for s in empty:
                B = A.copy()
                B[i] = s
                out.append(B)
        return out

    def descend(self, A):
        """Steepest descent over single changes."""
        A = np.array(A)
        f = float(self.cost(A)[0])
        while True:
            nb = self.neighbors(A)
            if not nb:
                return A, f
            F = self.cost(np.array(nb))
            k = int(np.argmin(F))
            if F[k] >= f - 1e-9:
                return A, f
            A, f = nb[k], float(F[k])

    def few_changes(self, A0, k_max: int = 3, beam: int = 64) -> list:
        """The best layout within k single changes of A0, for k = 1..k_max (exhaustive for k = 1, a beam of
        `beam` layouts after that)."""
        out, frontier, seen = [], [np.array(A0)], {tuple(np.asarray(A0).tolist())}
        best = (np.array(A0), float(self.cost(np.array(A0))[0]))
        for k in range(1, k_max + 1):
            cand = []
            for A in frontier:
                for B in self.neighbors(A):
                    key = tuple(B.tolist())
                    if key not in seen:
                        seen.add(key)
                        cand.append(B)
            if not cand:
                break
            F = self.cost(np.array(cand))
            order = np.argsort(F, kind="stable")[:beam]
            frontier = [cand[i] for i in order]
            if F[order[0]] < best[1] - 1e-9:
                best = (cand[order[0]], float(F[order[0]]))
            out.append((k, best[0]))
        return out

    def solve(self, starts: list, seed: int, restarts: int):
        rng = random.Random(seed)
        R, S = len(self.roles), len(self.slots)
        if R > S:
            raise ValueError(f"{R} roles but only {S} open slots")
        starts = [np.array(a) for a in starts]
        for _ in range(restarts):
            starts.append(np.array(rng.sample(range(S), R)))
        best = None
        for a in starts:
            A, f = self.descend(a)
            if best is None or f < best[1] - 1e-9:
                best = (A, f)
        return best


def _times(problem: _Problem, layout: dict) -> dict:
    out = {}
    for p in problem.protos:
        out[p["name"]] = robot_time(p, {r: layout[r] for r in p["roles"]}, problem.walked[p["name"]])
    return out


def _sum(times: dict) -> dict:
    keys = ("xy", "z", "plunger", "tips", "total")
    return {k: round(sum(t[k] for t in times.values()), 3) for k in keys}


def _merged_current(protos: list[dict], slots: list[str]) -> tuple[dict, str]:
    """One deck layout for the mix from the protocols' own: the protocol with the most roles first, then every
    other role in its own slot when free, else the first free open slot."""
    order = sorted(protos, key=lambda p: (-len(p["roles"]), p["name"]))
    out = dict(order[0]["layout"])
    for p in order[1:]:
        for r, s in p["layout"].items():
            if r in out:
                continue
            taken = set(out.values())
            out[r] = s if s not in taken and s in slots else next(x for x in slots if x not in taken)
    return out, order[0]["name"]


def _check_layout(layout, slots):
    bad = [f"{r} in {s}" for r, s in layout.items() if s not in slots]
    if len(set(layout.values())) != len(layout):
        bad.append("2 roles share a slot")
    return bad


def search(protocols=DEFAULT_MIX, constraints: dict | None = None, seed: int = 0, restarts: int = RESTARTS) -> dict:
    """Best deck layout per protocol and one shared layout for the mix. SIMULATED (move-time model).

    protocols: protocol names (files in protocols/) or paths. constraints: {"fixed": {role: slot},
    "exclude": [slot]} on top of the built-in ones. Deterministic for a seed; never returns a layout slower than
    the current one (the current layout is always one of the starting points)."""
    protos = [read_protocol(p) for p in protocols]
    if len({p["trash"] for p in protos}) > 1:
        raise ValueError("the protocols put the trash in different slots; they cannot share one layout")
    slots = candidate_slots(protos, constraints)
    out = {"schema": SCHEMA, "label": LABEL, "seed": seed, "restarts": restarts,
           "protocols": [p["name"] for p in protos], "trash": protos[0]["trash"], "slots": slots,
           "constraints": {"trash": f"fixed where the protocols put it ({protos[0]['trash']})",
                           "slots": "the 12 deck slots only; staging slots A4-D4 are gripper only (deck areaType stagingSlot)",
                           "reach": "every pipette point inside the verified travel limits (home X and Y are the maxima)",
                           "shared": "one layout for the whole mix", "user": constraints or {}},
           "per_protocol": {}, "shared": None}
    for p in protos:
        bad = _check_layout(p["layout"], slots)
        prob = _Problem([p], slots, constraints, p["layout"])
        cur_A = prob.assign(p["layout"]) if not bad else None
        few = prob.few_changes(cur_A) if cur_A is not None else []
        A, _f = prob.solve(([cur_A] if cur_A is not None else []) + [b for _k, b in few], seed, restarts)
        best = prob.layout(A)
        cur_t = robot_time(p, p["layout"], prob.walked[p["name"]])
        best_t = robot_time(p, best, prob.walked[p["name"]])
        if not bad and best_t["total"] > cur_t["total"]:
            best, best_t = dict(p["layout"]), cur_t          # never worse than the current layout
        steps = []
        for k, b in few:
            lay = prob.layout(b)
            sec = robot_time(p, lay, prob.walked[p["name"]])["total"]
            steps.append({"changes": k, "layout": lay, "seconds": sec, "saved_seconds": round(cur_t["total"] - sec, 3),
                          "moved": sorted(r for r in lay if lay[r] != p["layout"][r])})
        out["per_protocol"][p["name"]] = {
            "file": f"protocols/{p['path'].name}", "pipette": p["pipette"],
            "roles": {r: {"load_name": v["load_name"], "kind": v["kind"], "label": v["label"]} for r, v in p["roles"].items()},
            "current": {"layout": dict(p["layout"]), "seconds": cur_t, "violations": bad},
            "best": {"layout": best, "seconds": best_t, "moved": sorted(r for r in best if best[r] != p["layout"][r])},
            "few_changes": steps,
            "saved_seconds": round(cur_t["total"] - best_t["total"], 3),
            "saved_percent": round(100 * (cur_t["total"] - best_t["total"]) / cur_t["total"], 2) if cur_t["total"] else 0.0}
    if len(protos) > 1:
        merged, source = _merged_current(protos, slots)
        prob = _Problem(protos, slots, constraints, merged)
        starts = [prob.assign(merged)]
        for p in protos:                                 # each protocol's own layout, completed
            lay = dict(p["layout"])
            for r in prob.roles:
                if r not in lay:
                    lay[r] = next(s for s in slots if s not in lay.values())
            if not _check_layout(lay, slots):
                starts.append(prob.assign(lay))
        few = prob.few_changes(starts[0])
        A, _f = prob.solve(starts + [b for _k, b in few], seed, restarts)
        best = prob.layout(A)
        cur = _times(prob, merged)
        bst = _times(prob, best)
        if _sum(bst)["total"] > _sum(cur)["total"]:
            best, bst = dict(merged), cur
        steps = []
        for k, b in few:
            lay = prob.layout(b)
            sec = _sum(_times(prob, lay))["total"]
            steps.append({"changes": k, "layout": lay, "seconds": sec, "saved_seconds": round(_sum(cur)["total"] - sec, 3),
                          "moved": sorted(r for r in lay if lay[r] != merged[r])})
        own = {n: out["per_protocol"][n]["current"]["seconds"] for n in out["per_protocol"]}
        out["shared"] = {
            "roles": prob.roles,
            "current": {"layout": merged, "source": f"{source}'s layout, other roles added in their own slot when free",
                        "seconds": _sum(cur), "per_protocol": {k: v["total"] for k, v in cur.items()}},
            "own_layouts": {"seconds": _sum(own), "per_protocol": {k: v["total"] for k, v in own.items()},
                            "note": "each protocol in its own current layout (the deck is re-laid between runs)"},
            "best": {"layout": best, "seconds": _sum(bst), "per_protocol": {k: v["total"] for k, v in bst.items()},
                     "moved": sorted(r for r in best if best[r] != merged[r])},
            "few_changes": steps,
            "saved_seconds": round(_sum(cur)["total"] - _sum(bst)["total"], 3)}
    return out


# ---------------------------------------------------------------- the maker's engine on a swapped copy
def write_swapped(proto, layout: dict, out_path) -> pathlib.Path:
    """A copy of the protocol file with LABWARE and TIPRACKS moved to `layout` {role: slot}; nothing else changes."""
    proto = proto if isinstance(proto, dict) else read_protocol(proto)
    layout = dict(proto["layout"], **layout)
    src = proto["path"].read_text()
    lines = src.splitlines(keepends=True)
    spans = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("LABWARE", "TIPRACKS"):
            spans[node.targets[0].id] = (node.lineno, node.end_lineno)
    lab = {role: [ln, layout[role], label] for role, (ln, _s, label) in proto["labware_raw"].items()}
    count, tips = {}, []
    for fam, ln, _s in proto["tipracks_raw"]:
        count[fam] = count.get(fam, 0) + 1
        tips.append([fam, ln, layout[f"{fam}#{count[fam]}"]])
    new = {"LABWARE": f"LABWARE = {json.dumps(lab, indent=1)}\n", "TIPRACKS": f"TIPRACKS = {json.dumps(tips)}\n"}
    for name, (a, b) in sorted(spans.items(), key=lambda kv: -kv[1][0]):
        lines[a - 1:b] = [new[name]]
    out_path = pathlib.Path(out_path)
    out_path.write_text("".join(lines))
    return out_path


_POS = ("pickUpTip", "aspirate", "dispense", "moveToAddressableAreaForDropTip")
_IN_PLACE = ("aspirateInPlace", "dispenseInPlace")


def check_with_engine(proto, layout: dict | None = None, tol_mm: float = 0.01, timeout: float = 600.0) -> dict:
    """Run opentrons analyze (the maker's engine, simulated) on the protocol with `layout`, and compare every
    tip pickup, aspirate, dispense and drop position with the model's. Slow: one analysis takes seconds."""
    from . import engine
    proto = proto if isinstance(proto, dict) else read_protocol(proto)
    layout = dict(proto["layout"], **(layout or {}))
    corner = _corner_map()
    with tempfile.TemporaryDirectory() as td:
        a = engine.analyze(write_swapped(proto, layout, pathlib.Path(td) / proto["path"].name), timeout=timeout)
    _recs, stops = walk(proto)
    model = []
    for kind, role, _well, cp in stops:
        if role == "@trash":
            model.append((kind, cp))
        else:
            cx, cy = corner[layout[role]]
            model.append((kind, (cp[0] + cx, cp[1] + cy, cp[2])))
    eng, last = [], None
    for c in a["commands"]:
        if c["commandType"] in _POS:
            p = (c.get("result") or {}).get("position") or {}
            last = (p.get("x"), p.get("y"), p.get("z"))
            eng.append((c["commandType"], last))
        elif c["commandType"] in _IN_PLACE:
            eng.append((c["commandType"].replace("InPlace", ""), last))
    diffs, kinds_ok = [], len(eng) == len(model)
    for (ke, pe), (km, pm) in zip(eng, model):
        kinds_ok &= ke == km
        diffs.append(max(abs(float(x) - float(y)) for x, y in zip(pe, pm)) if None not in pe else math.inf)
    worst = max(diffs) if diffs else 0.0
    slots_used = {}
    for c in a["commands"]:
        if c["commandType"] == "loadLabware":
            slots_used[c["params"]["loadName"]] = slots_used.get(c["params"]["loadName"], []) + [c["params"]["location"].get("slotName")]
    return {"protocol": proto["name"], "layout": layout, "engine": "opentrons analyze (opentrons " + G.OT_VERSION + ")",
            "result": a.get("result"), "errors": len(a.get("errors") or []), "commands": len(a["commands"]),
            "compared": len(diffs), "model_stops": len(model), "same_order": bool(kinds_ok),
            "max_diff_mm": round(worst, 4), "ok": bool(kinds_ok and worst <= tol_mm and a.get("result") == "ok"),
            "loaded": slots_used}


def export_layout(path, protocols=DEFAULT_MIX, seed: int = 0, restarts: int = RESTARTS, check: bool = True) -> dict:
    """Write the search result as JSON for the twin page (twin/data/layout.json). With check=True each best layout
    (per protocol, and the shared one for every protocol in the mix) also runs through the maker's engine."""
    res = search(protocols, None, seed, restarts)
    res["model"] = {
        "move": "per straight segment: trapezoid from the start speed (max speed discontinuity) at the default "
                "acceleration to min(400 mm/s, each axis's max speed along the segment), from defaults_ot3.py "
                "(low_throughput); profile shape estimated (opentrons_hardware is not installed)",
        "arcs": "engine rule: 10 mm over the tallest labware between labware, 5 mm over the labware top between "
                "wells, straight within a well",
        "plunger": "volume / flow rate from the protocol's FLOW; push-out at the dispense rate",
        "tips": "pickup press and release from the pipette definition; eject at the eject speed and back",
        "not_counted": "deck setup, pauses and operator steps, controller latency, homing at the start and end"}
    res["engine_check"] = []
    if check:
        for name, r in res["per_protocol"].items():
            res["engine_check"].append(dict(check_with_engine(name, r["best"]["layout"]), which="best for this protocol"))
        if res["shared"]:
            for name in res["protocols"]:
                p = read_protocol(name)
                lay = {r: res["shared"]["best"]["layout"][r] for r in p["roles"]}
                res["engine_check"].append(dict(check_with_engine(p, lay), which="shared layout for the mix"))
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, ensure_ascii=True) + "\n")
    return res
