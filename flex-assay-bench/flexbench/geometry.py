"""Geometry ledger: every dimension the twin page and the deck layout search use, with its source.

Each row is one number (or one short fact) and is either
- verified: read from the maker's own files installed with this repo (opentrons_shared_data and opentrons,
  version in the row; the row names the file and the place in it, and tests re-read every such row), or
  copied from the maker's published pages (URL and fetch date in the row), or
- estimated: no maker figure exists; the row says why and where the number comes from.

Which files: the deck (ot3_standard, schema 5), the robot and its motion defaults (defaults_ot3.py), the
8-channel pipettes the protocols load (the version the maker's own name conversion picks), the labware the
protocols load at the version their apiLevel really loads (the maker's _default_labware_versions.py table;
apiLevel 2.20 loads nest_12_reservoir_15ml v1, not the newer v3), the tip overlap version for that apiLevel
(overlap_versions.py), and the gripper (gripperV1.3; the maker's simulator attaches gripperV1).

The labware and pipettes are read from the protocol files themselves (LABWARE, TIPRACKS, PIPETTE and
requirements), so the ledger follows the protocols when they change.

export_geometry(path) writes the ledger as JSON for the twin page (twin/data/geometry.json).
sync_page(html) rewrites the page's inline ledger values (the <script id="ledger-values"> block) from the
ledger; tests check that every value in that block equals its ledger row.
"""
from __future__ import annotations

import ast
import functools
import importlib.metadata
import importlib.util
import json
import pathlib
import re

import opentrons_shared_data
from opentrons_shared_data.pipette import pipette_load_name_conversions as _pnc
from opentrons_shared_data.pipette.types import PIPETTE_API_NAMES_MAP

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROTOCOLS = ROOT / "protocols"
SITE = pathlib.Path(opentrons_shared_data.__file__).resolve().parent.parent      # site-packages
_ot_spec = importlib.util.find_spec("opentrons")                                  # found, not imported
OT_DIR = pathlib.Path(_ot_spec.origin).parent if _ot_spec and _ot_spec.origin else SITE / "opentrons"
SD_VERSION = importlib.metadata.version("opentrons_shared_data")
OT_VERSION = importlib.metadata.version("opentrons")

SD = "opentrons_shared_data/data"
DECK_FILE = f"{SD}/deck/definitions/5/ot3_standard.json"
ROBOT_FILE = f"{SD}/robot/definitions/1/ot3.json"
DEFAULTS = "opentrons/config/defaults_ot3.py"
WAYPOINTS = "opentrons/motion_planning/waypoints.py"
OT3API = "opentrons/hardware_control/ot3api.py"
ENGINE_GEOMETRY = "opentrons/protocol_engine/state/geometry.py"
PIP_CONSTANTS = "opentrons_shared_data/pipette/constants.py"
DECK_PY = "opentrons_shared_data/deck/__init__.py"
LABWARE_VERSIONS = "opentrons/protocol_api/core/engine/_default_labware_versions.py"
OVERLAP_VERSIONS = "opentrons/protocol_api/core/engine/overlap_versions.py"
AXIS_BOUNDS = "opentrons/hardware_control/backends/ot3controller.py"
ADVANCED = "opentrons/config/advanced_settings.py"
GRIPPER = "gripperV1.3"          # current production geometry (V1.1 to V1.3 share it)
GRIPPER_SIM = "gripperV1"        # what the maker's OT3 simulator attaches (ot3simulator.py)

SPECS_URL = "https://docs.opentrons.com/flex/system-description/specs/"
REQS_URL = "https://docs.opentrons.com/flex/installation/requirements/"
ROBOT_URL = "https://docs.opentrons.com/flex/system-description/robot/"
GRIPPER_URL = "https://docs.opentrons.com/flex/system-description/gripper/"
FETCHED = "fetched 2026-12-08; the page shows no revision date"
TWIN = "flex-assay-bench twin/index.html (drawn by eye from product photos)"

LABEL = ("Geometry ledger: maker definition files (verified, re-read by the tests), maker pages (verified, "
         "URL and fetch date) and estimates (with the reason). No dimension here was measured on a robot.")


# ---------------------------------------------------------------- reading the maker's files
@functools.lru_cache(maxsize=None)
def _json(rel: str):
    return json.loads((SITE / rel).read_text())


def _eval_node(node):
    """A small literal evaluator for the maker's Python constants: numbers, strings, tuples, lists, dicts,
    enum members (OT3AxisKind.X -> "X"), APIVersion(2, 20) -> (2, 20), ByGantryLoad(a=...) -> dict."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_eval_node(k): _eval_node(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        if node.keywords and not node.args:
            return {k.arg: _eval_node(k.value) for k in node.keywords}
        return tuple(_eval_node(a) for a in node.args)
    raise ValueError(f"not a literal: {type(node).__name__}")


@functools.lru_cache(maxsize=None)
def _py(rel: str) -> dict:
    """Top-level constants of one of the maker's Python files, read without importing it."""
    out = {}
    for node in ast.parse((SITE / rel).read_text()).body:
        target, value = None, None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target, value = node.target.id, node.value
        if target:
            try:
                out[target] = _eval_node(value)
            except ValueError:
                pass
    return out


def resolve(ref):
    """The value a ledger reference points at: [file, [key, index, {"field": value}, ...]] in a JSON file,
    [file.py, [CONSTANT, key, ...]] in a Python file, or [file, {"text": "...", "value": v}] for a fact written
    in the file's code (the text must be there, whitespace aside; the value is v, else the text's first number)."""
    rel, path = ref
    if isinstance(path, dict) and "text" in path:
        src = re.sub(r"\s+", " ", (SITE / rel).read_text())
        if re.sub(r"\s+", " ", path["text"]) not in src:
            raise KeyError(f"{rel}: text {path['text']!r} not found")
        if "value" in path:
            return path["value"]
        return float(re.search(r"-?\d+(?:\.\d+)?", path["text"]).group())
    cur = _py(rel) if rel.endswith(".py") else _json(rel)
    for key in path:
        if isinstance(key, dict):
            (k, v), = key.items()
            cur = next(x for x in cur if x.get(k) == v)
        else:
            cur = cur[key]
    return cur


def _ref_text(ref) -> str:
    rel, path = ref
    if isinstance(path, dict):
        return f"{rel}: {path['text']!r}"
    parts = []
    for k in path:
        if isinstance(k, dict):
            (a, b), = k.items()
            parts.append(f"[{a}={b}]")
        elif isinstance(k, int):
            parts.append(f"[{k}]")
        else:
            parts.append(("." if parts else "") + str(k))
    return f"{rel}: {''.join(parts)}"


_NAMES = "abcdefgh"


def calc(expr: str, vals: list):
    """Evaluate a ledger row's formula (+ - * / and parentheses over a, b, c, ...); rounded to 6 decimals."""
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Name) and n.id in _NAMES[:len(vals)]:
            return vals[_NAMES.index(n.id)]
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(n.left), ev(n.right)
            return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op), a / b if b else None)
        raise ValueError(f"formula not allowed: {expr}")

    v = ev(tree)
    if isinstance(v, float):
        v = round(v, 6)
        if v == int(v):
            v = int(v) if abs(v) < 1e15 else v
    return v


def _version_of(rel: str) -> str:
    return f"opentrons_shared_data {SD_VERSION}" if rel.startswith("opentrons_shared_data") else f"opentrons {OT_VERSION}"


def _api_key(v) -> tuple:
    return tuple(int(x) for x in (v if isinstance(v, (list, tuple)) else str(v).split(".")))


def labware_version(load_name: str, api_level: str) -> int:
    """The version of a standard labware definition the Protocol API loads at api_level: the maker's table
    in _default_labware_versions.py, read by its documented rule (highest listed apiLevel <= ours; else 1)."""
    table = _py(LABWARE_VERSIONS)["DEFAULT_LABWARE_VERSIONS"]
    want, best = _api_key(api_level), (None, 1)
    for level, names in table.items():
        level = tuple(level)
        if level <= want and load_name in names and (best[0] is None or level > best[0]):
            best = (level, names[load_name])
    return best[1]


def overlap_version(api_level: str) -> str:
    table = _py(OVERLAP_VERSIONS)["_OVERLAP_VERSION_MAP"]
    want = _api_key(api_level)
    ok = [(tuple(k), v) for k, v in table.items() if tuple(k) <= want]
    return max(ok)[1] if ok else "v0"


def pipette_model(api_name: str) -> tuple[str, str, str]:
    """(engine name, channel folder, 'major_minor') of an API pipette name, e.g. flex_8channel_1000 ->
    ('p1000_multi_flex', 'eight_channel', '3_6'), using the maker's own conversion (latest minor version)."""
    engine = PIPETTE_API_NAMES_MAP[api_name].value
    mv = _pnc.convert_pipette_name(engine)
    channels = {1: "single_channel", 8: "eight_channel", 96: "ninety_six_channel"}[int(mv.pipette_channels.value)]
    return engine, channels, f"{mv.pipette_version.major}_{mv.pipette_version.minor}"


def protocol_loads(proto_dir=PROTOCOLS) -> dict:
    """What the protocol files load: {file: {api, pipette, labware: [(role, load name, slot)], racks:
    [(family, load name, slot)], trash}} read as literals (the files are not run)."""
    out = {}
    for path in sorted(pathlib.Path(proto_dir).glob("*.py")):
        consts = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id in ("LABWARE", "TIPRACKS", "PIPETTE", "TRASH", "requirements"):
                try:
                    consts[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
        if not {"LABWARE", "TIPRACKS", "PIPETTE", "requirements"} <= set(consts):
            continue
        out[path.name] = {"api": consts["requirements"]["apiLevel"], "pipette": consts["PIPETTE"],
                          "labware": [(r, v[0], v[1]) for r, v in consts["LABWARE"].items()],
                          "racks": [tuple(r) for r in consts["TIPRACKS"]], "trash": consts.get("TRASH")}
    return out


def labware_file(load_name: str, version: int) -> str:
    return f"{SD}/labware/definitions/2/{load_name}/{version}.json"


def labware_def(load_name: str, version: int) -> dict:
    return _json(labware_file(load_name, version))


# ---------------------------------------------------------------- the ledger
class _Ledger:
    def __init__(self):
        self.rows: list[dict] = []
        self._ids: set[str] = set()

    def _add(self, row):
        if row["id"] in self._ids:
            raise ValueError(f"duplicate ledger id {row['id']}")
        self._ids.add(row["id"])
        self.rows.append(row)
        return row["value"]

    def file(self, id_, part, dimension, refs, expr="a", unit="mm", note=""):
        vals = [resolve(r) for r in refs]
        value = vals[0] if expr == "a" else calc(expr, vals)
        if isinstance(value, float) and value == int(value):
            value = int(value)
        src = "; ".join(_ref_text(r) for r in refs)
        if expr != "a":
            src += f" (value = {expr}, with a, b, ... in that order)"
        if note:
            src += f". {note}"
        return self._add({"id": id_, "part": part, "dimension": dimension, "value": value, "unit": unit,
                          "status": "verified", "source": src,
                          "version": "; ".join(dict.fromkeys(_version_of(r[0]) for r in refs)),
                          "refs": [[r[0], r[1]] for r in refs], "expr": expr})

    def url(self, id_, part, dimension, value, unit, url, quote):
        return self._add({"id": id_, "part": part, "dimension": dimension, "value": value, "unit": unit,
                          "status": "verified", "source": f"{url} ({quote})", "version": FETCHED, "url": url})

    def est(self, id_, part, dimension, value, unit, why, source=TWIN):
        return self._add({"id": id_, "part": part, "dimension": dimension, "value": value, "unit": unit,
                          "status": "estimated", "source": source, "version": "flex-assay-bench", "why": why})

    def get(self, id_):
        return next(r["value"] for r in self.rows if r["id"] == id_)


def _deck(L: _Ledger):
    D = DECK_FILE
    L.file("deck.corner_x", "Deck plate", "front-left corner X in the deck frame", [[D, ["cornerOffsetFromOrigin", 0]]])
    L.file("deck.corner_y", "Deck plate", "front-left corner Y in the deck frame", [[D, ["cornerOffsetFromOrigin", 1]]])
    L.file("deck.extent_x", "Deck plate", "X extent", [[D, ["dimensions", 0]]])
    L.file("deck.extent_y", "Deck plate", "Y extent", [[D, ["dimensions", 1]]])
    slot_box = [D, ["locations", "addressableAreas", {"id": "D1"}, "boundingBox"]]
    L.file("slot.box_x", "Deck slots", "slot bounding box X", [[D, slot_box[1] + ["xDimension"]]])
    L.file("slot.box_y", "Deck slots", "slot bounding box Y", [[D, slot_box[1] + ["yDimension"]]])
    for row in "ABCD":
        for col in (1, 2, 3):
            s = f"{row}{col}"
            ref = [D, ["locations", "cutouts", {"id": f"cutout{s}"}, "position"]]
            L.file(f"slot.{s}.x", f"Slot {s}", "front-left corner X (cutout position)", [[D, ref[1] + [0]]])
            L.file(f"slot.{s}.y", f"Slot {s}", "front-left corner Y (cutout position)", [[D, ref[1] + [1]]])
    cut = lambda s, i: [D, ["locations", "cutouts", {"id": f"cutout{s}"}, "position", i]]   # noqa: E731
    L.file("slot.pitch_x", "Deck slots", "column pitch X", [cut("D2", 0), cut("D1", 0)], "a - b")
    L.file("slot.pitch_y", "Deck slots", "row pitch Y", [cut("C1", 1), cut("D1", 1)], "a - b")
    L.file("slot.spring", "Deck slots", "labware is pushed toward (spring direction)",
           [[D, ["locations", "addressableAreas", {"id": "D1"}, "features", "springDirectionalForceAsParent"]]], unit="")
    a4 = ["locations", "addressableAreas", {"id": "A4"}]
    L.file("staging.dx", "Staging slots A4-D4", "X offset from the column-3 cutout", [[D, a4 + ["offsetFromCutoutFixture", 0]]],
           note="Gripper only: a staging slot is areaType stagingSlot; the specs page says the 4 staging slots are for the gripper")
    L.file("staging.z", "Staging slots A4-D4", "surface Z above the deck", [[D, a4 + ["offsetFromCutoutFixture", 2]]])
    tr = ["locations", "addressableAreas", {"id": "movableTrashA3"}]
    L.file("trash.dx", "Movable trash bin (A3)", "drop area X offset from its cutout", [[D, tr + ["offsetFromCutoutFixture", 0]]])
    L.file("trash.dy", "Movable trash bin (A3)", "drop area Y offset from its cutout", [[D, tr + ["offsetFromCutoutFixture", 1]]])
    L.file("trash.area_x", "Movable trash bin (A3)", "drop area X", [[D, tr + ["boundingBox", "xDimension"]]])
    L.file("trash.area_y", "Movable trash bin (A3)", "drop area Y", [[D, tr + ["boundingBox", "yDimension"]]])
    L.file("trash.area_z", "Movable trash bin (A3)", "drop area top Z", [[D, tr + ["boundingBox", "zDimension"]]])
    L.file("trash.adapter_z", "Movable trash bin (A3)", "trash bin adapter height (an obstacle the arcs clear)",
           [[D, ["cutoutFixtures", {"id": "trashBinAdapter"}, "height"]]])
    L.file("chute.height", "Waste chute (not loaded by these protocols)", "fixture height",
           [[D, ["cutoutFixtures", {"id": "wasteChuteRightAdapterCovered"}, "height"]]])
    L.file("deck.gripper_drop_z", "Gripper drop", "default drop offset Z", [[D, ["gripperOffsets", "default", "dropOffset", "z"]]])
    L.file("deck.cal_square", "Calibration square (each slot)", "side", [[DECK_PY, ["CALIBRATION_SQUARE_SIZE"]]])
    L.file("deck.cal_depth", "Calibration square (each slot)", "recess depth (negative is down)", [[DECK_PY, ["CALIBRATION_SQUARE_DEPTH"]]])
    # derived: the trash drop area's centre, and the 2 spots the engine alternates between (left mount, column 3)
    c3 = [cut("A3", 0), [D, tr + ["offsetFromCutoutFixture", 0]], [D, tr + ["boundingBox", "xDimension"]]]
    L.file("trash.center_x", "Movable trash bin (A3)", "drop area centre X", c3, "a + b + c / 2")
    L.file("trash.center_y", "Movable trash bin (A3)", "drop area centre Y (8-channel centre at a drop)",
           [cut("A3", 1), [D, tr + ["offsetFromCutoutFixture", 1]], [D, tr + ["boundingBox", "yDimension"]]], "a + b + c / 2")
    span = [PIP_CONSTANTS, ["PIPETTE_X_SPAN", 8]]
    width = [ENGINE_GEOMETRY, ["SLOT_WIDTH"]]
    L.file("trash.spot_right_x", "Trash drop spots (left-mount 8-channel)", "right spot X (first drop)",
           c3 + [width, span], "a + b + d - e / 2",
           note="Rule: protocol_engine/state/geometry.py _get_drop_tip_well_x_offset, right section, area wider than a "
                "slot, left mount, column 3; the engine alternates right, left, right, ...")
    L.file("trash.spot_left_x", "Trash drop spots (left-mount 8-channel)", "left spot X", c3 + [span],
           "a + b + d / 2", note="Rule: same function, left section")
    L.file("engine.pipette_x_span", "Trash drop spots", "8-channel X span margin used for the spots", [span])
    L.file("engine.slot_width", "Trash drop spots", "slot width the engine uses for the spot rule", [width])


def _robot(L: _Ledger):
    L.url("robot.width", "Robot (outside)", "width X", 870, "mm", SPECS_URL, "'87 x 69 x 84 cm (W, D, H)'; same on " + REQS_URL)
    L.url("robot.depth", "Robot (outside)", "depth Y", 690, "mm", SPECS_URL, "'87 x 69 x 84 cm (W, D, H)'")
    L.url("robot.height", "Robot (outside)", "height Z", 840, "mm", SPECS_URL, "'87 x 69 x 84 cm (W, D, H)'")
    L.url("robot.mass", "Robot", "mass", 88.5, "kg", SPECS_URL, "88.5 kg; same on " + REQS_URL)
    L.url("deck.pipette_slots", "Deck", "slots the pipettes use (the 4 staging slots are for the gripper only)", 12,
          "count", SPECS_URL, "12 deck slots plus 4 staging slots that only the gripper uses (paraphrase)")
    L.url("robot.clearance", "Robot (site)", "side and back clearance to a wall", 200, "mm", SPECS_URL, "'At least 20 cm / 8 in'")
    L.url("screen.diagonal", "Touchscreen (front right)", "display diagonal (7 inch)", 177.8, "mm", SPECS_URL,
          "'7-inch LCD touchscreen'; on the front right per " + ROBOT_URL)
    L.url("door.kind", "Front door", "how it opens", "hinges open", "", ROBOT_URL,
          "'The front door hinges open'; the specs page: 'Removable polycarbonate side windows and front door'")
    L.file("door.switch", "Front door", "door safety switch on the Flex (pauses a run after the current motion)",
           [[ADVANCED, {"text": '"current motion.", robot_type=[RobotTypeEnum.OT2], '
                                'default_true_on_robot_types=[RobotTypeEnum.FLEX],', "value": "on by default"}]],
           unit="", note="Setting enableDoorSafetySwitch: settable on the OT-2 only, always true on the Flex")
    L.est("screen.aspect", "Touchscreen", "display width over height", 1.629, "",
          "No maker figure for the panel's aspect; 158 by 97 read off product photos, scaled to the published 7 inch diagonal")
    L.est("body.deck_height", "Robot (body)", "deck surface height above the bench", 165, "mm",
          "No maker figure on the specs, robot or requirements pages; the manual PDFs were too large to fetch. Read off photos")
    L.est("body.roof", "Robot (body)", "top band height", 78, "mm", "No maker figure; read off product photos")
    L.est("body.post", "Robot (body)", "front corner post width", 44, "mm", "No maker figure; read off product photos")
    L.est("gantry.beam_z", "Gantry", "X-beam centre height above the deck", 350, "mm",
          "No maker figure; the carriage home Z is known (253.475 + mount offsets), the beam casing is not")
    L.est("door.hinge", "Front door", "hinge line", "top edge", "",
          "Not published: the maker says only that the door hinges open. Drawn hinged at the top edge, lifting up")
    L.est("door.open_deg", "Front door", "open angle", 75, "deg", "Not published; the swept volume is unknown")
    L.est("door.pane_w", "Front door", "pane width", 782, "mm", "Robot width minus 2 corner posts (both estimated)")
    L.est("door.pane_h", "Front door", "pane height", 718, "mm", "Body height minus the top band and a 44 mm sill (estimated)")
    L.est("side.window_w", "Side windows", "pane width along Y", 561, "mm", "Read off product photos")
    L.est("side.window_h", "Side windows", "pane height", 646, "mm", "Read off product photos")
    L.est("pip.body_height", "8-channel pipette body", "height above the nozzles", 300, "mm",
          "The maker's 3D model file (pathTo3D placeholder.gltf) is empty; read off product photos")
    L.est("pip.nozzle_r", "8-channel pipette nozzle", "nozzle radius", 2.05, "mm", "No maker nozzle diameter found")
    L.est("carriage.body_w", "Gantry carriage", "carriage casing width", 112, "mm", "Read off product photos")
    L.est("carriage.body_h", "Gantry carriage", "carriage casing height", 390, "mm", "Read off product photos")
    L.est("grip.body_w", "Gripper", "body width (X)", 56, "mm", "No maker body drawing; mount and jaw offsets are verified")
    L.est("grip.body_d", "Gripper", "body depth (Y)", 120, "mm", "No maker body drawing; jaw travel is verified")
    L.est("grip.paddle_h", "Gripper", "jaw paddle height", 30, "mm",
          "No maker figure for the paddles; only the jaw width range and centre are published")
    L.est("trashbin.outer_x", "Movable trash bin body", "outer X", 246.5, "mm",
          "No movable-bin body in the maker data (only its 225 x 78 x 40 drop area). The legacy fixed trash definition's "
          "outline (opentrons_1_trash_3200ml_fixed v1) is borrowed",
          source=f"{SD}/labware/definitions/2/opentrons_1_trash_3200ml_fixed/1.json dimensions (legacy OT-2 trash)")
    L.est("trashbin.outer_y", "Movable trash bin body", "outer Y", 91.5, "mm", "Same borrowed outline",
          source=f"{SD}/labware/definitions/2/opentrons_1_trash_3200ml_fixed/1.json dimensions")
    for ax, lo, hi in (("x", 0, 550), ("y", 0, 550), ("z", 0, 300), ("p", 0, 200)):
        L.est(f"axis.{ax}_bound", f"{ax.upper()} axis", "machine travel bound (code placeholder)", hi, "mm",
              "The controller's bounds are marked 'TODO ... The bounds need to be defined'; the physical travel is not published",
              source=f"{AXIS_BOUNDS}: axis_bounds ({lo}, {hi}), {OT_VERSION}")


def _motion(L: _Ledger):
    for k, (ax, name) in {"X": ("x", "gantry X"), "Y": ("y", "gantry Y"), "Z": ("z", "pipette mount Z"),
                          "P": ("p", "plunger"), "Z_G": ("zg", "gripper Z")}.items():
        L.file(f"motion.vmax.{ax}", "Motion defaults (8-channel load)", f"{name} max speed",
               [[DEFAULTS, ["DEFAULT_MAX_SPEEDS", "low_throughput", k]]], unit="mm/s")
        L.file(f"motion.acc.{ax}", "Motion defaults (8-channel load)", f"{name} acceleration",
               [[DEFAULTS, ["DEFAULT_ACCELERATIONS", "low_throughput", k]]], unit="mm/s2")
        L.file(f"motion.disc.{ax}", "Motion defaults (8-channel load)", f"{name} start and stop speed (max speed discontinuity)",
               [[DEFAULTS, ["DEFAULT_MAX_SPEED_DISCONTINUITY", "low_throughput", k]]], unit="mm/s")
    L.file("motion.speed", "Motion defaults", "path speed when a move names none", [[OT3API, {"text": "speed or 400.0"}]],
           unit="mm/s", note="OT3API._move falls back to 400 mm/s; per-axis limits above still apply")
    L.file("motion.arc_general", "Travel arcs", "clearance over the tallest obstacle between labware",
           [[WAYPOINTS, ["DEFAULT_GENERAL_ARC_Z_MARGIN"]]])
    L.file("motion.arc_in_labware", "Travel arcs", "clearance over the labware top between wells of one labware",
           [[WAYPOINTS, ["DEFAULT_IN_LABWARE_ARC_Z_MARGIN"]]])
    L.file("motion.arc_min", "Travel arcs", "minimum Z margin", [[WAYPOINTS, ["MINIMUM_Z_MARGIN"]]])
    L.file("machine.transform", "Machine frame", "deck-to-machine sign on each axis (home is the deck's max X, Y, Z)",
           [[DEFAULTS, ["DEFAULT_MACHINE_TRANSFORM", 0, 0]]], unit="")
    for name, key in (("carriage", "DEFAULT_CARRIAGE_OFFSET"), ("mount.left", "DEFAULT_LEFT_MOUNT_OFFSET"),
                      ("mount.right", "DEFAULT_RIGHT_MOUNT_OFFSET"), ("mount.gripper", "DEFAULT_GRIPPER_MOUNT_OFFSET")):
        part = {"carriage": "Gantry carriage at home (deck frame)", "mount.left": "Left pipette mount (from the carriage)",
                "mount.right": "Right pipette mount (from the carriage)", "mount.gripper": "Gripper mount (from the carriage)"}[name]
        for i, ax in enumerate("xyz"):
            L.file(f"{name}.{ax}", part, f"offset {ax.upper()}", [[DEFAULTS, [key, i]]])


def _pipettes(L: _Ledger, loads: dict) -> dict:
    """Rows for each pipette the protocols load; returns {api name: (key, files)}."""
    out = {}
    for api in sorted({v["pipette"] for v in loads.values()}):
        engine, chan, ver = pipette_model(api)
        model = engine.split("_")[0]                     # p1000, p50
        key = f"pip.{model}"
        gen = f"{SD}/pipette/definitions/2/general/{chan}/{model}/{ver}.json"
        geo = f"{SD}/pipette/definitions/2/geometry/{chan}/{model}/{ver}.json"
        liq = f"{SD}/pipette/definitions/2/liquid/{chan}/{model}/default/{ver}.json"
        part = f"{engine} v{ver.replace('_', '.')} ({api})"
        out[api] = {"key": key, "general": gen, "geometry": geo, "liquid": liq, "model": f"{engine.replace('_flex', '')}_v{ver.replace('_', '.')}"}
        for i, ax in enumerate("xyz"):
            L.file(f"{key}.nozzle_{ax}", part, f"nozzle A1 offset {ax.upper()} from the mount", [[geo, ["nozzleOffset", i]]])
        L.file(f"{key}.pitch", part, "nozzle pitch (A1 to B1, Y)", [[geo, ["nozzleMap", "A1", 1]], [geo, ["nozzleMap", "B1", 1]]], "a - b")
        L.file(f"{key}.span", part, "nozzle span A1 to H1 (Y)", [[geo, ["nozzleMap", "A1", 1]], [geo, ["nozzleMap", "H1", 1]]], "a - b")
        bb = ["pipetteBoundingBoxOffsets"]
        L.file(f"{key}.bbox_x0", part, "body box left X from the mount", [[geo, bb + ["backLeftCorner", 0]]])
        L.file(f"{key}.bbox_x1", part, "body box right X from the mount", [[geo, bb + ["frontRightCorner", 0]]])
        L.file(f"{key}.bbox_y0", part, "body box back Y from the mount", [[geo, bb + ["backLeftCorner", 1]]])
        L.file(f"{key}.bbox_y1", part, "body box front Y from the mount", [[geo, bb + ["frontRightCorner", 1]]])
        pp = ["plungerPositionsConfigurations", "default"]
        for k in ("top", "bottom", "blowout", "drop"):
            L.file(f"{key}.plunger_{k}", part, f"plunger position '{k}' (mm down from the top)", [[gen, pp + [k]]])
        if "lowVolumeDefault" in _json(gen)["plungerPositionsConfigurations"]:
            L.file(f"{key}.plunger_bottom_low", part, "plunger 'bottom' in low-volume mode (configure_for_volume below 5 uL)",
                   [[gen, ["plungerPositionsConfigurations", "lowVolumeDefault", "bottom"]]])
        L.file(f"{key}.ul_per_mm", part, "nominal volume per mm of plunger travel", [[gen, ["shaftULperMM"]]], unit="uL/mm")
        L.file(f"{key}.shaft_d", part, "plunger shaft diameter", [[gen, ["shaftDiameter"]]])
        L.file(f"{key}.backlash", part, "backlash", [[gen, ["backlashDistance"]]])
        full = ["pickUpTipConfigurations", "pressFit", "configurationsByNozzleMap", "Full", "default"]
        L.file(f"{key}.press_mm", part, "tip pickup press distance (all 8 nozzles)", [[gen, full + ["distance"]]])
        L.file(f"{key}.press_speed", part, "tip pickup press speed", [[gen, full + ["speed"]]], unit="mm/s")
        L.file(f"{key}.press_current", part, "tip pickup press current", [[gen, full + ["current"]]], unit="A")
        L.file(f"{key}.presses", part, "presses per pickup", [[gen, ["pickUpTipConfigurations", "pressFit", "presses"]]], unit="count")
        L.file(f"{key}.eject_speed", part, "tip eject plunger speed", [[gen, ["dropTipConfigurations", "plungerEject", "speed"]]], unit="mm/s")
        L.file(f"{key}.eject_current", part, "tip eject plunger current", [[gen, ["dropTipConfigurations", "plungerEject", "current"]]], unit="A")
        L.file(f"{key}.home_speed", part, "plunger homing speed", [[gen, ["plungerHomingConfigurations", "speed"]]], unit="mm/s")
        L.file(f"{key}.min_ul", part, "minimum volume", [[liq, ["minVolume"]]], unit="uL")
        L.file(f"{key}.max_ul", part, "maximum volume", [[liq, ["maxVolume"]]], unit="uL")
        for fam in sorted(_json(liq)["supportedTips"], key=lambda f: int(f[1:])):
            L.file(f"{key}.push_default.{fam}", part, f"default push-out volume with {fam} tips (dispense with no push_out)",
                   [[liq, ["supportedTips", fam, "defaultPushOutVolume"]]], unit="uL")
    return out


def _labware(L: _Ledger, loads: dict, pips: dict) -> dict:
    """Rows for every labware and tip rack the protocols load, at the version their apiLevel loads."""
    seen, out = {}, {}
    for f, v in loads.items():
        for _role, ln, _slot in v["labware"]:
            seen.setdefault((ln, labware_version(ln, v["api"])), set()).add(v["api"])
        for _fam, ln, _slot in v["racks"]:
            seen.setdefault((ln, labware_version(ln, v["api"])), set()).add(v["api"])
    for (ln, ver), apis in sorted(seen.items()):
        rel = labware_file(ln, ver)
        d = _json(rel)
        key = f"lw.{ln}"
        part = f"{ln} v{ver}" + (" (tip rack)" if d["parameters"].get("isTiprack") else "")
        out[ln] = {"version": ver, "file": rel, "key": key, "api": sorted(apis)}
        L._add({"id": f"{key}.version", "part": part, "dimension": f"definition version loaded at apiLevel {', '.join(sorted(apis))}",
                "value": ver, "unit": "", "status": "verified",
                "source": f"{LABWARE_VERSIONS}: DEFAULT_LABWARE_VERSIONS (highest listed apiLevel <= the protocol's; else 1)",
                "version": _version_of(LABWARE_VERSIONS), "refs": [], "expr": "labware_version"})
        for ax, k in (("x", "xDimension"), ("y", "yDimension"), ("z", "zDimension")):
            L.file(f"{key}.{ax}", part, f"footprint {ax.upper()}" if ax != "z" else "height", [[rel, ["dimensions", k]]])
        for ax in ("x", "y", "z"):
            L.file(f"{key}.corner_{ax}", part, f"corner offset from the slot {ax.upper()}", [[rel, ["cornerOffsetFromSlot", ax]]])
        w = ["wells", "A1"]
        L.file(f"{key}.a1_x", part, "well A1 centre X from the front-left corner", [[rel, w + ["x"]]])
        L.file(f"{key}.a1_y", part, "well A1 centre Y from the front-left corner", [[rel, w + ["y"]]])
        L.file(f"{key}.bottom", part, "well bottom Z", [[rel, w + ["z"]]])
        L.file(f"{key}.depth", part, "well depth", [[rel, w + ["depth"]]])
        a1 = d["wells"]["A1"]
        if a1["shape"] == "circular":
            L.file(f"{key}.diameter", part, "well diameter", [[rel, w + ["diameter"]]])
        else:
            L.file(f"{key}.well_x", part, "well X", [[rel, w + ["xDimension"]]])
            L.file(f"{key}.well_y", part, "well Y", [[rel, w + ["yDimension"]]])
        if "A2" in d["wells"]:
            L.file(f"{key}.pitch_x", part, "column pitch (A2.x - A1.x)", [[rel, ["wells", "A2", "x"]], [rel, w + ["x"]]], "a - b")
        if "B1" in d["wells"]:
            L.file(f"{key}.pitch_y", part, "row pitch (A1.y - B1.y)", [[rel, w + ["y"]], [rel, ["wells", "B1", "y"]]], "a - b")
        L._add({"id": f"{key}.rows", "part": part, "dimension": "rows x columns", "value": f"{len(d['ordering'][0])} x {len(d['ordering'])}",
                "unit": "", "status": "verified", "source": f"{rel}: ordering", "version": _version_of(rel),
                "refs": [], "expr": "ordering"})
        if "gripHeightFromLabwareBottom" in d:
            L.file(f"{key}.grip_z", part, "grip height from the labware bottom", [[rel, ["gripHeightFromLabwareBottom"]]])
        quirks = d["parameters"].get("quirks") or []
        if "centerMultichannelOnWells" in quirks:
            L.file(f"{key}.center_multi", part, "quirk: the 8-channel is centred on the well (not nozzle A1)",
                   [[rel, ["parameters", "quirks", quirks.index("centerMultichannelOnWells")]]], unit="")
        if d["parameters"].get("isTiprack"):
            L.file(f"{key}.tip_length", part, "tipLength", [[rel, ["parameters", "tipLength"]]])
            for api, p in pips.items():
                gen = p["general"]
                ov = _json(gen)["pickUpTipConfigurations"]["pressFit"]["configurationsByNozzleMap"]["Full"]["default"]["tipOverlaps"]
                for oversion in sorted({overlap_version(a) for a in apis}):
                    uri = f"{d['namespace']}/{ln}/{ver}"
                    if uri not in ov.get(oversion, {}):
                        continue
                    path = ["pickUpTipConfigurations", "pressFit", "configurationsByNozzleMap", "Full", "default",
                            "tipOverlaps", oversion, uri]
                    pk = p["key"].split(".")[1]
                    L.file(f"{key}.overlap.{pk}", part, f"nozzle seat depth in the tip on {p['model']} (overlap {oversion})",
                           [[gen, path]])
                    L.file(f"{key}.effective.{pk}", part, f"effective tip length on {p['model']} (tipLength - overlap {oversion})",
                           [[rel, ["parameters", "tipLength"]], [gen, path]], "a - b",
                           note=f"Overlap version {oversion} for apiLevel {', '.join(sorted(apis))}: {OVERLAP_VERSIONS}")
    return out


def _gripper(L: _Ledger):
    for model, pre in ((GRIPPER, "grip"), (GRIPPER_SIM, "grip.sim")):
        f = f"{SD}/gripper/definitions/1/{model}.json"
        g = ["geometry"]
        L.file(f"{pre}.jaw_min", f"Gripper {model}", "jaw width, closed", [[f, g + ["jawWidth", "min"]]])
        L.file(f"{pre}.jaw_max", f"Gripper {model}", "jaw width, open", [[f, g + ["jawWidth", "max"]]])
        L.file(f"{pre}.jaw_center_z", f"Gripper {model}", "jaw centre Z from the gripper base", [[f, g + ["jawCenterOffsetFromBase", 2]]])
        if pre == "grip":
            L.file("grip.jaw_travel", f"Gripper {model}", "travel per jaw ((open - closed) / 2)",
                   [[f, g + ["jawWidth", "max"]], [f, g + ["jawWidth", "min"]]], "(a - b) / 2")
            for i, ax in enumerate("xyz"):
                L.file(f"grip.base_{ax}", f"Gripper {model}", f"base offset {ax.upper()} from the gripper mount",
                       [[f, g + ["baseOffsetFromMount", i]]])
            L.file("grip.pin_y", f"Gripper {model}", "calibration pin Y offset from the base", [[f, g + ["pinTwoOffsetFromBase", 1]]])
            L.file("grip.pin_z", f"Gripper {model}", "calibration pin Z offset from the base", [[f, g + ["pinTwoOffsetFromBase", 2]]])
            L.file("grip.max_error", f"Gripper {model}", "max allowed grip error", [[f, g + ["maxAllowedGripError"]]])
            L.file("grip.force_min", f"Gripper {model}", "grip force min", [[f, ["gripForceProfile", "min"]]], unit="N")
            L.file("grip.force_max", f"Gripper {model}", "grip force max", [[f, ["gripForceProfile", "max"]]], unit="N")
            L.file("grip.force_default", f"Gripper {model}", "default grip force", [[f, ["gripForceProfile", "defaultGripForce"]]], unit="N")


def _derived(L: _Ledger, pips: dict):
    """Home poses: the carriage offset plus mount and nozzle (or gripper) offsets."""
    p = next(iter(pips.values()))     # the 8-channel geometries agree; tests check every loaded one
    geo = p["geometry"]
    car = lambda i: [DEFAULTS, ["DEFAULT_CARRIAGE_OFFSET", i]]          # noqa: E731
    left = lambda i: [DEFAULTS, ["DEFAULT_LEFT_MOUNT_OFFSET", i]]       # noqa: E731
    right = lambda i: [DEFAULTS, ["DEFAULT_RIGHT_MOUNT_OFFSET", i]]     # noqa: E731
    noz = lambda i: [geo, ["nozzleOffset", i]]                         # noqa: E731
    for i, ax in enumerate("xyz"):
        L.file(f"home.left.{ax}", "Left 8-channel nozzle A1 at home (no tip)", ax.upper(), [car(i), left(i), noz(i)], "a + b + c",
               note="Home is the deck's max X, Y and Z (machine transform -1)")
    L.file("home.right.x", "Right 8-channel nozzle A1 at home", "X", [car(0), right(0), noz(0)], "a + b + c")
    gm = lambda i: [DEFAULTS, ["DEFAULT_GRIPPER_MOUNT_OFFSET", i]]      # noqa: E731
    gf = f"{SD}/gripper/definitions/1/{GRIPPER}.json"
    base = lambda i: [gf, ["geometry", "baseOffsetFromMount", i]]       # noqa: E731
    L.file("home.jaw.x", f"Gripper jaw centre at home ({GRIPPER})", "X", [car(0), gm(0), base(0)], "a + b + c")
    L.file("home.jaw.y", f"Gripper jaw centre at home ({GRIPPER})", "Y", [car(1), gm(1), base(1)], "a + b + c")
    L.file("home.jaw.z", f"Gripper jaw centre at home ({GRIPPER})", "Z", [car(2), gm(2), base(2), [gf, ["geometry", "jawCenterOffsetFromBase", 2]]],
           "a + b + c + d")
    L.file("carriage.to_nozzle_x", "Carriage reference from the left nozzle A1", "X (carriage minus nozzle)",
           [left(0), noz(0)], "-(a + b)")
    L.file("carriage.to_nozzle_y", "Carriage reference from the left nozzle A1", "Y (carriage minus nozzle)",
           [left(1), noz(1)], "-(a + b)")


def _slots(L: _Ledger) -> list[dict]:
    out = []
    for row in "ABCD":
        for col in (1, 2, 3):
            s = f"{row}{col}"
            out.append({"slot": s, "x": L.get(f"slot.{s}.x"), "y": L.get(f"slot.{s}.y"), "z": 0, "pipette": True,
                        "source": f"{DECK_FILE}: cutout{s}"})
        s = f"{row}4"
        out.append({"slot": s, "x": L.get(f"slot.{row}3.x") + L.get("staging.dx"), "y": L.get(f"slot.{row}3.y"),
                    "z": L.get("staging.z"), "pipette": False,
                    "source": f"{DECK_FILE}: cutout{row}3 + {s} offsetFromCutoutFixture (staging: gripper only)"})
    return out


def _articulation(L: _Ledger, pips: dict) -> list[dict]:
    g = L.get
    p = {k.split(".")[1]: k for k in (v["key"] for v in pips.values())}
    pk = p.get("p1000") or next(iter(p.values()))
    effs = ", ".join(f"{v:g}" for v in sorted({r["value"] for r in L.rows if ".effective." in r["id"]}))
    return [
        {"part": "Gantry X (carriage, both pipette mounts and the gripper)", "axis": "deck +X right; home is max X",
         "range": f"left nozzle A1 home X {g('home.left.x'):g}; right {g('home.right.x'):g}; lower limit not published "
                  f"(controller bound 0 to {g('axis.x_bound'):g} mm is a placeholder)",
         "speed": f"{g('motion.vmax.x'):g} mm/s, {g('motion.acc.x'):g} mm/s2", "status": "verified (upper), estimated (lower)",
         "ids": ["home.left.x", "home.right.x", "axis.x_bound", "motion.vmax.x", "motion.acc.x"]},
        {"part": "Gantry Y (X beam)", "axis": "deck +Y back; home is max Y",
         "range": f"left nozzle A1 home Y {g('home.left.y'):g}; lower limit not published (placeholder 0 to {g('axis.y_bound'):g})",
         "speed": f"{g('motion.vmax.y'):g} mm/s, {g('motion.acc.y'):g} mm/s2", "status": "verified (upper), estimated (lower)",
         "ids": ["home.left.y", "axis.y_bound", "motion.vmax.y", "motion.acc.y"]},
        {"part": "Left pipette mount Z (Z_L)", "axis": "deck +Z up; home is top",
         "range": f"nozzle Z {g('home.left.z'):g} at home with no tip; tip end at home = {g('home.left.z'):g} minus the effective "
                  f"tip length ({effs}); lower limit not published",
         "speed": f"{g('motion.vmax.z'):g} mm/s, {g('motion.acc.z'):g} mm/s2", "status": "verified (upper), estimated (lower)",
         "ids": ["home.left.z", "motion.vmax.z", "motion.acc.z"]},
        {"part": "Right pipette mount Z (Z_R)", "axis": "deck +Z",
         "range": f"same geometry, mount {g('mount.right.x') - g('mount.left.x'):g} mm right of the left mount; idle in these "
                  "protocols (runtime parameter 'mount' defaults to left)", "speed": "as Z_L", "status": "verified",
         "ids": ["mount.right.x", "mount.left.x"]},
        {"part": "Plunger (8-channel)", "axis": "mm down from the top",
         "range": f"top {g(pk + '.plunger_top'):g}, bottom {g(pk + '.plunger_bottom'):g} (empty, ready), blowout "
                  f"{g(pk + '.plunger_blowout'):g}, drop {g(pk + '.plunger_drop'):g}"
                  + (f"; P50 low-volume bottom {g('pip.p50.plunger_bottom_low'):g}" if "p50" in p else ""),
         "speed": f"{g('motion.vmax.p'):g} mm/s max; aspirate and dispense at flow rate / uL per mm",
         "status": "verified", "ids": [pk + ".plunger_top", pk + ".plunger_bottom", pk + ".plunger_blowout", pk + ".plunger_drop"]},
        {"part": "Tip pickup press (Z_L at reduced current)", "axis": "deck Z",
         "range": f"{g(pk + '.press_mm'):g} mm down from the tip collar and back, at {g(pk + '.press_speed'):g} mm/s and "
                  f"{g(pk + '.press_current'):g} A; the nozzle seats by the overlap (about 9.3 to 9.7 mm)",
         "speed": f"{g(pk + '.press_speed'):g} mm/s", "status": "verified", "ids": [pk + ".press_mm", pk + ".press_speed"]},
        {"part": "Tip eject", "axis": "plunger",
         "range": f"plunger to drop {g(pk + '.plunger_drop'):g} at {g(pk + '.eject_speed'):g} mm/s, then back to bottom",
         "speed": f"{g(pk + '.eject_speed'):g} mm/s", "status": "verified", "ids": [pk + ".plunger_drop", pk + ".eject_speed"]},
        {"part": f"Gripper jaws ({GRIPPER})", "axis": "jaw width along Y (2 paddles)",
         "range": f"{g('grip.jaw_max'):g} open to {g('grip.jaw_min'):g} closed ({g('grip.jaw_travel'):g} per jaw); the maker's "
                  f"simulator attaches {GRIPPER_SIM} ({g('grip.sim.jaw_max'):g} to {g('grip.sim.jaw_min'):g}). Not used by these protocols",
         "speed": "not published", "status": "verified", "ids": ["grip.jaw_min", "grip.jaw_max", "grip.jaw_travel"]},
        {"part": "Gripper Z (Z_G)", "axis": "deck Z",
         "range": f"jaw centre Z {g('home.jaw.z'):g} at home; lower limit not published (placeholder 0 to {g('axis.z_bound'):g})",
         "speed": f"{g('motion.vmax.zg'):g} mm/s, {g('motion.acc.zg'):g} mm/s2", "status": "verified (home), estimated (lower)",
         "ids": ["home.jaw.z", "motion.vmax.zg"]},
        {"part": "Front door", "axis": "hinge (line and angle not published)",
         "range": f"open or closed; drawn hinged at the top, up to {g('door.open_deg'):g} deg. With the Flex door switch on "
                  "(the default), opening it pauses the run after the current motion",
         "speed": "by hand", "status": "estimated", "ids": ["door.hinge", "door.open_deg"]},
    ]


UNKNOWN = [
    "Deck surface height above the bench, and where the deck plate sits inside the 870 x 690 x 840 body.",
    "Physical axis travel limits: the controller's bounds are placeholders marked TODO.",
    "Front door hinge line, direction and angle.",
    "Gantry beam and carriage casings, the pipette body above its bounding box footprint, the gripper body: the maker's "
    "3D model files in the definitions are empty.",
    "The movable trash bin's outer body (only its 225 x 78 x 40 drop area is defined).",
    "Which gripper model a given robot carries (read it from the robot itself).",
]


@functools.lru_cache(maxsize=4)
def _build(proto_dir: str) -> dict:
    loads = protocol_loads(proto_dir)
    if not loads:
        raise FileNotFoundError(f"no flexbench protocols in {proto_dir}")
    L = _Ledger()
    _robot(L)
    _deck(L)
    _motion(L)
    pips = _pipettes(L, loads)
    lw = _labware(L, loads, pips)
    _gripper(L)
    _derived(L, pips)
    rows = L.rows
    counts = {"rows": len(rows), "verified": sum(r["status"] == "verified" for r in rows),
              "estimated": sum(r["status"] == "estimated" for r in rows),
              "from_files": sum(bool(r.get("refs")) or r.get("expr") in ("labware_version", "ordering") for r in rows),
              "from_pages": sum(bool(r.get("url")) for r in rows)}
    apis = sorted({v["api"] for v in loads.values()})
    return {
        "schema": "flexbench.geometry/1", "label": LABEL,
        "versions": {"opentrons_shared_data": SD_VERSION, "opentrons": OT_VERSION},
        "api_levels": apis, "overlap_version": {a: overlap_version(a) for a in apis},
        "pipettes": {api: {"model": p["model"], "files": [p["general"], p["geometry"], p["liquid"]], "key": p["key"]}
                     for api, p in pips.items()},
        "labware": {ln: {"version": v["version"], "file": v["file"], "key": v["key"]} for ln, v in sorted(lw.items())},
        "protocols": {f: {"api": v["api"], "pipette": v["pipette"], "trash": v["trash"],
                          "labware": [list(x) for x in v["labware"]], "racks": [list(x) for x in v["racks"]]}
                      for f, v in loads.items()},
        "frames": "Deck frame: origin at the front-left-bottom corner of slot D1 (cutoutD1 at 0, 0, 0); +X right, +Y back, "
                  "+Z up. Twin page frame: x = deck X, y = deck Z, z = 407 - deck Y (407 = slot A1's back edge).",
        "counts": counts, "rows": rows, "slots": _slots(L), "articulation": _articulation(L, pips), "unknown": UNKNOWN,
    }


def ledger(proto_dir=PROTOCOLS) -> dict:
    """The ledger for the protocols in proto_dir, cached per folder: read it, do not change it."""
    return _build(str(pathlib.Path(proto_dir).resolve()))


def build(proto_dir=PROTOCOLS) -> dict:
    """The ledger for the protocols in proto_dir (a fresh copy)."""
    return json.loads(json.dumps(ledger(proto_dir)))


@functools.lru_cache(maxsize=4)
def _values(key: str) -> dict:
    return {r["id"]: r["value"] for r in _build(key)["rows"]}


def values(proto_dir=PROTOCOLS) -> dict:
    """{row id: value} for every ledger row."""
    return dict(_values(str(pathlib.Path(proto_dir).resolve())))


def export_geometry(path, proto_dir=PROTOCOLS) -> dict:
    """Write the ledger as JSON (twin/data/geometry.json for the twin page)."""
    g = build(proto_dir)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(g, indent=1, ensure_ascii=True) + "\n")
    return g


PAGE_BLOCK = re.compile(r'(<script type="application/json" id="ledger-values">)(.*?)(</script>)', re.S)


def page_values(html: str) -> dict:
    """The ledger values the twin page carries inline (its <script id="ledger-values"> block)."""
    m = PAGE_BLOCK.search(html)
    if not m:
        raise ValueError("no ledger-values block in the page")
    return json.loads(m.group(2))


KINDS_BLOCK = re.compile(r'<script type="application/json" id="ledger-kinds">(.*?)</script>', re.S)
# the labware rows the page reads for each load name (some exist only for round or square wells, reservoirs, racks)
PAGE_LW_FIELDS = ("x", "y", "z", "corner_x", "corner_y", "corner_z", "a1_x", "a1_y", "bottom", "depth", "diameter",
                  "well_x", "well_y", "pitch_x", "pitch_y", "rows", "center_multi", "tip_length")


def page_labware_ids(html: str, v: dict) -> list[str]:
    """The labware ids the page needs: every PAGE_LW_FIELDS row (and tip overlap and effective length) the ledger
    has for each load name in the page's ledger-kinds block."""
    m = KINDS_BLOCK.search(html)
    out: list[str] = []
    for ln in dict.fromkeys(json.loads(m.group(1)).values() if m else ()):
        out += [f"lw.{ln}.{f}" for f in PAGE_LW_FIELDS if f"lw.{ln}.{f}" in v]
        out += sorted(k for k in v if k.startswith((f"lw.{ln}.overlap.", f"lw.{ln}.effective.")))
    return out


def sync_page(html_path, proto_dir=PROTOCOLS) -> list[str]:
    """Rewrite the page's inline ledger values from the ledger; returns changed, added or dropped ids. Non-labware
    ids stay as they are (current values); labware ids follow the page's ledger-kinds block, so a new load name
    needs only its kind there."""
    html_path = pathlib.Path(html_path)
    html = html_path.read_text()
    old = page_values(html)
    v = values(proto_dir)
    ids = [k for k in old if not k.startswith("lw.")] + page_labware_ids(html, v)
    missing = [k for k in ids if k not in v]
    if missing:
        raise KeyError(f"page ids not in the ledger: {missing}")
    new = {k: v[k] for k in ids}
    changed = [k for k in dict.fromkeys([*old, *new]) if old.get(k) != new.get(k)]
    body = json.dumps(new, separators=(",", ":"))
    html = PAGE_BLOCK.sub(lambda m: m.group(1) + body + m.group(3), html, count=1)
    html_path.write_text(html)
    return changed
