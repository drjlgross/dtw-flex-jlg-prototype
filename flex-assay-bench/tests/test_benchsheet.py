"""The dye bench sheet: every number on it comes from the dye plans, the hand standard
gives the plan's fractions, every hand volume (mixing included) is pipettable, the protocol
files are checked against the plans, the printed photo and ingest commands run as printed
on a synthetic photo, and the page is plain ASCII in the house style."""
from __future__ import annotations

import html
import html.parser
import pathlib
import json
import re
import shlex
import shutil
import struct
from fractions import Fraction

import numpy as np
import pytest

from flexbench import benchsheet as B
from flexbench import ingest
from flexbench.__main__ import main as flexbench_cli
from flexbench.design import Config, build
from flexbench.render_flex import EXECUTOR

ROOT = pathlib.Path(__file__).resolve().parent.parent
MU = "\u00b5"   # what &micro; decodes to


def plan_for(layout: str, **kw) -> dict:
    return build(Config(assay="dye", dye_layout=layout, **kw))


@pytest.fixture(scope="module")
def sheet() -> dict:
    return B.sheet()


@pytest.fixture(scope="module")
def page(sheet) -> str:
    return B.render(sheet)


class _Tables(html.parser.HTMLParser):
    """Every table that has an id, as rows of cell text (entities decoded)."""

    def __init__(self):
        super().__init__()
        self.tables: dict[str, list[list[str]]] = {}
        self._id = self._row = self._cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table" and a.get("id"):
            self._id = a["id"]
            self.tables[self._id] = []
        elif tag == "tr" and self._id:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[self._id].append(self._row)
            self._row = None
        elif tag == "table":
            self._id = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def tables(page: str) -> dict:
    p = _Tables()
    p.feed(page)
    return p.tables


BLOCK = re.compile(r"</?(p|li|ol|ul|tr|td|th|table|h\d|br|pre|section|div|main|title)\b[^>]*>")


def text(fragment: str) -> str:
    """Visible text of an HTML fragment: block tags become spaces, inline tags vanish,
    entities decoded, whitespace collapsed."""
    s = re.sub(r"<style>.*?</style>", " ", fragment, flags=re.S)
    s = re.sub(r"<[^>]+>", "", BLOCK.sub(" ", s))
    return " ".join(html.unescape(s).split())


def run_section(page: str, layout: str) -> str:
    m = re.search(rf'<section id="run-{layout}">(.*?)</section>', page, flags=re.S)
    assert m, f"no run section for {layout}"
    return m.group(1)


def uL(v: float) -> str:
    """A plan volume as the page should print it."""
    return f"{v:,.0f} {MU}L" if float(v).is_integer() else f"{v:,.1f} {MU}L"


def parse_uL(cell: str) -> tuple[float, str | None]:
    """'1,400 uL' -> (1400.0, None); '160 uL D' -> (160.0, 'D')."""
    m = re.fullmatch(rf"([\d,]+(?:\.\d+)?) {MU}L(?: (\w+))?", cell)
    assert m, cell
    return float(m.group(1).replace(",", "")), m.group(2)


# ----------------------------------------------------------------------------- numbers from the plans
@pytest.mark.parametrize("layout", B.LAYOUTS)
def test_reservoir_volumes_equal_the_plan(page, layout):
    plan = plan_for(layout)
    rows = {r[0]: r for r in tables(page)[f"res-{layout}"][1:]}
    assert set(rows) == set(plan["reservoir"]) | set(plan["reservoir_empty"])
    for w, r in plan["reservoir"].items():
        assert r["load_uL"] == plan["reservoir_load_uL"][w]
        assert rows[w][2] == uL(plan["reservoir_load_uL"][w]), w
    for w in plan["reservoir_empty"]:
        assert rows[w][1] == "leave empty (waste)" and rows[w][2] == uL(0)


@pytest.mark.parametrize("layout", B.LAYOUTS)
def test_tips_and_run_time_equal_the_plan(page, layout):
    plan = plan_for(layout)
    n = B.LAYOUTS.index(layout) + 1
    t = text(run_section(page, layout))
    cols = sum(plan["tip_columns"].values())
    racks = [r["slot"] for r in plan["tip_racks"]]
    assert f"Tips: {cols} columns = {cols * 8} tips" in t
    assert f"{len(racks)} full rack{'s' if len(racks) > 1 else ''} in {' and '.join(racks)}." in t
    sec = plan["robot_seconds_nominal"]
    assert f"about {sec / 60:.1f} min of robot motion ({sec:.0f} s" in t
    assert len(re.findall(r"min of robot motion", t)) == 1
    top = text(page[:page.index('id="s1"')])
    assert re.search(rf"Run {n}: [^.]*, about {sec / 60:.1f} min\.", top)


@pytest.mark.parametrize("layout", B.LAYOUTS)
def test_deck_grid_equals_the_plan(page, layout):
    plan = plan_for(layout)
    grid = {}
    for row in tables(page)[f"deck-{layout}"]:
        for cell in row:
            slot, _, what = cell.partition(" ")
            grid[slot] = what
    assert sorted(grid) == sorted(f"{r}{c}" for r in "ABCD" for c in (1, 2, 3))
    want = {plan["deck"]["trash"]: "Trash", plan["deck"]["reservoir"]: "RES",
            plan["deck"]["read"]: f"READ {B.LAYOUTS.index(layout) + 1}"}
    if "dilution" in plan["deck"]:
        want[plan["deck"]["dilution"]] = "DW"
    for r in plan["tip_racks"]:
        want[r["slot"]] = "Tips"
    assert {s: w for s, w in grid.items() if w} == want


@pytest.mark.parametrize("layout", B.LAYOUTS)
def test_steps_are_the_plan_ops_in_order(page, layout):
    plan = plan_for(layout)
    m = re.search(rf'<ol[^>]* id="steps-{layout}">(.*?)</ol>', page, flags=re.S)
    assert m, "no step list"
    items = [text(li) for li in re.findall(r"<li>(.*?)</li>", m.group(1), flags=re.S)]
    assert len(items) == len(plan["ops"])
    for li, op in zip(items, plan["ops"]):
        assert li.startswith(op["id"] + " "), li
        assert (op["note"] if op["op"] == "group" else op["text"]) in li
        if op["op"] == "group":
            for tr in op["transfers"]:
                assert f"{tr['vol']:g} {MU}L" in li


def test_intro_numbers_come_from_the_plan(page):
    pred = ingest.predicted(plan_for("plate"))
    t = text(page[page.index('id="s1"'):page.index('id="s2"')])
    rows = len({w[0] for w in pred["dose_fraction"]})
    assert f"{pred['n_levels']}-point, {pred['fold']:g}-fold serial dilution" in t
    assert f"{rows} replicate rows" in t
    assert f"water blank in column {sorted({int(w[1:]) for w in pred['blank_wells']})[0]}" in t
    assert f"{uL(pred['read_volume_uL'])} in every well" in t
    top, bottom = B.frac(pred["top_fraction"]), B.frac(pred["bottom_fraction"])
    assert f"from {top} down to {bottom} of the dye stock" in t
    assert float(Fraction(top)) == pred["top_fraction"] and float(Fraction(bottom)) == pred["bottom_fraction"]


# ----------------------------------------------------------------------------- hand standard and dye stock
def test_one_standard_serves_both_runs():
    assert plan_for("plate")["hand_standard"] == plan_for("deep_well")["hand_standard"]


def test_std_recipe_on_the_page_gives_the_plan_fractions(page):
    plan = plan_for("plate")
    strength, wells = {"D": 1.0}, {}
    for tube, well, water, then, shown in tables(page)["std-levels"][1:]:
        if tube == "blank":
            assert parse_uL(water)[0] == plan["volumes_uL"]["final"]
            continue
        w, _ = parse_uL(water)
        v, src = parse_uL(then)
        strength[tube] = strength[src] * v / (v + w)          # I must be listed before the tubes that use it
        assert float(Fraction(shown)) == pytest.approx(strength[tube], rel=0.01)
        if tube.startswith("S"):
            wells[well] = strength[tube]
    want = {s["well"]: s["fraction_of_stock"] for s in plan["hand_standard"]}
    assert set(wells) == set(want)
    for w, f in want.items():
        assert abs(wells[w] - f) / f < 0.01, (w, wells[w], f)


def test_every_hand_volume_is_at_least_2_uL(page, sheet):
    vols = []
    for tube, _well, water, then, _shown in tables(page)["std-levels"][1:]:
        vols.append(parse_uL(water)[0])
        if tube != "blank":
            vols.append(parse_uL(then)[0])
    assert min(vols) >= 2.0
    hv = B.hand_volumes(sheet["recipe"], sheet["check"])
    assert min(hv) >= 2.0 and min(hv) >= B.MIN_HAND_UL
    assert sheet["pipettes"] == B.hand_pipettes(hv)


def test_std_tubes_hold_enough_for_the_well(sheet):
    rec = sheet["recipe"]
    for x in rec["levels"]:
        assert x["dye_uL"] + x["water_uL"] == pytest.approx(rec["level_uL"])
        assert rec["level_uL"] >= 2 * rec["well_uL"]
    inter = rec["intermediate"]
    assert inter["total_uL"] >= inter["drawn_uL"]
    assert inter["dye_uL"] / (inter["dye_uL"] + inter["water_uL"]) == pytest.approx(inter["fraction"])
    assert rec["blank"]["well"] not in {x["well"] for x in rec["levels"]}


def test_recipe_handles_another_top_fraction():
    plan = plan_for("plate", dye_top_fraction=0.4)
    rec = B.standard_recipe(plan)
    f_i = rec["intermediate"]["fraction"] if rec["intermediate"] else None
    for x in rec["levels"]:
        src = 1.0 if x["from"] == "D" else f_i
        got = src * x["dye_uL"] / (x["dye_uL"] + x["water_uL"])
        assert abs(got - x["fraction"]) / x["fraction"] < 0.01
        assert min(x["dye_uL"], x["water_uL"]) >= 2.0


def test_recipe_keeps_the_strongest_pale_level_on_d_when_one_intermediate_cannot_serve_all():
    rec = B.standard_recipe(plan_for("plate", dye_top_fraction=0.4))
    on_d = [x for x in rec["levels"] if x["from"] == "D"]
    assert min(x["dye_uL"] for x in on_d) < B.MIN_HAND_UL          # 16 uL of D for 1/25 of the stock
    assert min(x["dye_uL"] for x in on_d) >= B.FLOOR_UL
    assert all(x["dye_uL"] >= B.MIN_HAND_UL for x in rec["levels"] if x["from"] == "I")


def test_recipe_refuses_when_one_intermediate_is_not_enough():
    # 200 uL tubes: 1/16 stays on D (12.5 uL), then 1/32 would need 6.25 uL of D, under a 10 uL floor
    with pytest.raises(ValueError):
        B.standard_recipe(plan_for("plate"), level_ul=200.0, min_ul=20.0, floor_ul=10.0)
    assert B.standard_recipe(plan_for("plate"), level_ul=200.0, min_ul=20.0)["intermediate"]


def test_dye_stock_covers_both_runs_and_the_standard(page, sheet):
    rows = {r[0]: parse_uL(r[1])[0] for r in tables(page)["stock"][1:]}
    for i, layout in enumerate(B.LAYOUTS):
        plan = plan_for(layout)
        dye = [w for w, r in plan["reservoir"].items() if r["contents"].startswith("dye")]
        assert len(dye) == 1
        assert rows[f"Run {i + 1}: RES {dye[0]}"] == plan["reservoir_load_uL"][dye[0]]
    std_rows = [k for k in rows if k.startswith("STD")]
    assert len(std_rows) == 1
    from_d = sum(parse_uL(r[3])[0] for r in tables(page)["std-levels"][1:]
                 if r[0] != "blank" and parse_uL(r[3])[1] == "D")
    assert rows[std_rows[0]] == pytest.approx(from_d) == sheet["recipe"]["stock_uL"]
    need = rows.pop("The plans need")
    assert need == pytest.approx(sum(rows.values()))
    make = sheet["budget"]["make_uL"]
    assert make >= B.STOCK_MARGIN * need and make % B.STOCK_ROUND_UL == 0
    assert f"Make {make / 1000:g} mL" in text(page)


def test_strength_check_is_the_robots_top_level(page, sheet):
    plan = plan_for("plate")
    chk = sheet["check"]
    assert chk["dye_uL"] + chk["water_uL"] == plan["volumes_uL"]["final"]
    assert chk["dye_uL"] / plan["volumes_uL"]["final"] == plan["config"]["dye_top_fraction"]
    assert f"{uL(chk['water_uL'])} water, then {uL(chk['dye_uL'])} D" in text(page)
    assert f"about {B.PEAK_NM} nm" in text(page)
    assert "check again in a fresh well" in text(page)


def test_every_hand_volume_has_a_hand_pipette(sheet):
    hv = B.hand_volumes(sheet["recipe"], sheet["check"])
    for v in hv:
        assert any(lo <= v <= hi for _name, lo, hi in B.HAND_PIPETTES), v
    assert max(hv) <= 1000.0


def test_hand_mixing_states_a_volume_a_tube_can_take(page, sheet):
    """'Mix' after a 20 uL draw is only as good as the mixing volume: each hand mix names one, about half
    the liquid, inside a hand pipette's range."""
    rec, chk, inter = sheet["recipe"], sheet["check"], sheet["recipe"]["intermediate"]
    for mix, total in ((rec["mix_uL"], rec["level_uL"]), (chk["mix_uL"], chk["dye_uL"] + chk["water_uL"]),
                       (inter["mix_uL"], inter["total_uL"])):
        assert 0.4 * total <= mix <= 0.6 * total, (mix, total)
        assert any(lo <= mix <= hi for _n, lo, hi in B.HAND_PIPETTES)
    t = text(page)
    hand_mixes = re.findall(rf"Mix(?: each)?: pipette up and down {B.MIX_TIMES}x at ([\d,]+) {MU}L", t)
    assert sorted(float(v.replace(",", "")) for v in hand_mixes) == sorted(
        [chk["mix_uL"], inter["mix_uL"], rec["mix_uL"]])
    assert "(pipette up and down" not in t          # no mix without a volume


def test_water_budget_adds_up(page, sheet):
    wat = sheet["water"]
    assert wat["total_uL"] == pytest.approx(sum(v for _w, v in wat["items"]))
    assert wat["have_uL"] >= B.WATER_MARGIN * wat["total_uL"]
    for i, layout in enumerate(B.LAYOUTS):
        plan = plan_for(layout)
        w = next(w for w, r in plan["reservoir"].items() if r["contents"] == "water")
        assert (f"Run {i + 1}: RES {w}", plan["reservoir_load_uL"][w]) in wat["items"]
    assert f"Have {wat['have_uL'] / 1000:g} mL ready" in text(page)


def test_lids_off_and_reservoir_the_right_way_round(page):
    """A tip-rack lid left on crashes the first pick-up; a turned RES swaps water (A1) and waste (A12)."""
    start = text(page[page.index("Start each run the same way"):re.search(r"The \d+ parameters", page).start()])
    assert "every lid off" in start and "RES with trough A1 on the left" in start
    for layout in B.LAYOUTS:
        t = text(run_section(page, layout))
        assert "Every lid off." in t and "RES with trough A1 on the left" in t


def test_start_of_run_steps_are_in_order(page):
    m = re.search(r"<h3>Start each run the same way</h3><ol>(.*?)</ol>", page, flags=re.S)
    t = text(m.group(1))
    order = ["import the run's protocol file", "Parameters", "Run Labware Position Check", "Fill RES",
             "Video rolling", "PRACTICE", "REAL", "press start", "Write down the clock time", "At the pause",
             "READ off the deck", "top-down photo beside STD", "then Resume", "Save the run log"]
    at = [t.index(s) for s in order]
    assert at == sorted(at), [s for s, i in zip(order, at)]


# ----------------------------------------------------------------------------- protocol files
@pytest.mark.parametrize("layout", B.LAYOUTS)
def test_protocol_files_run_what_the_sheet_says(layout):
    path = B.protocol_path(layout)
    assert path.name == {"plate": "dye_96_p1000.py", "deep_well": "dye_96_p1000_deepwell.py"}[layout]
    proto = B.read_protocol(path)
    assert B.check_protocol(plan_for(layout), proto) == [], "re-render: python -m flexbench render-all"
    assert proto["status"] and "opentrons_simulate" in proto["status"]


def test_runtime_parameters_are_read_from_the_protocol(sheet, page):
    params = {p["variable_name"]: p for p in sheet["params"]}
    assert set(params) == {"mount", "dry_run", "lift_mm"}
    assert params["lift_mm"]["default"] == 0.0 and params["lift_mm"]["maximum"] == 3.0
    assert params["mount"]["default"] == "left"
    assert [c["value"] for c in params["mount"]["choices"]] == ["left", "right"]
    assert params["dry_run"]["default"] is False
    t = text(page)
    assert f"{params['mount']['display_name']} (mount): Left or Right, default Left" in t
    assert f"{params['dry_run']['display_name']} (dry_run): default Off. Leave it Off." in t
    assert f"{params['lift_mm']['display_name']} (lift_mm): default 0.0 mm, at most 3.0 mm." in t
    # the sheet's account of dry_run rests on this code, and on 1 pause at the very end
    assert re.search(r'if dry:\s+ctx\.comment\("\[skip pauses\] " \+ op\["text"\]\)\s+else:\s+'
                     r'ctx\.pause\(op\["text"\]\)', EXECUTOR)
    for r in sheet["runs"]:
        assert r["pauses"] == 1 and r["pause_last"]


def test_a_changed_protocol_file_says_stop(tmp_path):
    for layout in B.LAYOUTS:
        shutil.copy(B.protocol_path(layout), tmp_path / B.protocol_path(layout).name)
    f = tmp_path / B.protocol_path("plate").name
    src = f.read_text()
    assert src.count("10200.0") == 1 and src.count('"note":"column 11 -> 10"') == 1
    f.write_text(src.replace("10200.0", "9000.0").replace('"note":"column 11 -> 10"', '"note":"column 11 -> 9"'))
    problems = B.check_protocol(plan_for("plate"), B.read_protocol(f))
    assert "reservoir loads" in problems and "steps" in problems
    sh = B.sheet(tmp_path)
    assert sh["runs"][0]["problems"] and not sh["runs"][1]["problems"]
    assert "<b>STOP.</b>" in B.render(sh)
    assert B.main(["--out", str(tmp_path / "sheet.html"), "--protocols", str(tmp_path)]) == 1


def test_missing_protocol_files_say_stop(tmp_path):
    sh = B.sheet(tmp_path)
    assert all(r["problems"] == ["protocol file not found"] for r in sh["runs"])
    assert "<b>STOP.</b>" in B.render(sh)


# ----------------------------------------------------------------------------- the page itself
def test_sections_in_the_asked_order(page):
    assert re.findall(r'<h2 id="(s\d)">', page) == [f"s{i}" for i in range(1, 8)]
    run1, run2 = (page.index(f'<section id="run-{lay}">') for lay in B.LAYOUTS)
    assert page.index('id="s2"') < run1 < run2 < page.index('id="s3"')


def test_page_is_ascii_with_named_entities_only(page):
    page.encode("ascii")
    assert set(re.findall(r"&(#?\w+);", page)) <= {"micro", "amp", "lt", "gt", "quot"}
    assert not re.search(r"\s--\s", text(page))
    assert "uL" not in text(page)          # volumes read as micro-litres on the page


def test_page_is_self_contained_type_only(page):
    for tag in ("<script", "<img", "<svg", "<link", "<iframe", "<canvas"):
        assert tag not in page
    assert not re.search(r"\bsrc=", page)
    assert re.findall(r'\bhref="([^"]*)"', page) == [B.COMPARISON_GUIDE]
    assert 'name="viewport"' in page and "max-width:720px" in page and "font-size:16px" in page
    assert '"Helvetica Neue",Helvetica,Arial' in page and "font-weight:300" in page and "@media print" in page


def test_bench_writing_rules(page):
    t = text(page)
    for must in ("Opentrons App", "Labware Position Check", "PRACTICE", "REAL",
                 f"100 {MU}L dyed-water example", f"comparison guide (80 {MU}L per well)",
                 "READ", "STD", "DW", "RES"):
        assert must in t, must
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", page)       # no email addresses
    assert not re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", t, flags=re.I)
    # every step that combines liquids says mix
    for li in re.findall(r"<li[^>]*>(.*?)</li>", page, flags=re.S):
        lt = text(li)
        if "water" in lt and re.search(r"\b(then|add)\b", lt):
            assert re.search(r"\bmix", lt, flags=re.I), lt


def test_bench_sheet_on_disk_is_current(page):
    path = ROOT / "bench" / "thursday_dye_run.html"
    assert path.exists(), "write it: python -m flexbench.benchsheet"
    assert path.read_text(encoding="ascii") == page, "stale: python -m flexbench.benchsheet"


def test_std_blank_is_the_well_the_photo_tool_reads(sheet, page):
    """The photo tool takes the STD plate's water well from the sheet: same well on both."""
    from flexbench import photo
    assert sheet["recipe"]["blank"]["well"] == photo.STD_BLANK
    assert f"100 {MU}L water into {photo.STD_BLANK}" in text(page)


def test_the_robot_commands_on_the_sheet_parse(page):
    """The robot pull and runs lines are real flexbench commands: parsed here only, never run."""
    import argparse
    from flexbench import robot
    cmds = [html.unescape(c) for c in re.findall(r"<(?:pre|code)>(python -m flexbench robot [^<]*)</(?:pre|code)>",
                                                 page)]
    assert len(cmds) == 2
    ap = argparse.ArgumentParser()
    robot.add_parser(ap.add_subparsers(dest="cmd"))
    got = [ap.parse_args(shlex.split(c)[3:]) for c in cmds]
    assert [(a.cmd, a.robot_cmd, a.host) for a in got] == [("robot", "pull", "IP"), ("robot", "runs", "IP")]
    assert got[0].run == "ID"
    assert "run1.json" in text(page) and "run2.json" in text(page)


def test_laptop_commands_name_the_venv(page):
    """flexbench is not installed into the venv: the commands run from the project folder with it on."""
    assert f"<pre>source {B.VENV}</pre>" in page and B.VENV.startswith(".venv/")
    t = text(page[page.index('id="s5"'):page.index('id="s6"')])
    assert t.index(f"source {B.VENV}") < t.index("python -m flexbench robot pull")


# ----------------------------------------------------------------------------- a synthetic top-down photo
PITCH, WELL_R, WHITE = 36, 13, 235.0          # px between wells, px well radius, bare card level
READ_A1, STD_A1 = (40, 40), (40 + 13 * PITCH, 40)
BLUE = (1.0, 0.4, 0.1)                         # photo absorbance per unit dye fraction in R, G, B


def _xy(origin, row: int, col: int) -> tuple[int, int]:
    return origin[0] + (col - 1) * PITCH, origin[1] + row * PITCH


def _write_bmp(path: pathlib.Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    stride = (w * 3 + 3) // 4 * 4
    rows = np.zeros((h, stride), np.uint8)
    rows[:, : w * 3] = rgb[::-1, :, ::-1].reshape(h, w * 3)      # bottom-up, BGR
    data = rows.tobytes()
    path.write_bytes(struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
                     + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0) + data)


def synthetic_photo(path: pathlib.Path, plan: dict) -> dict:
    """READ (left) and STD (right) on a white card, top-down, A1 top left: wells filled per the plan."""
    img = np.full((360, 40 + 15 * PITCH, 3), WHITE)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]

    def well(xy, f):
        disk = (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= WELL_R ** 2
        img[disk] = [WHITE * 10 ** (-e * f) for e in BLUE]

    for w, m in plan["assay_map"].items():
        well(_xy(READ_A1, "ABCDEFGH".index(w[0]), int(w[1:])), m.get("final_uM") or 0.0)
    for s in plan["hand_standard"]:
        well(_xy(STD_A1, "ABCDEFGH".index(s["well"][0]), int(s["well"][1:])), s["fraction_of_stock"])
    from flexbench import photo
    b = photo.STD_BLANK
    well(_xy(STD_A1, "ABCDEFGH".index(b[0]), int(b[1:])), 0.0)
    _write_bmp(path, np.round(img).astype(np.uint8))
    pt = lambda o, r, c: "%d,%d" % _xy(o, r, c)
    return {"--a1": pt(READ_A1, 0, 1), "--a12": pt(READ_A1, 0, 12), "--h1": pt(READ_A1, 7, 1),
            "--h12": pt(READ_A1, 7, 12), "--std-a1": pt(STD_A1, 0, 1), "--std-h1": pt(STD_A1, 7, 1)}


def test_the_photo_and_compare_commands_on_the_sheet_run(tmp_path, page, sheet):
    """Each photo and ingest command, as printed, runs on a synthetic photo and files named as printed;
    the files the photo line writes are the ones the ingest line reads, and only the columns the sheet
    names as beyond the standard can come out off plan."""
    from flexbench import photo
    photos = [html.unescape(c) for c in re.findall(r"<pre>(python -m flexbench\.photo [^<]*)</pre>", page)]
    ingests = [html.unescape(c) for c in re.findall(r"<pre>(python -m flexbench ingest [^<]*)</pre>", page)]
    assert len(photos) == len(ingests) == len(B.LAYOUTS)
    bey = sheet["beyond"]
    for n, (layout, pcmd, icmd) in enumerate(zip(B.LAYOUTS, photos, ingests), 1):
        pw, iw = shlex.split(pcmd), shlex.split(icmd)
        assert pw[:3] == ["python", "-m", "flexbench.photo"] and iw[:4] == ["python", "-m", "flexbench", "ingest"]
        image, pflags = pw[3], dict(zip(pw[4::2], pw[5::2]))
        iflags = dict(zip(iw[4::2], iw[5::2]))
        assert image == f"PHOTO{n}" and len(pw[4:]) == 2 * len(pflags)
        assert sorted(iflags) == ["--layout", "--out", "--plate", "--run-log", "--standard"]
        assert iflags["--layout"] == layout
        # what the photo line writes is what the ingest line reads, and every run has its own files
        assert (pflags["--out"], pflags["--std-out"]) == (iflags["--plate"], iflags["--standard"])
        named = [v for v in pflags.values() if v != "X,Y"] + [v for k, v in iflags.items() if k != "--layout"]
        assert len(named) == 7 and all(str(n) in v for v in named), named
        plan = plan_for(layout)
        pts = synthetic_photo(tmp_path / f"photo{n}.bmp", plan)
        assert {k for k, v in pflags.items() if v == "X,Y"} == set(pts)
        args = [str(tmp_path / f"photo{n}.bmp")]
        for k, v in pflags.items():
            args += [k, pts[k] if v == "X,Y" else str(tmp_path / v)]
        assert photo.main(args) == 0
        (tmp_path / iflags["--run-log"]).write_text(json.dumps({"data": []}))
        run = ["ingest"]
        for k, v in iflags.items():
            run += [k, v if k == "--layout" else str(tmp_path / v)]
        assert flexbench_cli(run) == 0
        out = json.loads((tmp_path / iflags["--out"] / "sim_to_real.json").read_text())
        off = out["dilution"]["off_by_more_than_1_4_fold"]
        assert {int(w[1:]) for w in off} <= set(bey["cols"]), off
        assert out["dilution"]["fold_median"] == pytest.approx(ingest.predicted(plan)["fold"], rel=0.05)


def test_the_pale_columns_note_comes_from_the_plan(page, sheet):
    """READ columns paler than STD's palest level are named, with their fractions, from the plan."""
    plan = plan_for("plate")
    pred = ingest.predicted(plan)
    palest = min(s["fraction_of_stock"] for s in plan["hand_standard"])
    below = sorted({int(w[1:]) for w, f in pred["dose_fraction"].items() if f < palest})
    inside = sorted({int(w[1:]) for w in pred["dose_fraction"]} - set(below))
    assert sheet["beyond"]["cols"] == below and sheet["beyond"]["inside"] == inside
    fr = sorted(f for w, f in pred["dose_fraction"].items() if int(w[1:]) in below and w[0] == "A")
    tube = next(x["tube"] for x in sheet["recipe"]["levels"] if x["fraction"] == palest)
    t = text(page[page.index('id="s5"'):page.index('id="s6"')])
    assert (f"Columns {below[0]} to {below[-1]} of READ ({B.frac(fr[0])} to {B.frac(fr[-1])} of D) are paler than "
            f"STD's palest level ({tube}, {B.frac(palest)})") in t
    assert f"Judge the robot first on columns {inside[0]} to {inside[-1]}." in t
    # ingest's rule behind the note: a well at or below the blank converts to 0 and counts as off plan
    to_frac, _cal = ingest.calibrate({s["well"]: 2 * s["fraction_of_stock"] for s in plan["hand_standard"]},
                                     {s["well"]: s["fraction_of_stock"] for s in plan["hand_standard"]}, 0.0)
    assert to_frac(0.0) == 0.0


def test_the_pale_columns_note_handles_other_layouts():
    assert B._cols([4]) == "column 4" and B._cols([1, 2, 3], cap=True) == "Columns 1 to 3"
    with pytest.raises(ValueError):
        B._cols([1, 3])
    pred = ingest.predicted(plan_for("plate"))
    wide = dict(plan_for("plate"), hand_standard=[{"well": "A1", "fraction_of_stock": 1 / 4096}])
    assert B.beyond_standard(pred, wide) is None


def test_cli_writes_the_sheet(tmp_path, page):
    out = tmp_path / "sheet.html"
    assert B.main(["--out", str(out)]) == 0
    assert out.read_text(encoding="ascii") == page
