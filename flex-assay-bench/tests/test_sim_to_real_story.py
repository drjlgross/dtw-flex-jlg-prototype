"""The numbers written into the sim-to-real page's story agree with its data file."""
from __future__ import annotations

import json
import math
import pathlib
import re
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "sim-to-real" / "index.html"
DATA = ROOT / "sim-to-real" / "twin-data.json"


def _clock(seconds: float) -> str:
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{(hours % 12) or 12}:{minutes:02d} {'AM' if hours < 12 else 'PM'}"


def _mp4_seconds(path: pathlib.Path) -> float:
    """Length of an MP4 from its movie header."""
    raw = path.read_bytes()
    at = raw.index(b"mvhd") + 4
    if raw[at] == 1:
        scale, units = struct.unpack(">IQ", raw[at + 20:at + 32])
    else:
        scale, units = struct.unpack(">II", raw[at + 12:at + 20])
    return units / scale


def test_story_numbers_match_the_data():
    page = PAGE.read_text(encoding="ascii")
    story = re.sub(r"<[^>]+>", " ", re.search(r'<ol class="story".*?</ol>', page, re.S).group(0))
    rows = json.loads(DATA.read_text())
    meta = rows[0]
    flex = sorted((r for r in rows[1:] if r["kind"] == "flex"), key=lambda r: r["t0s"])

    ran = sum(r["compare"]["real"] for r in flex)
    assert ran == sum(r["compare"]["matched"] for r in flex)
    assert f"All {ran:,} commands in the Flex's logs matched" in story

    protocols = {r["workflow"] for r in flex}
    assert f"logged {len(flex)} runs of {len(protocols)} protocols with dye and water" in story
    last = max(r["t0s"] + r["seconds"] for r in flex)
    assert f"From {_clock(flex[0]['t0s'])} to {_clock(last)} the Flex logged" in story

    ip1 = [r for r in flex if r["workflow"] == "ip1"]
    rest = flex[len(ip1):]
    assert all(r["workflow"] == "ip1" for r in flex[:len(ip1)])          # IP-One ran first
    ip1_done = [r for r in ip1 if r["status"] == "succeeded"]
    assert f"IP-One took {len(ip1)} runs: {len(ip1) - len(ip1_done)} stopped early and {len(ip1_done)} finished" in story
    assert all(r["status"] == "succeeded" for r in rest)
    assert f"the last {len(rest)} runs all finished" in story
    done = [r for r in flex if r["status"] == "succeeded"]
    assert done[0] is ip1_done[0]
    first_done = round((done[0]["t0s"] + done[0]["seconds"] - flex[0]["t0s"]) / 60)
    assert f"the first of them {first_done} minutes after the first start" in story

    # one clean pass: the last finished run of each protocol, and both days of beta-arrestin
    one_pass = {(r["workflow"], r["variant"] if r["workflow"] == "barr" else ""): r["seconds"] for r in done}
    assert len(one_pass) == len(protocols) + 1
    assert f"A clean pass of all {len(protocols)} is about {round(sum(one_pass.values()) / 60)} minutes of robot time" in story

    # the twin's time model: each finished run is predicted from the other runs
    worst = max(abs(r["timing"]["predicted_motion"] - r["timing"]["actual_motion"]) / r["timing"]["actual_motion"]
                for r in done)
    assert f"predicts each finished run's motion time within {math.ceil(worst * 100)}%" in story
    unrun = [r for r in rows[1:] if r["kind"] == "sim"]
    assert {r["workflow"] for r in unrun} == {"gastric", "intestinal"}
    assert f"the twins of the {len(unrun)} stability protocols that have not run yet" in story

    sim_only = [w["label"] for w in meta["workflows"] if w["id"] not in protocols]
    assert sim_only == ["cAMP Gi", "Gastric stability", "Intestinal stability"]
    lede = re.search(r'<p class="lede">(.*?)</p>', page, re.S).group(1)
    assert f"then ran {len(protocols)} of the {len(meta['workflows'])} protocols on a real Opentrons Flex" in lede
    assert "cAMP Gi and the gastric and intestinal stability protocols stayed in simulation" in story

    # the page splits the logged commands into those that move the robot and setup entries
    moves = set(re.search(r"const MOVES = new Set\(\[(.*?)\]\)", page).group(1).replace("'", "").split(", "))
    setup = {"loadLabware", "loadPipette", "loadLiquid", "comment", "waitForResume", "createTimer", "waitForTasks"}
    logged = [s["o"] for r in flex for s in r["steps"] if s.get("t") and s["t"][0] is not None and s["st"] != "not run"]
    assert len(logged) == ran and set(logged) <= moves | setup and moves <= set(logged)
    assert "setup declarations, comments, pauses and timers" in page

    assert "11-point, threefold" in ip1[0]["protocol"]["about"]
    assert "11-point, threefold IP-One series" in page

    # the footage panel names only runs that both cameras filmed
    filmed = {r["key"] for r in flex if (r.get("camera") or {}).get("gopro_file")}
    table = re.search(r"const FOOTAGE = \{(.*?)\};", page, re.S).group(1)
    assert set(re.findall(r"^\s+'?([0-9a-f]{8})'?: \['", table, re.M)) == filmed
    clips = re.findall(r"^\s+'?[0-9a-f]{8}'?: \['([a-z0-9-]+)'", table, re.M)
    assert len(clips) == len(filmed)
    assert {p.name for p in (ROOT / "sim-to-real" / "footage").glob("*.mp4")} == {f"{c}.mp4" for c in clips}
    # each clip is as long as the stretches of run time the table says it keeps, at 8x
    for clip, kept in re.findall(r"^\s+'?[0-9a-f]{8}'?: \['([a-z0-9-]+)', (\[\[.*?\]\])\]", table, re.M):
        seconds = _mp4_seconds(ROOT / "sim-to-real" / "footage" / f"{clip}.mp4")
        assert abs(seconds - sum(b - a for a, b in json.loads(kept)) / 8) < 0.05, clip
    assert "the deck camera's view of those 5" in page       # the clips are the deck camera only
    assert f"How the {len(filmed)} runs filmed by both cameras were started" in page
    assert f"The {len(filmed)} runs filmed by both cameras were started from Python through PyLabRobot" in story
    cameras = sum(1 for r in flex if r.get("camera"))
    assert f"deck camera recorded {cameras} runs, and {len(filmed)} of them also have a GoPro view" in page

    tags = re.findall(r'<meta (?:name|property)="(?:description|og:description|og:title)" content="([^"]+)"', page)
    assert len(tags) == 3 and all(f"{ran:,}" in tag for tag in tags)
    assert all(f"{len(flex)} dye and water runs of {len(protocols)} " in tag for tag in tags[:1] + tags[2:])
