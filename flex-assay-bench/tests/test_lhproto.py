"""Liquid-class protocols: the strokes the twin ran, every parameter explicit, inside the envelope.

Fast tests render without opentrons_simulate; the slow test runs it (about 5 s per file, local only).
"""
from __future__ import annotations

import ast
import json
import re

import pytest

from flexbench import lhmodel as M
from flexbench import lhproto as P

DYE = M.Task("dilution", "dye", 100.0, "plate96", fold=2.0, points=11)
UNI_DEEP = M.Task("uniform", "water", 500.0, "deep96")


def strokes_of(src: str) -> list:
    m = re.search(r'STROKES = json\.loads\(r"""(.*?)"""\)', src, re.S)
    return json.loads(m.group(1))


def test_render_is_valid_python_with_the_api_level_and_author():
    src = P.render(DYE, M.EXPERT(DYE))
    ast.parse(src)
    assert '"apiLevel": "2.20"' in src and '"robotType": "Flex"' in src
    assert '"author": "Di Hu"' in src
    assert "flex_8channel_1000" in src
    assert "NOT yet run on a robot" in src
    assert "SIMULATED" in src                       # the time estimate is labelled
    assert src.isascii()


def test_protocol_runs_exactly_the_planned_strokes():
    lc = M.EXPERT(DYE)
    src = P.render(DYE, lc)
    got = strokes_of(src)
    plan = M.plan_strokes(DYE, lc)["strokes"]
    assert len(got) == len(plan)
    for g, p in zip(got, plan):
        assert g["vol"] == p["vol"] and g["push_out_ul"] == p["push_out_ul"]
        assert g["lc"]["asp_z_mm"] == p["lc"]["asp_z_mm"] and g["lc"]["disp_z_mm"] == p["lc"]["disp_z_mm"]
        assert g["src"]["well"] == f"A{p['src']['col']}" and g["dst"]["well"] == f"A{p['dst']['col']}"
        assert g["mix_after"] == p["mix_after"]


def test_every_setting_is_explicit_in_the_executor():
    src = P.render(UNI_DEEP, M.EXPERT(UNI_DEEP).replace(prewet_cycles=1, delay_s=0.5, air_gap_ul=5.0,
                                                        touch_tip=True))
    for call in ("flow_rate.aspirate", "flow_rate.dispense", "push_out=s[\"push_out_ul\"]", "ctx.delay",
                 "pip.air_gap", "touch_tip(dst, radius=1.0, v_offset=-1.0, speed=60.0)", "push_out=0"):
        assert call in src
    assert "pip.mix(" not in src                    # mixes are explicit pairs with push-out 0


def test_refuses_settings_outside_the_envelope():
    with pytest.raises(ValueError, match="envelope"):
        P.render(DYE, M.EXPERT(DYE).replace(blowout_frac=0.5))


def test_reservoir_columns_split_when_one_is_not_enough():
    src = P.render(UNI_DEEP, M.EXPERT(UNI_DEEP))
    loads = re.findall(r"#   res12 (A\d+): .* -- (\d+) uL", src)
    assert len(loads) >= 4 and all(float(v) <= 13500 for _, v in loads)


@pytest.mark.slow
def test_opentrons_simulate_passes(tmp_path):
    cases = [(DYE, M.EXPERT(DYE)),
             (UNI_DEEP, M.EXPERT(UNI_DEEP).replace(prewet_cycles=1, delay_s=0.5, air_gap_ul=5.0, touch_tip=True,
                                                   mix_cycles=2, mix_frac=0.3, blowout_frac=0.05)),
             (M.Task("uniform", "cells", 100.0, "plate96", base_ul=50.0), None)]
    for i, (task, lc) in enumerate(cases):
        lc = lc or M.EXPERT(task)
        r = P.write(task, lc, tmp_path / f"case{i}.py")
        assert r["ot_ok"] is True, r["ot_sim"]
        assert "opentrons_simulate passed" in (tmp_path / f"case{i}.py").read_text()
