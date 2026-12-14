"""Shared fixtures for the flexbench tests.

Plans are cheap to build (a few ms), so every fixture builds a fresh one: no
test can see another test's edits to a plan dict.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:   # run from a checkout without installing the package
    sys.path.insert(0, str(ROOT))

from flexbench.design import Config, build  # noqa: E402

DYE_LAYOUTS = ("plate", "deep_well")
# every assay plan the bench supports: (assay, plate format, pipette)
ASSAY_SPECS = [
    ("ip1", "96", "p1000"), ("ip1", "384", "p50"),
    ("camp_gs", "96", "p1000"), ("camp_gs", "384", "p50"),
    ("camp_gi", "96", "p1000"), ("camp_gi", "384", "p50"),
    ("barr", "96", "p1000"),
]


def pytest_configure(config):
    # also registered in pyproject.toml; repeated here so a bare checkout still knows it
    config.addinivalue_line("markers", "slow: runs opentrons_simulate or takes more than a few seconds")


@pytest.fixture(scope="session")
def root() -> pathlib.Path:
    return ROOT


def dye_plan_for(layout: str) -> dict:
    return build(Config(assay="dye", dye_layout=layout))


@pytest.fixture
def dye_plan() -> dict:
    """The dye plan: dye diluted straight in the 96-well plate."""
    return dye_plan_for("plate")


@pytest.fixture
def dye_deep_plan() -> dict:
    """The alternative: deep-well dilution, then a 100 uL stamp into the read plate."""
    return dye_plan_for("deep_well")


@pytest.fixture(params=DYE_LAYOUTS)
def any_dye_plan(request) -> dict:
    return dye_plan_for(request.param)
