"""Physical deck and camera check for the 96-well Flex workflows.

Select the workflow before analysis. Seat the matching empty, unlidded plates,
the empty reservoir, the indicated tip racks, and the A3 trash bin. Read plate
and tip labels in person. Load no liquids. This protocol declares the deck
and takes one still. The protocol engine homes the robot at startup. After
that, the command sequence has no tip pickup, pipetting or gantry moves.
"""
from opentrons import protocol_api

metadata = {"protocolName": "Dry deck and camera check (96-well)", "author": "Flex Assay Bench"}
requirements = {"robotType": "Flex", "apiLevel": "2.27"}

WORKFLOWS = {
    "ip1": "IP-One",
    "camp_gs": "cAMP Gs",
    "camp_gi": "cAMP Gi",
    "barr_day1": "Beta-arrestin day 1",
    "barr_day2": "Beta-arrestin day 2",
    "plasma": "Plasma stability",
    "gastric": "Gastric stability",
    "intestinal": "Intestinal stability",
}


def add_parameters(parameters):
    parameters.add_str(
        variable_name="workflow", display_name="Dry-check workflow",
        description="Choose the deck you are verifying.",
        choices=[{"display_name": name, "value": key} for key, name in WORKFLOWS.items()],
        default="ip1",
    )


def deck(workflow):
    reservoir = "nest_12_reservoir_15ml"
    deep = "nest_96_wellplate_2ml_deep"
    flat = "corning_96_wellplate_360ul_flat"
    pcr = "nest_96_wellplate_100ul_pcr_full_skirt"
    tips50 = "opentrons_flex_96_filtertiprack_50ul"
    tips200 = "opentrons_flex_96_filtertiprack_200ul"
    tips1000 = "opentrons_flex_96_filtertiprack_1000ul"
    if workflow in ("plasma", "gastric", "intestinal"):
        return {"A2": tips200, "B2": "nest_96_wellplate_200ul_flat", "B3": tips200,
                "C2": deep, "D2": reservoir}
    slots = {"B1": tips200, "B2": flat, "C1": tips200, "D2": reservoir}
    if workflow == "barr_day1":
        return slots
    slots.update(A1=tips50, A2=tips50, C2=deep, D1=pcr)
    if workflow == "barr_day2":
        return slots
    slots["B3"] = flat
    if workflow == "ip1":
        slots["C3"] = tips1000
    else:
        slots["C1"] = tips1000
    return slots


def run(ctx: protocol_api.ProtocolContext):
    workflow = ctx.params.workflow
    ctx.comment(f"Dry deck check for {WORKFLOWS[workflow]}. Empty plates and reservoir.")
    for slot, labware in sorted(deck(workflow).items()):
        ctx.load_labware(labware, slot)
    ctx.load_trash_bin("A3")
    ctx.load_instrument("flex_8channel_1000", "left")
    ctx.capture_image(home_before=False, filename=f"dry-deck-{workflow}")
    ctx.comment("Check the saved deck image against the on-site rack and plate labels. Record the run ID.")
