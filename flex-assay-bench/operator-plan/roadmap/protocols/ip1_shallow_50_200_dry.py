"""Camera-only deck rehearsal for an IP-One deep-stock to shallow-plate layout.

Place full 50 \u00b5L Flex filter-tip racks in A1 and A2 and one full 200 \u00b5L
Flex filter-tip rack in C1. Keep B1 empty. Load empty, unlidded vessels. Match the shallow-plate selection to the label
on both the C2 dilution plate and B2 assay plate. The optional B3 standards
plate uses the same definition. The Flex homes on startup and takes one deck
image. This protocol does not pick up tips or transfer liquid.
"""
from opentrons import protocol_api

metadata = {
    "protocolName": "Dry deck and camera | IP-One shallow | 50 + 200 uL tips",
    "author": "Flex Assay Bench",
    "description": "Mixed-tip dry layout with deep stock at D1, dilution at C2, and assay plate at B2.",
}
requirements = {"robotType": "Flex", "apiLevel": "2.27"}

SHALLOW_PLATES = {
    "nest200": "nest_96_wellplate_200ul_flat",
    "corning360": "corning_96_wellplate_360ul_flat",
}


def add_parameters(parameters):
    parameters.add_str(
        variable_name="shallow_plate",
        display_name="Shallow plate type",
        description="Match the printed plate label for C2, B2, and optional B3.",
        choices=[
            {"display_name": "NEST 200 \u00b5L flat", "value": "nest200"},
            {"display_name": "Corning 360 \u00b5L flat", "value": "corning360"},
        ],
        default="nest200",
    )
    parameters.add_bool(
        variable_name="standards_plate",
        display_name="Add B3 standards plate",
        description="Include a third matching empty shallow plate in B3.",
        default=False,
    )


def run(ctx: protocol_api.ProtocolContext):
    plate_type = SHALLOW_PLATES[ctx.params.shallow_plate]
    ctx.load_trash_bin("A3")
    for slot in ("A1", "A2"):
        ctx.load_labware("opentrons_flex_96_filtertiprack_50ul", slot)
    ctx.load_labware("opentrons_flex_96_filtertiprack_200ul", "C1")
    ctx.load_labware("nest_96_wellplate_2ml_deep", "D1", label="Empty stock plate")
    ctx.load_labware(plate_type, "C2", label="Empty dilution plate")
    ctx.load_labware(plate_type, "B2", label="Empty assay plate")
    if ctx.params.standards_plate:
        ctx.load_labware(plate_type, "B3", label="Empty standards plate")
    ctx.load_labware("nest_12_reservoir_15ml", "D2", label="Empty reservoir")
    ctx.load_instrument("flex_8channel_1000", mount="left")
    ctx.capture_image(home_before=False, filename="ip1-shallow-50-200-dry")
    ctx.comment("Save the run ID and deck still with the on-site label and seating check.")
