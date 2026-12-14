"""Physical food-dye rehearsal of an 11-point, threefold IP-One-style curve.

Use only water and dilute food dye. Seat two matching, empty, unlidded flat
96-well plates in C2 (dilutions) and B2 (assay). Select their printed model.
On D1, load 500 \u00b5L dilute dye per well in A1:H1 of a NEST 2 mL deep-well
plate. Leave D1 A2:H2 empty for the terminal discard. On D2, load a NEST
12-trough reservoir with water: A1 10 mL, A2 6 mL, A3 and A4 4 mL each.
Use full Flex 50 \u00b5L filter-tip racks in A1 and A2 and one full Flex 200 \u00b5L
filter-tip rack in C1. The left Flex 8-channel 1000 \u00b5L pipette is used.
The trash bin goes in A3. Leave B1 and other undeclared deck slots clear.

Each row is a technical replicate. C2 columns 1 through 11 contain stock
through stock/59049. Column 12 is water. Every C2 well ends at 45 \u00b5L. B2
receives 35 \u00b5L of each level plus 35, 15 and 15 \u00b5L of water and ends at
100 \u00b5L per well. Relative to the loaded dye stock, the expected B2 fractions
are 0.35 / 3**i for i = 0..10, and zero. Mixing on B2 is by dispensing only.
These are target concentrations. Confirm measurements using independent
standards where quantifiable. This protocol makes no biological measurement.

Each pickup uses a fresh column and returns it once to its original position.
The curve uses 12 columns of 200 \u00b5L tips (96 tips). The transfers to B2
and all 35 and 15 \u00b5L additions use 15 columns of 50 \u00b5L tips (120 tips).
Mark the used rack positions after the run.

Every C2 dye column is mixed eight times at 55 \u00b5L per cycle. Each dispense
empties the tip, then requests plunger push-out equal to 15% of that dispense
volume. Push-out is an air displacement setting. The dye/water volumes above
are unchanged. Watch for bubbles during submerged mixing.

Height controls use millimetres. Shallow aspiration, shallow mixing, stock
aspiration, reservoir aspiration and dilution delivery measure up from the
well bottom. Noncontact dispense measures down from the shallow plate rim.
Stock priming also uses the dilution delivery height in the initially empty
C2 first column. Terminal discard uses a fixed 1.2 mm above the D1 bottom.
"""

from opentrons import protocol_api

metadata = {
    "protocolName": "Flexbench IP-One | 8x mix, 15pct | water",
    "author": "Flex Assay Bench",
    "description": "Eleven threefold dye doses plus blank, using two matching shallow plates.",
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
        description="Match the printed plate label for both C2 and B2.",
        choices=[
            {"display_name": "NEST 200 \u00b5L flat", "value": "nest200"},
            {"display_name": "Corning 360 \u00b5L flat", "value": "corning360"},
        ],
        default="nest200",
    )
    heights = (
        ("shallow_asp_mm", "Shallow aspiration", "Height above C2 bottom for dose transfers.", 0.7, 0.5, 0.9),
        ("mix_mm", "Shallow mixing", "Height above C2 bottom for mixing strokes.", 0.8, 0.5, 1.3),
        ("stock_asp_mm", "Deep stock aspiration", "Height above D1 bottom for the stock draw.", 2.0, 1.0, 3.5),
        ("reservoir_asp_mm", "Reservoir aspiration", "Height above D2 bottom for clean water.", 1.0, 0.7, 2.5),
        ("dilution_disp_mm", "Dilution delivery", "Height above C2 bottom for stock and serial additions.", 1.2, 0.7, 1.8),
        ("rim_depth_mm", "Noncontact dispense", "Depth below the rim for noncontact C2 and B2 delivery.", 3.0, 2.0, 5.0),
    )
    for name, label, description, default, low, high in heights:
        parameters.add_float(
            variable_name=name, display_name=label, description=description,
            default=default, minimum=low, maximum=high, unit="mm",
        )


def run(ctx: protocol_api.ProtocolContext):
    shallow = SHALLOW_PLATES[ctx.params.shallow_plate]
    racks_50 = [
        ctx.load_labware("opentrons_flex_96_filtertiprack_50ul", slot)
        for slot in ("A1", "A2")
    ]
    rack_200 = ctx.load_labware("opentrons_flex_96_filtertiprack_200ul", "C1")
    stock = ctx.load_labware("nest_96_wellplate_2ml_deep", "D1", "Dye stock and discard")
    dilution = ctx.load_labware(shallow, "C2", "Threefold dye dilution")
    assay = ctx.load_labware(shallow, "B2", "Assay transfer rehearsal")
    reservoir = ctx.load_labware("nest_12_reservoir_15ml", "D2", "Water surrogates")
    ctx.load_trash_bin("A3")
    pip = ctx.load_instrument("flex_8channel_1000", "left", tip_racks=[*racks_50, rack_200])
    pip.flow_rate.aspirate = 45
    pip.flow_rate.dispense = 65

    dye = ctx.define_liquid("Dilute food dye", "Mock compound stock", "#76449C")
    water = ctx.define_liquid("Water", "Diluent, cell and detection surrogates", "#85BDE4")
    for well in stock.columns()[0]:
        well.load_liquid(dye, 500)
    for trough, volume in zip(reservoir.wells()[:4], (10000, 6000, 4000, 4000)):
        trough.load_liquid(water, volume)

    tips_200 = iter(column[0] for column in rack_200.columns())
    tips_50 = iter(column[0] for rack in racks_50 for column in rack.columns())
    dil = [column[0] for column in dilution.columns()]
    out = [column[0] for column in assay.columns()]

    def transfer_full(volume, source, destination):
        pip.aspirate(volume, source)
        pip.dispense(volume, destination, push_out=volume * 0.15)

    def add_clean_water(tip_column, trough, columns, volume):
        # A dedicated column for one reservoir liquid. Stay clear of all
        # destination surfaces, including when revisiting a reservoir trough.
        pip.pick_up_tip(tip_column)
        for well in columns:
            transfer_full(volume, trough.bottom(ctx.params.reservoir_asp_mm),
                          well.top(-ctx.params.rim_depth_mm))
        pip.return_tip()

    ctx.comment("Prime dilution columns 2 to 12 with 80 \u00b5L water per well.")
    add_clean_water(next(tips_200), reservoir["A1"], dil[1:], 80)
    for index, source in enumerate(dil[:11]):
        pip.pick_up_tip(next(tips_200))
        if index == 0:
            transfer_full(120, stock["A1"].bottom(ctx.params.stock_asp_mm),
                          source.bottom(ctx.params.dilution_disp_mm))
        # Each source holds 120 uL before mixing. Transferring 40 uL
        # leaves 80 uL for the dedicated 50 uL tips to sample later.
        ctx.comment(f"Dose {index + 1} | reciprocal dilution {3 ** index}.")
        mix_location = source.bottom(ctx.params.mix_mm)
        for _ in range(8):
            transfer_full(55, mix_location, mix_location)
        destination = (dil[index + 1].bottom(ctx.params.dilution_disp_mm)
                       if index < 10 else stock["A2"].bottom(1.2))
        transfer_full(40, source.bottom(ctx.params.shallow_asp_mm), destination)
        pip.return_tip()

    ctx.comment("Use fresh 50 \u00b5L tips for each of the eleven assay doses and the blank.")
    pip.flow_rate.aspirate = 20
    pip.flow_rate.dispense = 30
    for source, destination in zip(dil, out):
        pip.pick_up_tip(next(tips_50))
        transfer_full(35, source.bottom(ctx.params.shallow_asp_mm),
                      destination.top(-ctx.params.rim_depth_mm))
        pip.return_tip()

    # Single-destination draws keep every tip empty at push-out.
    for trough, volume in (("A2", 35), ("A3", 15), ("A4", 15)):
        ctx.comment(f"Assay surrogate addition | D2 {trough} | {volume} \u00b5L per well.")
        add_clean_water(next(tips_50), reservoir[trough], out, volume)
    ctx.comment("B2 ends at 100 \u00b5L per well. Save the plate photo and run ID.")
