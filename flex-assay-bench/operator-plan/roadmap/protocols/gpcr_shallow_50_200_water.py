"""Four Flex water rehearsals for cAMP and beta-arrestin, one profile per start.

Use water and dilute food dye only. This models volume transfer and plate
handoff. Use two identical NEST 200 or Corning 360 \u00b5L flat plates in C2
(dilution) and B2 (assay). Select their matching geometry at setup. Use
a NEST 2 mL deep plate at D1, a NEST 12 x 15 mL reservoir at D2, Flex
50 \u00b5L filter tip racks at A1/A2, a 200 \u00b5L filter rack at C1, left Flex
8-channel 1000 and A3 trash. Begin each start with full fresh racks.

cAMP Gs, cAMP Gi, and beta-arrestin day 2 require 500 \u00b5L dilute dye per
D1 A1:H1 well. Leave D1 A2:H2 empty for discarded terminal aliquots.
C2 starts empty. D2 trough A2 needs 10 mL water for the serial dilution.
B2 starts empty for either cAMP profile and beta day 1. For beta day 2
return the same labeled B2 plate, upright in the same orientation, with
100 \u00b5L per well from day 1. Log both run IDs against the same plate ID.

Additional D2 water loads by profile (every quantity is per trough):
  cAMP Gs: A3 5 mL, A4 5 mL, A5 5 mL.
  cAMP Gi: A3 5 mL, A4 5 mL, A5 5 mL, A7 3 mL.
  Beta day 1: A3 12 mL only. D1, C2 and other D2 troughs stay empty.
  Beta day 2: A4 8 mL.

C2 columns 1 through 11 are 11 threefold doses; column 12 is water.
B2 Gs uses 25 \u00b5L cell surrogate + 25 \u00b5L dose + 25 \u00b5L each acceptor and
donor surrogate. Gi uses 25 \u00b5L cell surrogate + 20 \u00b5L dose + 5 \u00b5L
forskolin surrogate + 25 \u00b5L each donor and acceptor surrogate, in that
order. Both end at 100 \u00b5L. Beta day 1 seeds 100 \u00b5L water; day 2 adds 10
\u00b5L dose and 55 \u00b5L detection surrogate (two equal strokes) for 165 \u00b5L.
The dry-wall assay dispenses provide the only mixing in B2.

The original cAMP templates use 10 nonzero doses, vehicle and donor-only
control. This revised dye plate uses 11 nonzero doses and vehicle. It
omits B3 standards, donor-only control, receptor cells and basal Gi
controls. In the biological originals, cAMP stimulation is 30 min at
37 C, Gi has another 30 min after forskolin, then 60 min detection at
room temperature. Beta day 1 biological seeding requires the cell-line
incubation (24 or 48 h). Day 2 uses 90 min stimulation then 60 min
detection. The water profiles record the stage boundaries without waiting.

Every dispense uses push_out equal to 15% of that commanded liquid
volume after the tip empties. Eight mix cycles are explicit aspiration/
dispense pairs in each nonzero dilution well. A tip column is returned
only to its initial rack position and is never picked again in a run.
Segregate used racks; supply fresh racks for the next start.

References: the corresponding 96-well camp_gs, camp_gi, barr_day1 and
barr_day2 Flex Assay Bench source protocols, and their cited kit manuals.
"""
from opentrons import protocol_api

metadata = {
    "protocolName": "Flexbench GPCR shallow | cAMP and beta-arrestin | Water",
    "author": "Flex Assay Bench",
    "description": "Water-only volume and plate-handoff rehearsals using deep stock and two shallow plates.",
}
requirements = {"robotType": "Flex", "apiLevel": "2.27"}

PLATES = {"nest200": "nest_96_wellplate_200ul_flat", "corning360": "corning_96_wellplate_360ul_flat"}
PROFILES = {"camp_gs": "cAMP Gs", "camp_gi": "cAMP Gi",
            "barr_day1": "Beta-arrestin day 1", "barr_day2": "Beta-arrestin day 2"}
LOADS = {
    "camp_gs": {"A2": 10000, "A3": 5000, "A4": 5000, "A5": 5000},
    "camp_gi": {"A2": 10000, "A3": 5000, "A4": 5000, "A5": 5000, "A7": 3000},
    "barr_day1": {"A3": 12000},
    "barr_day2": {"A2": 10000, "A4": 8000},
}


def add_parameters(parameters):
    parameters.add_str(variable_name="profile", display_name="Water rehearsal",
                       description="Select the workflow and stage for this physical start.",
                       choices=[{"display_name": label, "value": key} for key, label in PROFILES.items()],
                       default="camp_gs")
    parameters.add_str(variable_name="shallow_plate", display_name="Shallow plate type",
                       description="Match the printed model of the C2 and B2 plates.",
                       choices=[{"display_name": "NEST 200 uL flat", "value": "nest200"},
                                {"display_name": "Corning 360 uL flat", "value": "corning360"}],
                       default="nest200")
    heights = [
        ("shallow_asp_mm", "Shallow aspiration", "From the bottom of C2 when taking a dose.", 0.7, 0.5, 1.1),
        ("mix_mm", "Serial mixing", "From the bottom of C2 for mixing and serial aspiration.", 0.8, 0.5, 1.2),
        ("deep_asp_mm", "Stock aspiration", "From the bottom of D1 A1:H1.", 2.0, 1.0, 3.0),
        ("res_asp_mm", "Reservoir aspiration", "From the bottom of each loaded D2 trough.", 1.0, 0.7, 1.5),
        ("dil_disp_mm", "Dilution dispense", "From the bottom for C2 series or D1 discard.", 1.2, 0.8, 2.0),
        ("rim_depth_mm", "Noncontact dispense", "Depth below rim for clean additions and B2 doses.", 3.0, 2.0, 3.5),
    ]
    for name, label, detail, default, low, high in heights:
        parameters.add_float(variable_name=name, display_name=label, description=detail,
                             default=default, minimum=low, maximum=high, unit="mm")


def run(ctx: protocol_api.ProtocolContext):
    settings = ctx.params
    profile = settings.profile
    racks_50 = [ctx.load_labware("opentrons_flex_96_filtertiprack_50ul", slot) for slot in ("A1", "A2")]
    rack_200 = ctx.load_labware("opentrons_flex_96_filtertiprack_200ul", "C1")
    stock = ctx.load_labware("nest_96_wellplate_2ml_deep", "D1", "Mock compound and discard")
    dilution = ctx.load_labware(PLATES[settings.shallow_plate], "C2", "Shallow dilution")
    assay = ctx.load_labware(PLATES[settings.shallow_plate], "B2", "Assay handoff")
    reservoir = ctx.load_labware("nest_12_reservoir_15ml", "D2", "Surrogate reagents")
    ctx.load_trash_bin("A3")
    pip = ctx.load_instrument("flex_8channel_1000", "left", tip_racks=[*racks_50, rack_200])
    tips_50 = iter(col[0] for rack in racks_50 for col in rack.columns())
    tips_200 = iter(col[0] for col in rack_200.columns())

    water = ctx.define_liquid("Water", "Cell, buffer and detection surrogates", "#84BBEB")
    dye = ctx.define_liquid("Dilute food dye", "Mock compound stock", "#75489A")
    for name, volume in LOADS[profile].items():
        reservoir[name].load_liquid(water, volume)
    if profile != "barr_day1":
        for well in stock.columns()[0]:
            well.load_liquid(dye, 500)
    if profile == "barr_day2":
        for well in assay.wells():
            well.load_liquid(water, 100)
    cols = [col[0] for col in dilution.columns()]
    out = [col[0] for col in assay.columns()]

    def move(volume, source, destination):
        # Empty the tip on every stroke so each individual dispense receives
        # its requested air push without changing the metered liquid volume.
        pip.aspirate(volume, source)
        pip.dispense(volume, destination, push_out=0.15 * volume)

    def fill(source, columns, volume, tips, strokes=1):
        pip.pick_up_tip(next(tips))
        for well in columns:
            for _ in range(strokes):
                move(volume / strokes, source.bottom(settings.res_asp_mm), well.top(-settings.rim_depth_mm))
        pip.return_tip()

    pip.flow_rate.aspirate = 45
    pip.flow_rate.dispense = 65
    if profile == "barr_day1":
        ctx.comment("Seed the water surrogate, then retain the labeled B2 plate for day 2.")
        fill(reservoir["A3"], out, 100, tips_200)
        ctx.comment("Water rehearsal complete. Log the run ID and plate ID. Biological seeding requires 24 or 48 h.")
        return

    ctx.comment("Prepare eleven threefold levels from D1 mock stock. Column 12 is the water vehicle.")
    fill(reservoir["A2"], cols[1:], 80, tips_200)
    for index, well in enumerate(cols[:11]):
        pip.pick_up_tip(next(tips_200))
        if index == 0:
            move(120, stock["A1"].bottom(settings.deep_asp_mm), well.bottom(settings.dil_disp_mm))
        for _ in range(8):
            move(55, well.bottom(settings.mix_mm), well.bottom(settings.mix_mm))
        target = cols[index + 1] if index < 10 else stock["A2"]
        move(40, well.bottom(settings.mix_mm), target.bottom(settings.dil_disp_mm))
        pip.return_tip()

    pip.flow_rate.aspirate = 20
    pip.flow_rate.dispense = 30
    if profile in ("camp_gs", "camp_gi"):
        ctx.comment("Add the cell suspension surrogate before compound.")
        fill(reservoir["A3"], out, 25, tips_50)
    dose = {"camp_gs": 25, "camp_gi": 20, "barr_day2": 10}[profile]
    for source, destination in zip(cols, out):
        pip.pick_up_tip(next(tips_50))
        move(dose, source.bottom(settings.shallow_asp_mm), destination.top(-settings.rim_depth_mm))
        pip.return_tip()

    if profile == "barr_day2":
        ctx.comment("Stimulation boundary. Biology uses 90 minutes. Water proceeds directly to detection.")
        fill(reservoir["A4"], out, 55, tips_50, strokes=2)
        ctx.comment("Detection boundary. Biology uses 60 minutes before luminescence. Archive both water run IDs.")
    else:
        ctx.comment("Stimulation boundary. Biology uses 30 minutes before the next stage.")
        if profile == "camp_gi":
            fill(reservoir["A7"], out, 5, tips_50)
            ctx.comment("Forskolin boundary. Biology uses another 30 minutes before detection.")
        detection_order = ("A4", "A5") if profile == "camp_gs" else ("A5", "A4")
        for source in detection_order:
            fill(reservoir[source], out, 25, tips_50)
        ctx.comment("Detection boundary. Biology uses 60 minutes before time-resolved HTRF. Record the water plate ID.")
