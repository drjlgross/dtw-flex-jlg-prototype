"""Flex rehearsal of timed aliquoting for plasma, gastric and intestinal stability.

Use water and food dye. Each matrix name labels a separate water time course.
The sampling clock starts immediately after mixing. Use command timestamps to
measure the actual time of each aspiration; elapsed time includes travel.

Deck: A2 and B3 full Flex 200 uL filter tip racks; A3 trash; B2 NEST flat
200 uL 96-well collection plate; C2 NEST 2 mL 96-well deep-well source plate;
D2 NEST 12-trough 15 mL reservoir. Leave all three plates/reservoirs unlidded.

Preload reservoir troughs A1, A2 and A3 with 3.5 mL water each, and A4 with
12 mL water to stand in for quench. Deep-well columns 1 to 3 start empty.
In each of deep-well columns 4 to 6 preload 200 uL/well: rows A-F with dilute
food dye, G with water, H with an independently prepared copy of the same dye
concentration. All collection wells start empty.

Collection columns 1-4, 5-8 and 9-12 hold the plasma, gastric and intestinal
surrogates respectively. Each block uses 0, 1, 2 and 4 times the selected
interval in quick mode. Published timing uses minutes: plasma 0/180,
gastric 0/15/30/60 or intestinal 0/60/120/180. Published plasma occupies
columns 1 and 2. The three published courses in sequence require at least
seven hours. Rows A-F are technical replicates, G is the vehicle blank and H
is the reference. Each sampled well ends with 50 uL sample and 100 uL water.
Unused collection columns stay empty. The readout measures liquid handling.
Every dispense, including a mix dispense, uses a metered air push-out equal
to 15% of its liquid volume. The operator sets the pipetting heights. Each
tip is returned to its original position and remains used. These time courses
have no serial dilution. The four reaction and three collection mixing
cycles follow the stability rehearsal.
"""

from opentrons import protocol_api

metadata = {
    "protocolName": "Stability time course | 15pct air | water and dye",
    "author": "Flex Assay Bench",
    "description": "Three timed water-surrogate series with blank and dye reference.",
}
requirements = {"robotType": "Flex", "apiLevel": "2.27"}

MATRICES = ("Plasma", "Gastric", "Intestinal")
MULTIPLIERS = (0, 1, 2, 4)
PUBLISHED_MINUTES = {"Plasma": (0, 180), "Gastric": (0, 15, 30, 60),
                     "Intestinal": (0, 60, 120, 180)}


def add_parameters(parameters):
    parameters.add_str(
        variable_name="matrix", display_name="Workflow", description="Run a single labelled block or all three in sequence.",
        choices=[{"display_name": name, "value": name} for name in ("All",) + MATRICES], default="All",
    )
    parameters.add_bool(
        variable_name="published_timing", display_name="Published sampling times",
        description="Use the published schedule for each matrix with dye and water.", default=False,
    )
    parameters.add_int(
        variable_name="interval_minutes",
        display_name="Sampling interval",
        description="Sample at 0, 1, 2 and 4 times this interval in minutes.",
        default=1,
        minimum=1,
        maximum=30,
        unit="min",
    )
    for name, label, default, high in (
        ("reservoir_z", "Reservoir aspiration", 1.0, 2.0),
        ("deep_z", "Deep plate aspiration", 1.0, 1.8),
        ("reaction_z", "Reaction delivery and mix", 2.0, 2.5),
        ("collection_z", "Collection delivery and mix", 1.5, 1.8),
        ("prefill_z", "Collection water prefill", 7.0, 8.0),
    ):
        parameters.add_float(
            variable_name=name, display_name=label, default=default,
            minimum=5.0 if name == "prefill_z" else 0.5, maximum=high, unit="mm",
            description="Height above the bottom of the named well.",
        )


def run(ctx: protocol_api.ProtocolContext):
    racks = [
        ctx.load_labware("opentrons_flex_96_filtertiprack_200ul", slot)
        for slot in ("A2", "B3")
    ]
    ctx.load_trash_bin("A3")
    output = ctx.load_labware("nest_96_wellplate_200ul_flat", "B2", "Collection")
    deep = ctx.load_labware("nest_96_wellplate_2ml_deep", "C2", "Reactions and spikes")
    reservoir = ctx.load_labware("nest_12_reservoir_15ml", "D2", "Surrogate fluids")
    pip = ctx.load_instrument("flex_8channel_1000", "left", tip_racks=racks)
    pip.flow_rate.aspirate = 80
    pip.flow_rate.dispense = 120
    tip_columns = iter(column[0] for rack in racks for column in rack.columns())

    def deliver(volume, location):
        pip.dispense(volume, location, push_out=round(volume * 0.15, 3))

    def mix(repetitions, volume, location):
        for _ in range(repetitions):
            pip.aspirate(volume, location)
            deliver(volume, location)

    water = ctx.define_liquid("Water", "Matrix, vehicle or quench surrogate", "#9FD1EA")
    dye = ctx.define_liquid("Dye", "Dilute food dye", "#2363BF")
    reference = ctx.define_liquid("Reference", "Independently prepared dye reference", "#203E83")
    for trough in reservoir.wells()[:3]:
        trough.load_liquid(water, 3500)
    reservoir["A4"].load_liquid(water, 12000)
    for column in deep.columns()[3:6]:
        for well in column[:6]:
            well.load_liquid(dye, 200)
        column[6].load_liquid(water, 200)
        column[7].load_liquid(reference, 200)

    selected = [i for i, matrix in enumerate(MATRICES) if ctx.params.matrix in ("All", matrix)]
    def sample_minutes(matrix):
        if ctx.params.published_timing:
            return PUBLISHED_MINUTES[matrix]
        return tuple(factor * ctx.params.interval_minutes for factor in MULTIPLIERS)

    pip.pick_up_tip(next(tip_columns))
    for idx in selected:
        for t in range(len(sample_minutes(MATRICES[idx]))):
            column = output.columns()[4 * idx + t]
            pip.aspirate(100, reservoir["A4"].bottom(ctx.params.reservoir_z))
            deliver(100, column[0].bottom(ctx.params.prefill_z))
    pip.return_tip()

    for i in selected:
        matrix = MATRICES[i]
        minutes = sample_minutes(matrix)
        reaction = deep.columns()[i][0]
        spike = deep.columns()[i + 3][0]
        pip.pick_up_tip(next(tip_columns))
        pip.aspirate(200, reservoir.wells()[i].bottom(ctx.params.reservoir_z))
        deliver(200, reaction.bottom(ctx.params.reaction_z))
        pip.return_tip()

        pip.pick_up_tip(next(tip_columns))
        pip.aspirate(100, spike.bottom(ctx.params.deep_z))
        deliver(100, reaction.bottom(ctx.params.reaction_z))
        mix(4, 100, reaction.bottom(ctx.params.reaction_z))
        timers = [
            ctx.create_timer(seconds=60 * minute)
            for minute in minutes[1:]
        ]
        pip.return_tip()

        for t, minute in enumerate(minutes):
            column = 4 * i + t + 1
            pip.pick_up_tip(next(tip_columns))
            if t:
                ctx.wait_for_tasks([timers[t - 1]])
            ctx.comment(f"{matrix} | target {minute} min | column {column}")
            pip.aspirate(50, reaction.bottom(ctx.params.deep_z))
            destination = output[f"A{column}"].bottom(ctx.params.collection_z)
            deliver(50, destination)
            mix(3, 75, destination)
            pip.return_tip()
