# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["cadquery==2.8.0"]
# ///
"""Generate the low-profile Flex plate cradle in mm with uv run open_frame.py.

The shoe center at the print bed is the origin. Plate-local u increases uphill,
v runs toward the back of the deck, and n is normal to the seating plane.
"""
from math import cos, radians, sin
from pathlib import Path

import cadquery as cq


ANGLE = 7.0
LENGTH, WIDTH = 127.76, 85.48
POCKET_L, POCKET_W = LENGTH + 1.30, WIDTH + 1.30
LOW_SEAT_Z, SEAT_X = 6.20, 2.25
DOWNHILL_STOP, OTHER_GUIDES, WALL = 5.0, 2.4, 2.2
SHOE_HEIGHT, SHOE_CORNER, SHOE_BAND = 2.41, 3.18, 5.0
THETA = radians(ANGLE)
SEAT_Z = LOW_SEAT_Z + LENGTH * sin(THETA) / 2


def rounded_box(dx, dy, height, radius):
    return (cq.Workplane("XY").box(dx, dy, height, centered=(True, True, False))
            .edges("|Z").fillet(radius))


def plate_frame(shape):
    return shape.rotate((0, 0, 0), (0, 1, 0), -ANGLE).translate((SEAT_X, 0, SEAT_Z))


def support_pad(cx, cy, dx, dy, above_seat):
    """Shift a rounded post outward only above the shoe; limit the cantilever to 45°."""
    root_x = min(max(cx, -LENGTH/2 + 1.55 + dx/2), LENGTH/2 - 1.55 - dx/2)
    root_y = min(max(cy, -WIDTH/2 + 1.55 + dy/2), WIDTH/2 - 1.55 - dy/2)
    shift = abs(cx-root_x) + abs(cy-root_y)
    neck_top = 3.25
    flare_top = neck_top + shift + 0.4
    pad = rounded_box(dx, dy, 1, 1.4)
    outline = pad.faces("<Z").wires().val()
    profiles = [outline.translate((x, y, z)) for x, y, z in
                [(root_x, root_y, 0), (root_x, root_y, neck_top),
                 (cx, cy, flare_top), (cx, cy, SEAT_Z + LENGTH/2 + 10)]]
    post = cq.Workplane(obj=cq.Solid.makeLoft(profiles, ruled=True))
    return post.cut(above_seat)


def guide(u, v, dx, dy, height):
    # Rounded tab ends and a small entry chamfer leave the inner bearing face flat.
    shape = rounded_box(dx, dy, height + 0.20, 0.7)
    shape = shape.faces(">Z").edges().chamfer(0.30)
    return plate_frame(shape.translate((u, v, -0.20)))


def build():
    # The flat perimeter locates in the deck clips. Wide inside corner radii
    # gusset the frame, leaving its long spans and center open above the flange.
    outer = rounded_box(LENGTH, WIDTH, SHOE_HEIGHT, SHOE_CORNER)
    outer = outer.faces("<Z").edges().chamfer(0.22)
    opening = rounded_box(LENGTH-2*SHOE_BAND, WIDTH-2*SHOE_BAND, SHOE_HEIGHT+2, 13)
    frame = outer.cut(opening.translate((0, 0, -1)))
    above = plate_frame(cq.Workplane("XY").box(400, 300, 160, centered=(True, True, False)))

    # Eight seats surround the skirt. Each carries its own guide directly to
    # the shoe with no bridge or continuous raised wall between adjacent seats.
    pad_outer = WALL + 0.30
    pad_inner = 7.0
    for sign in (-1, 1):
        end_u = sign * (POCKET_L + pad_outer - pad_inner)/2
        end_x = SEAT_X + end_u*cos(THETA)
        for v in (-22.5, 22.5):
            pad = support_pad(end_x, v, (pad_outer + pad_inner)*cos(THETA), 17.5, above)
            stop_h = DOWNHILL_STOP if sign < 0 else OTHER_GUIDES
            tab = guide(sign*(POCKET_L+WALL)/2, v, WALL, 15.0, stop_h)
            frame = frame.union(pad.union(tab))

        side_v = sign * (POCKET_W + pad_outer - pad_inner)/2
        for u in (-37.0, 37.0):
            pad = support_pad(SEAT_X + u*cos(THETA), side_v, 18*cos(THETA), pad_outer+pad_inner, above)
            tab = guide(u, sign*(POCKET_W+WALL)/2, 15.5, WALL, OTHER_GUIDES)
            frame = frame.union(pad.union(tab))
    return frame.clean()


if __name__ == "__main__":
    solid = build()
    assert len(solid.solids().vals()) == 1 and solid.val().isValid()
    basename = f"flex-sbs-{ANGLE:g}".replace(".", "p")
    path = Path(__file__).resolve().parent / (basename + ".stl")
    cq.exporters.export(solid, str(path), tolerance=0.025, angularTolerance=0.10)
