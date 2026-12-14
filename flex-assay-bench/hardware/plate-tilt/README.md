# 7-degree microplate tilt cradle

I designed and printed this open-frame cradle to mimic the way I tilt a culture plate by hand
when changing media. The tilt is intended to pool liquid along one side of each well for aspiration.
Eight pads support the skirt of a standard SBS microplate, and two stops catch its downhill edge.
A flat base is designed for an Opentrons Flex deck slot.

![3D render of the printed cradle design](preview-7.png)

- [Print the cradle from the STL](flex-sbs-7.stl). Dimensions are in millimetres.
- [Inspect the 3D assembly](flex-sbs-7-assembly.glb). The assembly includes an illustrative plate.
- [Edit the CadQuery source](open_frame.py). Run `uv run open_frame.py` in this directory to regenerate the STL.

I printed the prototype in blue matte PLA on a Bambu Lab X1 Carbon with a 0.6 mm nozzle,
0.30 mm layers, three walls, and 10% gyroid infill. The base sat flat on the build plate and
the slice used no supports or brim. Bambu Studio estimated about 34 minutes and 22.53 g.

The print is complete. Physical deck fit, loaded-plate retention, pipette clearance, and
residual volume after a media change still need to be measured.
