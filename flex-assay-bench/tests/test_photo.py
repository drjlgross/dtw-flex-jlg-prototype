"""flexbench.photo: synthetic top-down photos of the dye plates -> per-well values.

Scenes are rendered with numpy: the read plate from the dye plan and the hand
standard plate beside it on a white card, well colours from the plan's dye
fractions through Beer-Lambert and an sRGB camera curve, a slight rotation and
perspective, glare spots and pixel noise.
"""
from __future__ import annotations

import csv
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import types

import numpy as np
import pytest

from flexbench import ingest
from flexbench import photo as P
from flexbench.design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent
HAS_SIPS = os.path.exists(P.SIPS)

# ---------------------------------------------------------------- synthetic scene
PLATE_W, PLATE_H = 127.76, 85.48            # standard microplate footprint, mm
A1_OFF, PITCH = (14.38, 11.24), 9.0         # A1 centre from the plate's top-left corner; well pitch, mm
WELL_R, RIM = 6.858 / 2, 0.25               # Corning 360 uL flat-bottom well radius; dark band at the wall, mm
BLUE = np.array([3.0, 1.1, 0.25])           # absorbance per unit dye fraction in R, G, B: a blue dye absorbs red
RED = np.array([0.1, 2.5, 0.8])             # a red dye absorbs green
T_PLASTIC, T_WATER, T_RIM, T_EMPTY = 0.85, 0.92, 0.35, 0.97
WHITE = 0.80                                # linear exposure of the bare card
READ_AT, STD_AT = (0.0, 0.0), (140.0, 0.0)  # plate top-left corners on the card, mm
SIZE, SIZE_ONE = (560, 1400), (560, 760)    # photo rows x columns: both plates, read plate only
CARD_BOX = (20, 20, 60, 50)                 # bare card above the plates' top-left corner
ROWS = "ABCDEFGH"
GLARE_BIG = ("B5", "F9")                    # reflections over about 30% of the sampled disk
GLARE_SPECK = ("C3", "D7", "G10", "E12")    # specks of about 2%


def srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def camera(persp=(0.0, 0.0), scale=4.5, angle=2.5, shift=(70.0, 60.0)):
    """Card mm -> photo px: a perspective tilt, then scale, rotation and shift."""
    t = math.radians(angle)
    a = np.array([[scale * math.cos(t), -scale * math.sin(t), shift[0]],
                  [scale * math.sin(t), scale * math.cos(t), shift[1]], [0.0, 0.0, 1.0]])
    return a @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [persp[0], persp[1], 1.0]])


def centre(H, origin, well):
    q = H @ np.array([origin[0] + A1_OFF[0] + (int(well[1:]) - 1) * PITCH,
                      origin[1] + A1_OFF[1] + ROWS.index(well[0]) * PITCH, 1.0])
    return float(q[0] / q[2]), float(q[1] / q[2])


def click(H, origin, well):
    """Where a person reading the photo puts the well: the nearest whole pixel."""
    return tuple(round(v) for v in centre(H, origin, well))


def corners(H, four=True):
    c = {"a1": click(H, READ_AT, "A1"), "a12": click(H, READ_AT, "A12"), "h1": click(H, READ_AT, "H1")}
    if four:
        c["h12"] = click(H, READ_AT, "H12")
    return c


def std_corners(H):
    return {"std_a1": click(H, STD_AT, "A1"), "std_h1": click(H, STD_AT, "H1")}


def cli_args(c):
    return [x for k, p in c.items() for x in (f"--{k.replace('_', '-')}", f"{p[0]},{p[1]}")]


def render(H, plates, eps=BLUE, glare=(), noise=2.0, seed=0, size=SIZE):
    """plates: [(top-left mm, {well: dye fraction of the stock}[, light])]; unlisted wells are empty,
    light scales the light falling on that plate. glare: [(x px, y px, radius px)] saturated spots."""
    h, w = size
    v, u = np.mgrid[0:h, 0:w]
    q = np.linalg.inv(H) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    X, Y = q[0] / q[2], q[1] / q[2]
    T = np.ones((u.size, 3))
    for (ox, oy), fracs, *light in plates:
        lx, ly = X - ox, Y - oy
        on = (lx >= 0) & (lx <= PLATE_W) & (ly >= 0) & (ly <= PLATE_H)
        T[on] *= T_PLASTIC * (light[0] if light else 1.0)
        c = np.round((lx - A1_OFF[0]) / PITCH).astype(int)
        r = np.round((ly - A1_OFF[1]) / PITCH).astype(int)
        d = np.hypot(lx - A1_OFF[0] - c * PITCH, ly - A1_OFF[1] - r * PITCH)
        inside = on & (c >= 0) & (c < 12) & (r >= 0) & (r < 8) & (d < WELL_R)
        F = np.full((8, 12), np.nan)
        for well, f in fracs.items():
            F[ROWS.index(well[0]), int(well[1:]) - 1] = f
        f = np.where(inside, F[np.clip(r, 0, 7), np.clip(c, 0, 11)], np.nan)
        core = inside & (d < WELL_R - RIM)
        liquid = core & ~np.isnan(f)
        T[liquid] *= T_WATER * 10.0 ** (-np.outer(f[liquid], eps))   # Beer-Lambert per channel
        T[core & np.isnan(f)] *= T_EMPTY
        T[inside & ~core] *= T_RIM
    V = 255.0 * srgb(WHITE * T) + np.random.default_rng(seed).normal(0.0, noise, T.shape)
    img = np.clip(np.round(V), 0, 255).astype(np.uint8).reshape(h, w, 3)
    yy, xx = np.ogrid[:h, :w]
    for gx, gy, gr in glare:
        img[(xx - gx) ** 2 + (yy - gy) ** 2 <= gr ** 2] = 255
    return img


def glare_spots(H):
    spots = [(x + 3, y - 2, 6.5) for x, y in (centre(H, READ_AT, w) for w in GLARE_BIG)]
    return spots + [(x - 4, y + 3, 1.5) for x, y in (centre(H, READ_AT, w) for w in GLARE_SPECK)]


def column_medians(values):
    return [statistics.median(values[f"{r}{c}"] for r in ROWS) for c in range(1, 13)]


def framed(H, margin=20):
    """Shift a camera so both plates sit inside the photo: (camera, photo rows x columns)."""
    pts = [H @ np.array([x, y, 1.0]) for x in (READ_AT[0], STD_AT[0] + PLATE_W) for y in (0.0, PLATE_H)]
    px = np.array([q[:2] / q[2] for q in pts])
    lo, hi = px.min(axis=0), px.max(axis=0)
    shift = np.array([[1.0, 0.0, margin - lo[0]], [0.0, 1.0, margin - lo[1]], [0.0, 0.0, 1.0]])
    return shift @ H, (int(math.ceil(hi[1] - lo[1])) + 2 * margin, int(math.ceil(hi[0] - lo[0])) + 2 * margin)


def assert_disks_inside(res, H, mirror_width=None):
    """Every sampled disk (read plate, standard column, the standard's blank) lies inside its well's
    liquid; mirror_width: the photo was flipped left to right."""
    def true_px(origin, well):
        x, y = centre(H, origin, well)
        return (mirror_width - 1 - x, y) if mirror_width else (x, y)

    std = res["standard"]
    std_centres = {**std["centres"], std["blank"]["well"]: std["blank"]["centre"]} if std["blank"] else std["centres"]
    for part, origin, centres in ((res, READ_AT, res["centres"]), (std, STD_AT, std_centres)):
        for w, xy in centres.items():
            true = true_px(origin, w)
            r, c = ROWS.index(w[0]), int(w[1:])
            near = (f"{w[0]}{c + 1 if c < 12 else c - 1}", f"{ROWS[r + 1 if r < 7 else r - 1]}{c}")
            px_per_mm = min(math.dist(true, true_px(origin, n)) for n in near) / PITCH
            assert math.dist(xy, true) + part["radius_px"] < (WELL_R - RIM) * px_per_mm, w


@pytest.fixture
def plan():
    return build(Config(assay="dye"))


@pytest.fixture(scope="module")
def fractions():
    """Planned dye fraction of the stock per read-plate well, and per hand-standard well."""
    p = build(Config(assay="dye"))
    read = {w: m["final_uM"] for w, m in p["assay_map"].items()}
    return read, {s["well"]: s["fraction_of_stock"] for s in p["hand_standard"]}


def std_plate(std):
    """The hand standard's wells plus its water blank."""
    return {**std, P.STD_BLANK: 0.0}


@pytest.fixture(scope="module")
def scene(fractions):
    """Both plates, a slight perspective (about 2% across the read plate), glare: (pixels, camera)."""
    H = camera(persp=(1.5e-4, 1e-4))
    read, std = fractions
    return render(H, [(READ_AT, read), (STD_AT, std_plate(std))], glare=glare_spots(H)), H


# ---------------------------------------------------------------- image files
def test_bmp_variants_and_ppm_read_back(tmp_path):
    img = np.random.default_rng(1).integers(0, 256, (7, 13, 3), dtype=np.uint8)   # odd width: padded rows
    for bits in (24, 32):
        for top_down in (False, True):
            p = tmp_path / f"t{bits}{'td' if top_down else 'bu'}.bmp"
            P.write_bmp(p, img, bits=bits, top_down=top_down)
            got = P.read_image(p)
            assert got.maxval == 255 and got.rgb.dtype == np.uint8
            np.testing.assert_array_equal(got.rgb, img)
    # 32-bit BI_BITFIELDS, 124-byte V5 header, alpha, top-down: the layout sips writes
    h, w = img.shape[:2]
    px = np.concatenate([img[..., ::-1], np.full((h, w, 1), 200, np.uint8)], axis=-1)
    v5 = struct.pack("<IiiHHIIiiII", 124, w, -h, 1, 32, 3, px.size, 2835, 2835, 0, 0)
    v5 += struct.pack("<IIII", 0xFF0000, 0xFF00, 0xFF, 0xFF000000) + b"BGRs" + bytes(64)
    (tmp_path / "v5.bmp").write_bytes(struct.pack("<2sIHHI", b"BM", 138 + px.size, 0, 0, 138) + v5 + px.tobytes())
    np.testing.assert_array_equal(P.read_image(tmp_path / "v5.bmp").rgb, img)
    # binary PPM: 8 bit; 16 bit holding 8-bit pixels (kept at 8 bit); true 16 bit; a header comment
    P.write_ppm(tmp_path / "t8.ppm", img)
    np.testing.assert_array_equal(P.read_image(tmp_path / "t8.ppm").rgb, img)
    body = (img.astype(np.uint16) * 257).astype(">u2").tobytes()
    (tmp_path / "t16.ppm").write_bytes(b"P6\n# 8-bit pixels, 16-bit file\n13 7\n65535\n" + body)
    got = P.read_image(tmp_path / "t16.ppm")
    assert got.maxval == 255
    np.testing.assert_array_equal(got.rgb, img)
    deep = img.astype(np.uint16) * 257 + 3
    P.write_ppm(tmp_path / "deep.ppm", deep, maxval=65535)
    got = P.read_image(tmp_path / "deep.ppm")
    assert got.maxval == 65535
    np.testing.assert_array_equal(got.rgb, deep)


def test_reader_rejects_what_it_cannot_read(tmp_path):
    pal = struct.pack("<2sIHHI", b"BM", 70, 0, 0, 62) + struct.pack("<IiiHHIIiiII", 40, 2, 2, 1, 8, 0, 8, 0, 0, 0, 0)
    (tmp_path / "pal.bmp").write_bytes(pal + bytes(16))
    with pytest.raises(ValueError, match="8-bit"):
        P.read_image(tmp_path / "pal.bmp")
    P.write_bmp(tmp_path / "ok.bmp", np.zeros((4, 5, 3), np.uint8))
    ok = (tmp_path / "ok.bmp").read_bytes()
    flat = bytearray(ok)
    struct.pack_into("<i", flat, 22, 0)                                  # height 0
    for name, data, msg in (("cut.bmp", ok[:-10], "truncated"), ("head.bmp", ok[:32], "truncated BMP header"),
                            ("flat.bmp", bytes(flat), "no image")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=msg):
            P.read_image(tmp_path / name)


@pytest.mark.skipif(not HAS_SIPS, reason="needs /usr/bin/sips (macOS)")
def test_png_made_by_sips_goes_through_sips(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))     # sips' temporary BMPs land in tmp_path
    img, H = scene
    P.write_bmp(tmp_path / "plates.bmp", img)
    r = subprocess.run([P.SIPS, "-s", "format", "png", str(tmp_path / "plates.bmp"), "--out",
                        str(tmp_path / "plates.png")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = P.read_image(tmp_path / "plates.png")
    assert "sips" in got.source
    np.testing.assert_array_equal(got.rgb, img)                  # PNG is lossless
    c = {**corners(H), **std_corners(H)}
    rc = P.main([str(tmp_path / "plates.png"), *cli_args(c), "--out", str(tmp_path / "plate.csv"),
                 "--std-out", str(tmp_path / "standard.csv"), "--overlay", str(tmp_path / "overlay.png")])
    assert rc == 0
    want = P.read_plate(P.Photo(img), **c)
    assert ingest.read_plate_csv(tmp_path / "plate.csv") == pytest.approx(want["values"], abs=1e-6)
    assert ingest.read_plate_csv(tmp_path / "standard.csv") == pytest.approx(want["standard"]["values"], abs=1e-6)
    assert P.read_image(tmp_path / "overlay.png").rgb.shape == img.shape
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == []    # temporary folders cleaned up


def test_pillow_reads_other_formats_when_sips_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SIPS", str(tmp_path / "no-sips"))
    img = np.random.default_rng(4).integers(0, 256, (5, 6, 3), dtype=np.uint8)
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8 not decoded here")
    calls = []

    class FakeImage:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def convert(self, mode):
            calls.append(mode)
            return img

    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(open=lambda path: FakeImage())
    pil.ImageOps = types.SimpleNamespace(exif_transpose=lambda im: calls.append("exif") or im)
    monkeypatch.setitem(sys.modules, "PIL", pil)
    got = P.read_image(tmp_path / "photo.jpg")
    np.testing.assert_array_equal(got.rgb, img)
    assert calls == ["exif", "RGB"] and "Pillow" in got.source
    monkeypatch.setitem(sys.modules, "PIL", None)                  # no Pillow either
    with pytest.raises(ValueError, match="convert the photo"):
        P.read_image(tmp_path / "photo.jpg")


# ---------------------------------------------------------------- geometry and statistics
def test_median_grouped_matches_the_standard_library():
    rng = np.random.default_rng(2)
    for n in (1, 2, 5, 50, 501):
        v = rng.integers(100, 106, n).astype(float)
        assert P.median_grouped(v) == pytest.approx(statistics.median_grouped(list(v)))
        assert P.median_grouped(v / 4, 0.25) == pytest.approx(statistics.median_grouped(list(v / 4), 0.25))


def test_grid_maps_follow_the_corners():
    wells = [f"{r}{c}" for r in ROWS for c in range(1, 13)]
    H = camera(persp=(3e-4, 2e-4))           # twice the keystone of the scene photos
    truth = {w: centre(H, READ_AT, w) for w in wells}
    four = (truth["A1"], truth["A12"], truth["H1"], truth["H12"])
    exact = P.grid_centres(*four)
    assert max(math.dist(exact[w], truth[w]) for w in wells) < 1e-6
    bilinear = P.grid_centres(*four, mode="bilinear")
    assert max(math.dist(bilinear[w], truth[w]) for w in wells) > 2.0   # bilinear drifts under perspective
    # the same map of the card places the standard plate beside the read plate, tilt included
    G = P.plane_map(*four)
    for w in ("A1", "D1", "H1", "A2", "H2"):
        grid = ((STD_AT[0] - READ_AT[0]) / PITCH + int(w[1:]) - 1, ROWS.index(w[0]))
        assert math.dist(P.apply_map(G, grid), centre(H, STD_AT, w)) < 1e-6, w
    A = camera()                              # rotation and scale only: three corners are exact
    truth = {w: centre(A, READ_AT, w) for w in wells}
    affine = P.grid_centres(truth["A1"], truth["A12"], truth["H1"])
    assert max(math.dist(affine[w], truth[w]) for w in wells) < 1e-6


def test_sampled_disks_stay_inside_the_wells(scene):
    img, H = scene
    res = P.read_plate(P.Photo(img), **corners(H), **std_corners(H))
    assert res["standard"]["blank"]["applied"]
    assert_disks_inside(res, H)


def test_standard_follows_a_steep_tilt_and_a_mirrored_photo(fractions):
    """An 8% keystone, and the same photo mirrored: with 4 corners every disk stays in its well, the
    standard's column and its blank A2 included (both placed through the read plate's map of the card)."""
    H, size = framed(camera(persp=(6e-4, 3.6e-4), angle=4.0))
    read, known = fractions
    img = render(H, [(READ_AT, read), (STD_AT, std_plate(known))], seed=13, size=size)
    c = {**corners(H), **std_corners(H)}
    res = P.read_plate(P.Photo(img), **c)
    assert_disks_inside(res, H)
    # projective down the column: within the clicks' rounding (a straight line in the photo is 1.4 px off)
    assert max(math.dist(xy, centre(H, STD_AT, w)) for w, xy in res["standard"]["centres"].items()) < 0.75
    width = img.shape[1]
    flipped = P.read_plate(P.Photo(np.ascontiguousarray(img[:, ::-1])),
                           **{k: (width - 1 - x, y) for k, (x, y) in c.items()})
    assert any("mirror image" in w for w in flipped["warnings"])
    assert_disks_inside(flipped, H, mirror_width=width)
    for r in (res, flipped):
        assert r["standard"]["blank"]["applied"] and abs(r["standard"]["blank"]["offset"]) < 0.003
        assert not any("dilution series" in w or "pitches apart" in w for w in r["warnings"])


def test_corner_mistakes_are_caught():
    A = camera()
    a1, a12, h1, h12 = (centre(A, READ_AT, w) for w in ("A1", "A12", "H1", "H12"))
    pitch, warn = P.check_grid(a1, a12, h1, h12)
    assert pitch == pytest.approx(40.5, rel=0.01) and warn == []
    _, warn = P.check_grid(a1, h1, a12)                                  # A12 and H1 swapped
    assert any("pitch" in w for w in warn) and any("mirror" in w for w in warn)
    _, warn = P.check_grid(*((1000 - x, y) for x, y in (a1, a12, h1)))  # a mirrored photo
    assert any("mirror" in w for w in warn)
    _, warn = P.check_grid(a1, a12, h1, (h12[0] + 30, h12[1] + 30))     # a misread H12
    assert any("H12" in w for w in warn)
    with pytest.raises(ValueError, match="outline"):
        P.check_grid(a1, h12, h1, a12)                                   # A12 and H12 swapped: crossed
    with pytest.raises(ValueError, match="outline"):
        P.check_grid(a1, a12, ((a1[0] + a12[0]) / 2, (a1[1] + a12[1]) / 2))   # three corners on one line


# ---------------------------------------------------------------- values
def test_rotated_photo_ranks_every_dose_level(fractions, tmp_path):
    H = camera()                              # 2.5 degrees of rotation, square on: three corners are enough
    read, _ = fractions
    img = render(H, [(READ_AT, read)], seed=3, size=SIZE_ONE)
    P.write_bmp(tmp_path / "plate.bmp", img)
    P.write_ppm(tmp_path / "plate.ppm", img)
    c = corners(H, four=False)
    res = P.read_plate(P.read_image(tmp_path / "plate.bmp"), **c)
    assert P.read_plate(P.read_image(tmp_path / "plate.ppm"), **c)["values"] == res["values"]
    assert res["channel"] == "r" and res["map"] == "affine"
    assert any(w.startswith("only 3 corners") and "--h12" in w for w in res["warnings"])
    med = column_medians(res["values"])
    levels = [med[11]] + med[:11]             # water blank, then 1/2048 .. 1/2 of the dye stock
    assert all(a < b for a, b in zip(levels, levels[1:])), levels
    by_col = {k: [res["values"][f"{r}{k}"] for r in ROWS] for k in range(1, 12)}
    for k in range(2, 11):                    # well by well from the second level up
        assert max(by_col[k]) < min(by_col[k + 1]), k
    # each 2-fold step doubles the photo absorbance (the camera curve is close to a power law here)
    steps = [b / a for a, b in zip(med[3:10], med[4:11])]
    assert all(1.8 < s < 2.2 for s in steps), steps
    # the same photo as 16-bit samples reads the same, bar the 8-bit interpolation
    deep = P.read_plate(P.Photo(img.astype(np.uint16) * 257, 65535), **c)
    assert max(abs(deep["values"][w] - res["values"][w]) for w in res["values"]) < 0.01


def test_standard_column_calibrates_within_15_percent(plan, fractions, scene):
    img, H = scene
    res = P.read_plate(P.Photo(img), **corners(H), **std_corners(H))
    assert res["map"] == "perspective" and res["channel"] == "r"
    std = res["standard"]["values"]
    _, known = fractions
    blank = statistics.median(res["values"][f"{r}12"] for r in ROWS)
    to_fraction, cal = ingest.calibrate(std, known, blank)
    assert cal["points"] == 8
    for w in sorted(known, key=known.get, reverse=True)[:6]:
        assert to_fraction(std[w]) == pytest.approx(known[w], rel=0.15), w
    assert res["standard"]["series_misfit"]["used"] < 0.03
    assert not any("dilution series" in w or "different light" in w for w in res["warnings"])
    dil = ingest.dilution_vs_plan(plan, res["values"], std)
    assert dil["fold_median"] == pytest.approx(2.0, abs=0.1)
    assert abs(dil["median_log2_error"]) < 0.1
    assert {w[1:] for w in dil["off_by_more_than_1_4_fold"]} <= {"1", "2"}   # only the palest levels miss


def test_glare_is_flagged_and_left_out(scene):
    img, H = scene
    res = P.read_plate(P.Photo(img), **corners(H))
    assert res["glare_flagged"] == list(GLARE_BIG)
    assert all(0 < res["samples"][w]["glare"] < P.GLARE_WARN for w in GLARE_SPECK)
    assert any("glare" in m and "B5" in m and "F9" in m for m in res["warnings"])
    for w in GLARE_BIG:                       # the glare is left out of the median
        peers = [res["values"][f"{r}{w[1:]}"] for r in ROWS if r != w[0]]
        assert res["values"][w] == pytest.approx(statistics.median(peers), abs=0.002), w


def test_standard_blank_cancels_a_light_difference(fractions):
    """STD in 4% dimmer light than READ: every standard value shifts by the same amount, which bends
    the calibration at the pale end unless the standard's own water blank takes it off."""
    H = camera(persp=(1.5e-4, 1e-4))
    read, known = fractions
    img = render(H, [(READ_AT, read), (STD_AT, std_plate(known), 0.96)], seed=8)
    c = {**corners(H), **std_corners(H)}
    errors = {}
    for std_blank in (P.STD_BLANK, None):
        res = P.read_plate(P.Photo(img), **c, std_blank=std_blank)
        blank = statistics.median(res["values"][f"{r}12"] for r in ROWS)
        to_fraction, _ = ingest.calibrate(res["standard"]["values"], known, blank)
        errors[std_blank] = {w: to_fraction(res["standard"]["values"][w]) / f - 1 for w, f in known.items()}
    shifted, raw = errors[P.STD_BLANK], errors[None]
    assert max(abs(e) for e in shifted.values()) < 0.15, shifted
    assert max(abs(e) for e in raw.values()) > 0.25, raw             # unshifted, the pale levels miss
    res = P.read_plate(P.Photo(img), **c)
    assert res["standard"]["blank"]["offset"] > 0.005                # dimmer light reads as absorbance
    assert any("different light" in w for w in res["warnings"])
    assert not any("dilution series" in w for w in res["warnings"])
    unshifted = P.read_plate(P.Photo(img), **c, std_blank=None)
    assert any("clean dilution series" in w and "--std-blank" in w for w in unshifted["warnings"])


def test_an_empty_standard_blank_is_caught(fractions):
    """A2 left dry: an empty well is brighter than water, and shifting by it would bend the standard,
    so the standard is left unshifted (as with --std-blank none) and a warning says why."""
    H = camera(persp=(1.5e-4, 1e-4))
    read, known = fractions
    img = render(H, [(READ_AT, read), (STD_AT, known)], seed=9)        # no water in A2
    c = {**corners(H), **std_corners(H)}
    res = P.read_plate(P.Photo(img), **c)
    assert any("is A2 plain water" in w and "left unshifted" in w and "--std-blank none" in w
               for w in res["warnings"])
    assert not res["standard"]["blank"]["applied"] and res["standard"]["blank"]["offset"] < -0.005
    assert not any("different light" in w for w in res["warnings"])
    unshifted = P.read_plate(P.Photo(img), **c, std_blank=None)
    assert res["standard"]["values"] == unshifted["standard"]["values"]
    blank = statistics.median(res["values"][f"{r}12"] for r in ROWS)
    to_fraction, _ = ingest.calibrate(res["standard"]["values"], known, blank)
    for w in sorted(known, key=known.get, reverse=True)[:6]:
        assert to_fraction(res["standard"]["values"][w]) == pytest.approx(known[w], rel=0.15), w
    assert not any("dilution series" in w for w in unshifted["warnings"])


def test_glare_on_the_standard_blank_is_not_used(fractions):
    """Glare over all of A2: its median is the glare's, so the standard is not shifted by it."""
    H = camera(persp=(1.5e-4, 1e-4))
    read, known = fractions
    img = render(H, [(READ_AT, read), (STD_AT, std_plate(known))], seed=10,
                 glare=[(*centre(H, STD_AT, P.STD_BLANK), 14.0)])
    c = {**corners(H), **std_corners(H)}
    res = P.read_plate(P.Photo(img), **c)
    blank = res["standard"]["blank"]
    assert blank["sample"]["glare"] >= 0.5 and not blank["applied"]
    assert any("glare" in w and "not shifted" in w for w in res["warnings"])
    assert res["standard"]["values"] == P.read_plate(P.Photo(img), **c, std_blank=None)["standard"]["values"]
    plate_blank = statistics.median(res["values"][f"{r}12"] for r in ROWS)
    to_fraction, _ = ingest.calibrate(res["standard"]["values"], known, plate_blank)
    for w in sorted(known, key=known.get, reverse=True)[:6]:
        assert to_fraction(res["standard"]["values"][w]) == pytest.approx(known[w], rel=0.15), w
    ov = P.draw_overlay(P.Photo(img), res)                              # the unused blank is ringed red
    x, y = blank["centre"]
    r = res["standard"]["radius_px"]
    patch = ov[int(y - r) - 2:int(y + r) + 3, int(x - r) - 2:int(x + r) + 3]
    assert (patch == P.COLOURS["glare"]).all(axis=-1).any()


def test_white_card_reference_gives_the_same_fractions(fractions, scene):
    img, H = scene
    c = {**corners(H), **std_corners(H)}
    by_blank = P.read_plate(P.Photo(img), **c)
    by_card = P.read_plate(P.Photo(img), **c, white_box=CARD_BOX)
    assert by_card["ref_source"].startswith("median of the white box")
    blanks = [by_card["values"][f"{r}12"] for r in ROWS]
    assert 0.01 < statistics.median(blanks) < 0.1            # water and plastic dim the light a little
    _, known = fractions
    fit = {}
    for name, res in (("blank", by_blank), ("card", by_card)):
        bl = statistics.median(res["values"][f"{r}12"] for r in ROWS)
        fit[name] = ingest.calibrate(res["standard"]["values"], known, bl)[0]
    for w in known:
        a, b = fit["blank"](by_blank["standard"]["values"][w]), fit["card"](by_card["standard"]["values"][w])
        assert b == pytest.approx(a, rel=0.02), w


def test_auto_channel_follows_the_dye_colour(fractions):
    H = camera()
    read, _ = fractions
    c = corners(H, four=False)
    for eps, want in ((BLUE, "r"), (RED, "g")):
        res = P.read_plate(P.Photo(render(H, [(READ_AT, read)], eps=eps, seed=5, size=SIZE_ONE)), **c)
        assert res["channel"] == want, res["spread"]
    forced = P.read_plate(P.Photo(render(H, [(READ_AT, read)], eps=RED, seed=5, size=SIZE_ONE)), **c, channel="b")
    assert forced["channel"] == "b"
    assert any("channel g has" in w for w in forced["warnings"])


def test_near_black_wells_are_reported_as_floors(fractions):
    H = camera()
    read, _ = fractions
    img = render(H, [(READ_AT, read)], eps=np.array([12.0, 1.1, 0.25]), seed=6, size=SIZE_ONE)
    res = P.read_plate(P.Photo(img), **corners(H, four=False))
    assert res["channel"] == "r"
    assert {f"{r}11" for r in ROWS} <= set(res["dark"])
    assert any("near black" in w and "--channel g" in w for w in res["warnings"])
    assert all(math.isfinite(v) for v in res["values"].values())


def test_corners_clicked_at_the_wrong_end_are_reported(scene):
    img, H = scene
    c, s = corners(H), std_corners(H)
    ok = P.read_plate(P.Photo(img), **c, **s)
    assert not any("where you clicked" in w or "swapped" in w or "3 corners" in w for w in ok["warnings"])
    # A1 clicked on the plate's H12 well and so on round the plate; the standard read upside down
    res = P.read_plate(P.Photo(img), a1=c["h12"], a12=c["h1"], h1=c["a12"], h12=c["a1"],
                       std_a1=s["std_h1"], std_h1=s["std_a1"])
    assert any("is A1 where you clicked it" in w for w in res["warnings"])
    assert any("--std-a1 and --std-h1 swapped" in w for w in res["warnings"])


def test_dye_in_a_blank_well_is_reported(fractions):
    H = camera()
    read, _ = fractions
    img = render(H, [(READ_AT, {**read, "H12": 0.05})], seed=7, size=SIZE_ONE)
    res = P.read_plate(P.Photo(img), **corners(H, four=False))
    msg = [w for w in res["warnings"] if "blank wells disagree" in w]
    assert msg and "H12" in msg[0]


# ---------------------------------------------------------------- command line
def test_cli_writes_csvs_that_ingest_reads(scene, tmp_path, capsys):
    img, H = scene
    P.write_bmp(tmp_path / "plates.bmp", img)
    c = {**corners(H), **std_corners(H)}
    rc = P.main([str(tmp_path / "plates.bmp"), *cli_args(c), "--out", str(tmp_path / "plate.csv"),
                 "--std-out", str(tmp_path / "standard.csv"), "--overlay", str(tmp_path / "overlay.bmp")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "channel  r (auto" in out
    assert re.search(r"warning  glare .*B5 \d+%, F9 \d+%", out)
    assert "python -m flexbench ingest --plate" in out
    res = P.read_plate(P.Photo(img), **c)
    plate = ingest.read_plate_csv(tmp_path / "plate.csv")
    assert len(plate) == 96 and plate == pytest.approx(res["values"], abs=1e-6)
    std = ingest.read_plate_csv(tmp_path / "standard.csv")
    assert sorted(std) == [f"{r}1" for r in ROWS] and std == pytest.approx(res["standard"]["values"], abs=1e-6)
    with open(tmp_path / "plate_rgb.csv") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert len(rows) == 96
    flags = {r["Well"]: r["flags"] for r in rows}
    assert "glare" in flags["B5"] and "blank" in flags["A12"] and flags["A1"] == ""
    assert float(rows[0]["median_r"]) > 0 and 0 <= float(rows[0]["glare_fraction"]) <= 1
    # value is the audit's second column: an audit file handed to ingest by mistake still reads right
    assert ingest.read_plate_csv(tmp_path / "plate_rgb.csv") == plate
    with open(tmp_path / "standard_rgb.csv") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    assert [r["Well"] for r in rows] == [f"{r}1" for r in ROWS] + [P.STD_BLANK]
    assert rows[-1]["flags"] == "blank"
    std_audit = ingest.read_plate_csv(tmp_path / "standard_rgb.csv")
    assert {w: v for w, v in std_audit.items() if w != P.STD_BLANK} == std
    ov = P.read_image(tmp_path / "overlay.bmp").rgb
    assert ov.shape == img.shape

    def ringed(well, colour, r, part=res):
        x, y = part["centres"][well]
        patch = ov[int(y - r) - 2:int(y + r) + 3, int(x - r) - 2:int(x + r) + 3]
        return bool((patch == colour).all(axis=-1).any())

    assert ringed("B5", P.COLOURS["glare"], res["radius_px"])
    assert ringed("C3", P.COLOURS["dose"], res["radius_px"])
    assert ringed("A12", P.COLOURS["blank"], res["radius_px"])
    assert ringed("A1", P.COLOURS["a1"], 1.5 * res["radius_px"])
    assert ringed("D1", P.COLOURS["standard"], res["standard"]["radius_px"], res["standard"])
    assert ringed(P.STD_BLANK, P.COLOURS["blank"], res["standard"]["radius_px"],
                  {"centres": {P.STD_BLANK: res["standard"]["blank"]["centre"]}})


def test_cli_reference_and_channel_options(scene, tmp_path):
    img, H = scene
    P.write_ppm(tmp_path / "plates.ppm", img)
    c = {**corners(H), **std_corners(H)}
    blanks = ["A12", "B12", "C12", "D12"]
    rc = P.main([str(tmp_path / "plates.ppm"), *cli_args(c), "--out", str(tmp_path / "g.csv"),
                 "--channel", "g", "--blank-wells", ",".join(blanks), "--white-box", ",".join(map(str, CARD_BOX)),
                 "--audit", str(tmp_path / "g_audit.csv"), "--overlay", str(tmp_path / "g.ppm"),
                 "--std-out", str(tmp_path / "gs.csv"), "--std-blank", "none"])
    assert rc == 0
    want = P.read_plate(P.Photo(img), **c, channel="g", blank_wells=blanks, white_box=CARD_BOX, std_blank=None)
    assert want["standard"]["blank"] is None
    assert ingest.read_plate_csv(tmp_path / "g.csv") == pytest.approx(want["values"], abs=1e-6)
    assert ingest.read_plate_csv(tmp_path / "gs.csv") == pytest.approx(want["standard"]["values"], abs=1e-6)
    assert (tmp_path / "g_audit.csv").exists() and P.read_image(tmp_path / "g.ppm").rgb.shape == img.shape


def test_cli_refuses_to_overwrite_the_photo_or_its_own_files(scene, tmp_path, capsys):
    """Every output is checked before anything is written: the photo of a run cannot be replaced by
    its overlay, and no output may land on another."""
    img, H = scene
    photo = tmp_path / "plates.bmp"
    P.write_bmp(photo, img)
    before = photo.read_bytes()
    base = [str(photo), *cli_args({**corners(H), **std_corners(H)}), "--out", str(tmp_path / "plate.csv"),
            "--std-out", str(tmp_path / "standard.csv")]
    for extra, said in ((["--overlay", str(photo)], "would overwrite the photo"),
                        (["--overlay", str(tmp_path / "PLATES.bmp")], "would overwrite the photo"),
                        (["--audit", str(tmp_path / "plate.csv")], "would overwrite --out"),
                        (["--std-out", str(tmp_path / "plate.csv")], "would overwrite --out"),
                        (["--overlay", str(tmp_path / "overlay.gif")], "cannot write overlay.gif")):
        assert P.main(base + extra) == 2, extra
        assert said in capsys.readouterr().err, extra
        assert photo.read_bytes() == before
        assert sorted(p.name for p in tmp_path.iterdir()) == ["plates.bmp"], extra


def test_module_runs_from_the_shell(scene, tmp_path):
    img, H = scene
    P.write_ppm(tmp_path / "plates.ppm", img)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}

    def run(*args):
        return subprocess.run([sys.executable, "-m", "flexbench.photo", str(tmp_path / "plates.ppm"), *args],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)

    ok = run(*cli_args(corners(H)), "--out", str(tmp_path / "p.csv"))
    assert ok.returncode == 0, ok.stderr
    assert len(ingest.read_plate_csv(tmp_path / "p.csv")) == 96
    bad = run("--a1", "5,5", "--a12", "900,5", "--h1", "5,600", "--out", str(tmp_path / "x.csv"))
    assert bad.returncode == 2 and "runs off" in bad.stderr
    assert not (tmp_path / "x.csv").exists()


def test_bad_inputs_stop_with_a_clear_message(scene, tmp_path):
    img, H = scene
    ph = P.Photo(img)
    with pytest.raises(ValueError, match="runs off"):
        P.read_plate(ph, (5, 5), (900, 5), (5, 600))
    with pytest.raises(ValueError, match="blank wells"):
        P.read_plate(ph, **corners(H), blank_wells=["Z9"])
    with pytest.raises(ValueError, match="both"):
        P.read_plate(ph, **corners(H), std_a1=(900, 100))
    with pytest.raises(ValueError, match="white box"):
        P.read_plate(ph, **corners(H), white_box=(-5, 0, 40, 40))
    for frac in (0.0, -0.3, float("nan"), 0.5, 0.6):                   # disks off the well, or none at all
        with pytest.raises(ValueError, match="disk fraction"):
            P.read_plate(ph, **corners(H), disk_frac=frac)
    assert any("nearly fill the wells" in w for w in P.read_plate(ph, **corners(H), disk_frac=0.37)["warnings"])
    with pytest.raises(ValueError, match="only 0.0 px apart"):
        P.read_plate(ph, **corners(H), **{**std_corners(H), "std_h1": std_corners(H)["std_a1"]})
    out = ["--out", str(tmp_path / "x.csv"), "--std-out", str(tmp_path / "xs.csv")]
    with pytest.raises(SystemExit):
        P.main([str(tmp_path / "none.bmp"), "--a1", "1;2", "--a12", "3,4", "--h1", "5,6", *out])
    assert P.main([str(tmp_path / "none.bmp"), "--a1", "1,2", "--a12", "300,4", "--h1", "5,200", *out]) == 2
    assert not (tmp_path / "x.csv").exists()
