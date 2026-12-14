"""Top-down plate photo -> per-well numbers for flexbench.ingest.

For the dyed-water run when no plate reader is free. Photograph the read plate
from straight above, on a white card or a light box, beside the hand-made
standard plate. Read the pixel centres of wells A1, A12, H1 and H12 off the
photo in any viewer that shows pixel coordinates, then:

  python -m flexbench.photo plates.heic --a1 412,388 --a12 1630,402 --h1 398,1105 \\
      --h12 1622,1118 --std-a1 1905,395 --std-h1 1893,1112 --overlay overlay.bmp
  python -m flexbench ingest --plate plate.csv --standard standard.csv

Open the overlay before trusting the numbers: every ring must sit inside its well.

Geometry: A1, A12 and H1 map the 8 x 12 grid with an affine transform, which
holds only for a camera square on to the plates. With H12 too the map is
projective, which is exact for a flat plate seen slightly off square (--map
bilinear gives a bilinear map instead; it drifts by about 4% of a pitch at a 2%
keystone). The standard's column and its water well are placed through the
read plate's map of the card (projective with H12, affine without), so a tilted,
turned or mirrored photo carries over to them.
Each well is sampled on a disk of radius 30% of the pitch. Per channel the
disk's median is taken with near-white glare pixels left out, interpolated
inside its 8-bit step (statistics.median_grouped), so a well whose pixels
straddle two levels is not rounded to one of them.

Value: A = -log10(I / I_ref) on the channel the dye absorbs most (red for a blue
dye), with I_ref the median of the blank wells (column 12) or of a white-card
box. This is a photo absorbance: the camera's tone curve bends it away from a
reader's absorbance, so turn it into dye fractions with the hand standard read
from the same photo (--std-a1/--std-h1; ingest does the fit). The standard is
shifted so that its own water well (A2 on its plate) reads like the read plate's
blanks, which cancels a difference in light between the two plates. When A2 is
under glare, or the shift bends the standard's dilution series (A2 dry or
dyed), the standard is left unshifted and a warning says why.

Even light matters most: a 1% change in pixel brightness across a plate reads as
A = 0.004, as much as a pale dye level. Use diffuse light or a light box, a
fixed exposure, and HDR off if the camera allows. Compression can also flatten
the palest levels (differences of 1 or 2 counts): save the least compressed
format the camera offers.

Reads .bmp (24 and 32 bit) and binary .ppm with numpy; other formats (.jpg,
.png, .heic, .tif) go through /usr/bin/sips on macOS, or Pillow if installed.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import numpy as np

from . import labware as L

SIPS = "/usr/bin/sips"
DISK_FRAC = 0.30       # sampling disk radius / well pitch (a Corning 360 uL well is 76% of the pitch across)
WELL_R_FRAC = math.sqrt(L.LABWARE["plate96"]["area_mm2"] / math.pi) / 9.0   # well radius / 9 mm pitch: 0.38
DISK_FRAC_WARN = 0.35  # above this the disk reaches the well wall and meniscus once a click is a pixel off
GLARE_LEVEL = 0.98     # a glare pixel has every channel at or above this share of full scale
GLARE_WARN = 0.10      # flag a well when more than this share of its disk is glare
DARK_LEVEL = 10.0      # 0-255 scale: below this a channel is near black and the value is a floor
BLANK_SPREAD = 0.02    # blank wells should agree within this absorbance
STD_BLANK = "A2"       # the water well beside the hand standard on its plate (the bench sheet's STD blank)
STD_OFFSET_WARN = 0.005  # report a standard-blank offset above this (about 2.5% less light on that plate)
SERIES_MISFIT = 0.05   # log10 scatter of the standard about its dilution line above which it is bent
CHANNELS = "rgb"
SIPS_OUT = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".tif": "tiff", ".tiff": "tiff"}
WELL_RE = re.compile(r"[A-H](?:1[0-2]|[1-9])")
COLOURS = {"dose": (0, 230, 0), "blank": (0, 120, 255), "glare": (255, 0, 0), "dark": (255, 200, 0),
           "standard": (0, 230, 230), "a1": (255, 0, 255), "box": (255, 0, 255)}


# ------------------------------------------------------------------ images
@dataclass
class Photo:
    """RGB pixels, row 0 at the top, uint8 or uint16 with full scale `maxval`."""
    rgb: np.ndarray
    maxval: int = 255
    source: str = ""

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


def _mask(v: np.ndarray, m: int) -> np.ndarray:
    if not m:
        raise ValueError("BMP colour mask is empty")
    shift = (m & -m).bit_length() - 1
    top = m >> shift
    c = (v & m) >> shift
    return (c if top == 255 else np.round(c * (255.0 / top))).astype(np.uint8)


def _read_bmp(data: bytes) -> np.ndarray:
    """24- or 32-bit BMP (BI_RGB or BI_BITFIELDS, bottom-up or top-down) -> rows x cols x 3 uint8."""
    if data[:2] != b"BM":
        raise ValueError("not a BMP file")
    try:
        off, hsize = struct.unpack_from("<II", data, 10)
        if hsize == 12:
            w, h, _, bpp = struct.unpack_from("<HHHH", data, 18)
            comp = 0
        elif hsize >= 40:
            w, h, _, bpp, comp = struct.unpack_from("<iiHHI", data, 18)
        else:
            raise ValueError(f"unknown BMP header ({hsize} bytes)")
        # BI_BITFIELDS masks sit at byte 54 whether they follow a 40-byte header or live in a V4/V5 one
        masks = struct.unpack_from("<III", data, 54) if comp in (3, 6) else (0xFF0000, 0xFF00, 0xFF)
    except struct.error:
        raise ValueError("truncated BMP header") from None
    top_down, h = h < 0, abs(h)
    if w <= 0 or h == 0:
        raise ValueError(f"BMP of {w} x {h} pixels: no image to read")
    if bpp not in (24, 32):
        raise ValueError(f"{bpp}-bit BMP: only 24 and 32 bit are read")
    if comp not in (0, 3, 6) or (comp and bpp != 32):
        raise ValueError(f"compressed BMP (type {comp}): save it uncompressed")
    stride = (w * bpp + 31) // 32 * 4
    if len(data) < off + stride * h:
        raise ValueError("truncated BMP")
    rows = np.frombuffer(data, np.uint8, count=stride * h, offset=off).reshape(h, stride)
    if bpp == 24:
        px = rows[:, : w * 3].reshape(h, w, 3)[:, :, ::-1]
    else:
        v = np.ascontiguousarray(rows[:, : w * 4]).view("<u4").reshape(h, w)
        px = np.stack([_mask(v, m) for m in masks], axis=-1)
    return np.ascontiguousarray(px if top_down else px[::-1])


def _read_ppm(data: bytes) -> tuple[np.ndarray, int]:
    """Binary PPM (P6), 8 or 16 bit -> (rows x cols x 3 array, maxval)."""
    if data[:2] != b"P6":
        raise ValueError("not a binary PPM (P6) file")
    vals, pos = [], 2
    while len(vals) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.find(b"\n", pos)
            if pos < 0:
                raise ValueError("truncated PPM header")
            continue
        m = re.match(rb"\d+", data[pos:pos + 12])
        if not m:
            raise ValueError("bad PPM header")
        vals.append(int(m.group()))
        pos += m.end()
    w, h, maxval = vals
    if not data[pos:pos + 1].isspace() or not 0 < maxval < 65536 or not w or not h:
        raise ValueError("bad PPM header")
    dt = np.dtype(">u2") if maxval > 255 else np.dtype(np.uint8)
    n = w * h * 3
    if len(data) < pos + 1 + n * dt.itemsize:
        raise ValueError("truncated PPM")
    px = np.frombuffer(data, dt, count=n, offset=pos + 1).reshape(h, w, 3)
    if maxval == 65535:
        for k in (257, 256):            # 8-bit pixels stored as 16 bit: keep their 8-bit step
            if not (px % k).any():
                return (px // k).astype(np.uint8), 255
    return px.astype(np.uint16 if maxval > 255 else np.uint8), maxval


def read_image(path, tmp_dir=None) -> Photo:
    """Read a photo: .bmp and .ppm directly, anything else through sips (macOS) or Pillow.
    sips and Pillow both apply the camera's orientation tag, as image viewers do."""
    path = pathlib.Path(path)
    data = path.read_bytes()
    if data[:2] == b"BM":
        return Photo(_read_bmp(data), 255, str(path))
    if data[:2] == b"P6":
        return Photo(*_read_ppm(data), str(path))
    if os.path.exists(SIPS):
        with tempfile.TemporaryDirectory(dir=tmp_dir) as d:
            bmp = pathlib.Path(d) / "photo.bmp"
            r = subprocess.run([SIPS, "-s", "format", "bmp", str(path), "--out", str(bmp)],
                               capture_output=True, text=True, timeout=300)
            if r.returncode or not bmp.exists():
                raise ValueError(f"sips could not convert {path.name}: {(r.stderr or r.stdout).strip()[-300:]}")
            return Photo(_read_bmp(bmp.read_bytes()), 255, f"{path} (via sips)")
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError(f"{path.name}: without sips or Pillow only .bmp and .ppm are read; "
                         "convert the photo first") from None
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    return Photo(np.ascontiguousarray(rgb), 255, f"{path} (via Pillow)")


def write_bmp(path, rgb, bits: int = 24, top_down: bool = False) -> None:
    """Uncompressed BMP (BI_RGB, 24 or 32 bit) from rows x cols x 3 uint8."""
    rgb = np.asarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    nb = bits // 8
    px = np.full((h, w, nb), 255, np.uint8)
    px[..., :3] = rgb[..., ::-1]
    stride = (w * bits + 31) // 32 * 4
    buf = np.zeros((h, stride), np.uint8)
    buf[:, : w * nb] = px.reshape(h, w * nb)
    data = (buf if top_down else buf[::-1]).tobytes()
    head = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, w, -h if top_down else h, 1, bits, 0, len(data), 2835, 2835, 0, 0)
    pathlib.Path(path).write_bytes(head + dib + data)


def write_ppm(path, rgb, maxval: int = 255) -> None:
    """Binary PPM (P6); 16 bit when maxval > 255."""
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]
    body = rgb.astype(">u2" if maxval > 255 else np.uint8).tobytes()
    pathlib.Path(path).write_bytes(f"P6\n{w} {h}\n{maxval}\n".encode() + body)


def check_writable(path) -> None:
    """Raise unless write_image can write this file type here."""
    ext = pathlib.Path(path).suffix.lower()
    if ext not in (".bmp", ".ppm", ".pnm") and not (ext in SIPS_OUT and os.path.exists(SIPS)):
        raise ValueError(f"cannot write {pathlib.Path(path).name}: use .bmp or .ppm"
                         + (" (or .png, .jpg, .tif)" if os.path.exists(SIPS) else ""))


def write_image(path, rgb, tmp_dir=None) -> None:
    """.bmp or .ppm directly; .png, .jpg or .tif through sips."""
    path = pathlib.Path(path)
    check_writable(path)
    ext = path.suffix.lower()
    if ext == ".bmp":
        return write_bmp(path, rgb)
    if ext in (".ppm", ".pnm"):
        return write_ppm(path, rgb)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as d:
        bmp = pathlib.Path(d) / "image.bmp"
        write_bmp(bmp, rgb)
        r = subprocess.run([SIPS, "-s", "format", SIPS_OUT[ext], str(bmp), "--out", str(path)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise ValueError(f"sips could not write {path.name}: {(r.stderr or r.stdout).strip()[-300:]}")


# ------------------------------------------------------------------ geometry
def _xy(p) -> np.ndarray:
    return np.asarray(p, float).reshape(2)


def _cross(u, v) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _homography(src, dst) -> np.ndarray:
    """3 x 3 projective map taking 4 points src -> dst."""
    a, b = [], []
    for (X, Y), (x, y) in zip(src, dst):
        a += [[X, Y, 1, 0, 0, 0, -X * x, -Y * x], [0, 0, 0, X, Y, 1, -X * y, -Y * y]]
        b += [x, y]
    try:
        h = np.linalg.solve(np.array(a, float), np.array(b, float))
    except np.linalg.LinAlgError:
        raise ValueError("three of the corner wells lie on one line: check the corners") from None
    return np.append(h, 1.0).reshape(3, 3)


def check_grid(a1, a12, h1, h12=None) -> tuple[float, list[str]]:
    """Smallest well pitch in pixels, and warnings about corners that look misread."""
    p00, p01, p10 = _xy(a1), _xy(a12), _xy(h1)
    guess = p01 + p10 - p00
    p11 = guess if h12 is None else _xy(h12)
    cols = [np.linalg.norm(p01 - p00) / 11, np.linalg.norm(p11 - p10) / 11]
    rows = [np.linalg.norm(p10 - p00) / 7, np.linalg.norm(p11 - p01) / 7]
    pitch = float(min(cols + rows))
    quad = [p00, p01, p11, p10]
    turns = [_cross(quad[(i + 1) % 4] - quad[i], quad[(i + 2) % 4] - quad[(i + 1) % 4]) for i in range(4)]
    if pitch < 1 or not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
        raise ValueError("A1, A12, H12 and H1 do not outline a plate: check which corner is which")
    warn = []
    if turns[0] < 0:
        warn.append("A1 -> A12 -> H1 runs as in a mirror image of a plate seen from above: is the photo "
                    "mirrored, or are A12 and H1 swapped?")
    pc, pr = float(np.mean(cols)), float(np.mean(rows))
    if abs(pc / pr - 1) > 0.15:
        warn.append(f"column pitch {pc:.1f} px and row pitch {pr:.1f} px differ by {abs(pc / pr - 1):.0%}: "
                    "are A12 and H1 swapped, or is the photo far from square on?")
    u, v = p01 - p00, p10 - p00
    ang = math.degrees(math.acos(float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
    if abs(ang - 90) > 6:
        warn.append(f"rows and columns meet at {ang:.0f} degrees, not 90: a misread corner or a steep camera angle")
    if h12 is not None and np.linalg.norm(p11 - guess) > 0.5 * pitch:
        warn.append(f"H12 is {np.linalg.norm(p11 - guess):.0f} px from where A1, A12 and H1 put it: a misread "
                    "corner, or shoot from straight above")
    return pitch, warn


def plane_map(a1, a12, h1, h12=None) -> np.ndarray:
    """3 x 3 map from read-plate grid units (column - 1, row index; 1 = one 9 mm pitch) to pixels:
    projective with H12, affine without. The plates lie on one card, so it also places the wells of
    a plate beside the read plate, with the photo's tilt, turn or mirror."""
    p00, p01, p10 = _xy(a1), _xy(a12), _xy(h1)
    p11 = p01 + p10 - p00 if h12 is None else _xy(h12)
    return _homography([(0, 0), (11, 0), (0, 7), (11, 7)], [p00, p01, p10, p11])


def apply_map(m: np.ndarray, p) -> np.ndarray:
    """Point p through the 3 x 3 map m (plane_map, or its inverse for pixels to grid units)."""
    q = m @ np.array([float(p[0]), float(p[1]), 1.0])
    if q[2] <= 0:
        raise ValueError("the corners do not describe a flat plate in front of the camera: check the corners")
    return q[:2] / q[2]


def grid_centres(a1, a12, h1, h12=None, mode: str = "perspective") -> dict[str, tuple[float, float]]:
    """Pixel centres of wells A1..H12 from the corner wells. Three corners: affine map.
    Four: projective (mode="perspective") or bilinear (mode="bilinear")."""
    if mode not in ("perspective", "bilinear"):
        raise ValueError("mode is 'perspective' or 'bilinear'")
    p00, p01, p10 = _xy(a1), _xy(a12), _xy(h1)
    if h12 is None:
        p11, mode = p01 + p10 - p00, "bilinear"     # bilinear on a parallelogram = the affine map
    else:
        p11 = _xy(h12)
    H = plane_map(a1, a12, h1, h12) if mode == "perspective" else None
    out = {}
    for r in range(8):
        for c in range(12):
            if H is not None:
                x, y = apply_map(H, (c, r))
            else:
                u, v = c / 11, r / 7
                x, y = (1 - u) * (1 - v) * p00 + u * (1 - v) * p01 + (1 - u) * v * p10 + u * v * p11
            out[f"{L.ROWS[r]}{c + 1}"] = (float(x), float(y))
    return out


# ------------------------------------------------------------------ pixels to numbers
def median_grouped(v, step: float = 1.0) -> float:
    """statistics.median_grouped on a numpy vector: the median, interpolated inside its
    quantization step, so 8-bit pixels give sub-count precision."""
    v = np.sort(np.asarray(v, float).ravel())
    n = v.size
    if not n:
        raise ValueError("no pixels")
    x = v[n // 2]
    i, j = np.searchsorted(v, x, "left"), np.searchsorted(v, x, "right")
    return float(x - step / 2 + step * (n / 2 - i) / (j - i))


def sample_disk(photo: Photo, x: float, y: float, radius: float, name: str = "") -> dict:
    """Per-channel median (0-255 scale) of the pixels within `radius` of (x, y), glare left out
    unless it covers half the disk, plus the glare share."""
    x0, x1 = math.floor(x - radius), math.ceil(x + radius)
    y0, y1 = math.floor(y - radius), math.ceil(y + radius)
    if x0 < 0 or y0 < 0 or x1 >= photo.width or y1 >= photo.height:
        raise ValueError(f"{name or 'disk'} at ({x:.0f}, {y:.0f}) runs off the {photo.width} x {photo.height} "
                         "photo: check the corner coordinates (x across, y down, from the top-left)")
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    raw = photo.rgb[y0:y1 + 1, x0:x1 + 1][(xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2]
    glare = np.all(raw >= GLARE_LEVEL * photo.maxval, axis=1)
    frac = float(glare.mean())
    step = 255.0 / photo.maxval
    px = (raw if frac >= 0.5 else raw[~glare]).astype(float) * step
    return {"rgb": [median_grouped(px[:, k], step) for k in range(3)], "glare": frac, "n": int(len(raw))}


def box_median(photo: Photo, box) -> list[float]:
    """Per-channel median (0-255 scale) of a pixel box x0,y0,x1,y1 (corners included)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x0 < 0 or y0 < 0 or x1 >= photo.width or y1 >= photo.height:
        raise ValueError(f"white box {x0},{y0},{x1},{y1} runs off the {photo.width} x {photo.height} photo")
    step = 255.0 / photo.maxval
    px = photo.rgb[y0:y1 + 1, x0:x1 + 1].reshape(-1, 3).astype(float) * step
    if len(px) < 25:
        raise ValueError("white box: fewer than 25 pixels")
    return [median_grouped(px[:, k], step) for k in range(3)]


def absorbance(i: float, ref: float, step: float = 1.0) -> float:
    """-log10(I / I_ref); I is held at half a quantization step so black does not give infinity."""
    return -math.log10(max(i, 0.5 * step) / ref)


def _span(wells: list[str]) -> str:
    return "A12..H12" if wells == [f"{r}12" for r in L.ROWS[:8]] else ", ".join(wells)


def _flag_wells(prefix: str, samples: dict, k: int, skip=()) -> tuple[list, list, list[str]]:
    glare = [w for w, s in samples.items() if s["glare"] > GLARE_WARN]
    dark = [w for w, s in samples.items() if s["rgb"][k] < DARK_LEVEL and w not in skip]
    warn = []
    if glare:
        warn.append(f"{prefix}glare on more than {GLARE_WARN:.0%} of the disk in {len(glare)} wells ("
                    + ", ".join(f"{w} {samples[w]['glare']:.0%}" for w in glare[:8])
                    + "): their medians leave the glare out, but check them on the overlay or reshoot "
                      "with diffuse light")
    return glare, dark, warn


def read_plate(photo: Photo, a1, a12, h1, h12=None, *, channel: str = "auto", blank_wells=None,
               white_box=None, std_a1=None, std_h1=None, std_blank: str | None = STD_BLANK,
               disk_frac: float = DISK_FRAC, mode: str = "perspective") -> dict:
    """Per-well photo absorbance for a 96-well plate, and for the hand-standard column if
    std_a1/std_h1 are given (same channel and I_ref, so ingest can compare the two). The
    standard is shifted by its own water blank's offset from the plate's blanks (std_blank,
    None to skip), which cancels a difference in light between the two plates."""
    if channel not in ("auto", *CHANNELS):
        raise ValueError("channel is auto, r, g or b")
    if not 0 < disk_frac < 0.5:
        raise ValueError(f"disk fraction {disk_frac}: the sampling disk's radius must lie between 0 and half the "
                         f"well pitch (default {DISK_FRAC})")
    pitch, warnings = check_grid(a1, a12, h1, h12)
    radius = disk_frac * pitch
    if radius < 2:
        raise ValueError(f"wells are only {pitch:.1f} px apart: too small to sample, use a closer photo")
    if disk_frac > DISK_FRAC_WARN:
        warnings.append(f"disks of {disk_frac:.0%} of the pitch nearly fill the wells (a well's radius is "
                        f"{WELL_R_FRAC:.0%} of the pitch): a ring on the wall mixes plastic into its median; "
                        f"check the overlay or keep the default {DISK_FRAC}")
    if h12 is None:
        warnings.append("only 3 corners: the grid assumes the camera was square on to the plates. A tilt of 2 to 3 "
                        "degrees already moves the far wells' disks onto their walls: add --h12 X,Y so the grid "
                        "follows the tilt, or check every ring on the overlay")
    centres = grid_centres(a1, a12, h1, h12, mode=mode)
    samples = {w: sample_disk(photo, x, y, radius, w) for w, (x, y) in centres.items()}
    blank = [f"{L.ROWS[r]}12" for r in range(8)] if blank_wells is None else [w.strip().upper() for w in blank_wells]
    bad = [w for w in blank if w not in centres]
    if bad:
        raise ValueError(f"blank wells not on a 96-well plate: {', '.join(bad)}")
    step = 255.0 / photo.maxval
    if white_box is not None:
        ref = box_median(photo, white_box)
        ref_source = "median of the white box " + ",".join(str(int(round(v))) for v in white_box)
    elif blank:
        ref = [float(np.median([samples[w]["rgb"][k] for w in blank])) for k in range(3)]
        ref_source = f"median of blank wells {_span(blank)}"
    else:
        raise ValueError("no blank wells and no white box: nothing to take I_ref from")
    if min(ref) < DARK_LEVEL:
        raise ValueError("the reference is near black (R G B = " + " ".join(f"{v:.1f}" for v in ref)
                         + "): check the blank wells or the white box")
    if max(ref) >= 0.97 * 255:
        warnings.append("the reference is near saturation (R G B = " + " ".join(f"{v:.0f}" for v in ref)
                        + "): the photo is overexposed and pale wells clip to the blank; lower the exposure")
    A = {w: [absorbance(s["rgb"][k], ref[k], step) for k in range(3)] for w, s in samples.items()}
    dose = [w for w in centres if w not in blank]
    if not dose:
        raise ValueError("every well is a blank: nothing to measure")
    spread = {}
    for k, c in enumerate(CHANNELS):
        top = sorted((A[w][k] for w in dose), reverse=True)[:8]
        base = float(np.median([A[w][k] for w in blank])) if blank else 0.0
        spread[c] = round(float(np.median(top)) - base, 4)
    best = max(spread, key=spread.get)
    pick = best if channel == "auto" else channel
    k = CHANNELS.index(pick)
    if spread[pick] < 0.01:
        warnings.append(f"the darkest wells barely differ from the blanks in channel {pick} (spread "
                        f"{spread[pick]:.4f}): check the corners and the blank wells")
    elif pick != best and spread[pick] < 0.5 * spread[best]:
        warnings.append(f"channel {pick} has spread {spread[pick]:.3f}; channel {best} has {spread[best]:.3f}")
    values = {w: round(A[w][k], 6) for w in centres}
    glare, dark, w_ = _flag_wells("", samples, k, skip=blank)
    warnings += w_
    if dark:
        alt = [c for c in sorted(spread, key=spread.get, reverse=True)
               if c != pick and all(samples[w]["rgb"][CHANNELS.index(c)] >= DARK_LEVEL for w in dose)]
        warnings.append(f"{len(dark)} wells are near black in channel {pick} ({', '.join(dark[:8])}): their values "
                        "are floors, not measurements" + (f"; try --channel {alt[0]}" if alt else ""))
    if blank:
        bvals = {w: A[w][k] for w in blank}
        bmed = float(np.median(list(bvals.values())))
        off = [w for w, a in bvals.items() if abs(a - bmed) > BLANK_SPREAD]
        if off:
            warnings.append(f"blank wells disagree in channel {pick} (" + ", ".join(f"{w} {bvals[w] - bmed:+.3f}"
                            for w in off[:8]) + "): uneven light, glare, or dye in a blank")
    if blank_wells is None:
        left, right = (float(np.median([values[f"{L.ROWS[r]}{c}"] for r in range(8) for c in cs]))
                       for cs in (range(1, 6), range(7, 12)))
        if left > right + 0.01:
            warnings.append("columns 1-5 read darker than columns 7-11, the reverse of the dye plan (top level "
                            "in column 11, blank in column 12): is A1 where you clicked it?")
    res = {"image": photo.source, "width": photo.width, "height": photo.height, "maxval": photo.maxval,
           "corners": 3 if h12 is None else 4, "map": "affine" if h12 is None else mode,
           "pitch_px": round(pitch, 2), "radius_px": round(radius, 2), "centres": centres, "samples": samples,
           "absorbance": A, "blank_wells": blank, "ref": [round(v, 3) for v in ref], "ref_source": ref_source,
           "spread": spread, "channel": pick, "values": values, "glare_flagged": glare, "dark": dark,
           "standard": None, "warnings": warnings}
    if std_a1 is not None or std_h1 is not None:
        if std_a1 is None or std_h1 is None:
            raise ValueError("the standard column needs both its A1 and H1 centres")
        res["standard"] = _read_standard(photo, res, ref, (a1, a12, h1, h12), std_a1, std_h1, std_blank, disk_frac)
    return res


def _read_standard(photo: Photo, res: dict, ref: list[float], corners: tuple, std_a1, std_h1, std_blank,
                   disk_frac: float) -> dict:
    """The hand-standard column A1..H1 on the second plate, on the plate's channel and I_ref. Its wells and
    its water blank are placed through the read plate's map of the card, so a tilted, turned or mirrored
    photo carries over. The standard is shifted so that its blank reads like the plate's blanks, unless
    that blank is under glare or the shift bends the standard's dilution series (blank dry or dyed)."""
    warnings, pick = res["warnings"], res["channel"]
    k, step = CHANNELS.index(pick), 255.0 / photo.maxval
    G = plane_map(*corners)
    to_grid = np.linalg.inv(G)
    s0, s7 = apply_map(to_grid, std_a1), apply_map(to_grid, std_h1)
    down = (s7 - s0) / 7                        # one row of the standard plate, in read-plate pitches
    across = np.array([down[1], -down[0]])      # one column: the read plate's turn from rows to columns
    if abs(float(np.linalg.norm(down)) - 1) > 0.15:
        warnings.append(f"the standard's rows are {float(np.linalg.norm(down)):.2f} read-plate pitches apart, not "
                        "1: check --std-a1 and --std-h1")
    pts = [apply_map(G, s0 + i * down) for i in range(8)]
    pitch = min([float(np.linalg.norm(q - p)) for p, q in zip(pts, pts[1:])]
                + [float(np.linalg.norm(apply_map(G, s + across) - apply_map(G, s))) for s in (s0, s7)])
    radius = disk_frac * pitch
    if radius < 2:
        raise ValueError(f"the standard's wells are only {pitch:.1f} px apart: check --std-a1 and --std-h1")
    centres = {f"{L.ROWS[i]}1": (float(p[0]), float(p[1])) for i, p in enumerate(pts)}
    samples = {w: sample_disk(photo, x, y, radius, f"standard {w}") for w, (x, y) in centres.items()}
    A = {w: [absorbance(s["rgb"][j], ref[j], step) for j in range(3)] for w, s in samples.items()}
    raw = {w: a[k] for w, a in A.items()}
    blank, bent = None, False
    if std_blank:
        b = std_blank.strip().upper()
        if not WELL_RE.fullmatch(b) or b in centres:
            raise ValueError(f"standard blank {b!r}: name a water well of the standard plate outside A1..H1")
        xy = apply_map(G, s0 + L.ROWS.index(b[0]) * down + (int(b[1:]) - 1) * across)
        try:
            s = sample_disk(photo, float(xy[0]), float(xy[1]), radius, f"standard blank {b}")
        except ValueError:
            s = None
            warnings.append(f"standard blank {b} falls outside the photo: the standard is not shifted for light")
        if s is not None and not res["blank_wells"]:
            warnings.append(f"no blank wells on the plate to match: the standard is not shifted by its blank {b}")
        elif s is not None:
            bA = [absorbance(s["rgb"][j], ref[j], step) for j in range(3)]
            base = float(np.median([res["absorbance"][w][k] for w in res["blank_wells"]]))
            # with glare on half the disk its median is the glare's, not the water's (sample_disk)
            blank = {"well": b, "centre": (float(xy[0]), float(xy[1])), "sample": s, "absorbance": bA,
                     "offset": round(bA[k] - base, 6), "applied": s["glare"] < 0.5}
            if not blank["applied"]:
                warnings.append(f"standard blank {b}: glare on {s['glare']:.0%} of the disk hides the water, so the "
                                "standard is not shifted for light: reshoot with diffuse light")
            elif s["glare"] > GLARE_WARN:
                warnings.append(f"standard blank {b}: glare on {s['glare']:.0%} of the disk")
    misfit = None
    if res["blank_wells"]:
        # the hand standard is a dilution series down the column: log(value - blank) should be a straight
        # line in the step. A wrong shift or uneven light bends it at the pale end.
        base_k = float(np.median([res["absorbance"][w][k] for w in res["blank_wells"]]))
        misfit = {"unshifted": _series_misfit([raw[w] - base_k for w in centres])}
        if blank and blank["applied"]:
            misfit["shifted"] = _series_misfit([raw[w] - blank["offset"] - base_k for w in centres])
            if misfit["shifted"] > 2 * misfit["unshifted"] + 0.02:
                blank["applied"], bent = False, True
                warnings.append(f"standard blank {b} reads {blank['offset']:+.4f} against the plate's blanks, and "
                                f"shifting by it bends the standard's dilution series (shifted: "
                                f"{_misfit_text(misfit['shifted'])}; unshifted: {_misfit_text(misfit['unshifted'])})"
                                f": is {b} plain water? The standard is left unshifted, as with --std-blank none")
        misfit["used"] = misfit["shifted"] if blank and blank["applied"] else misfit["unshifted"]
    if blank and blank["applied"] and abs(blank["offset"]) > STD_OFFSET_WARN:
        warnings.append(f"standard blank {b} reads {blank['offset']:+.4f} against the plate's blanks in channel "
                        f"{pick}: the plates sit in different light, or {b} is not plain water. The standard is "
                        f"shifted by it; check {b} on the overlay")
    if misfit and not bent and misfit["used"] > SERIES_MISFIT:
        warnings.append(f"the standard does not follow a clean dilution series ({_misfit_text(misfit['used'])}): "
                        "check its wells on the overlay for glare or bubbles, the light across its plate"
                        + ("" if blank else f", a water well to shift it by (--std-blank, default {STD_BLANK})")
                        + ", and the hand dilutions")
    shift = blank["offset"] if blank and blank["applied"] else 0.0
    values = {w: round(raw[w] - shift, 6) for w in centres}
    glare, dark, w_ = _flag_wells("standard: ", samples, k)
    warnings += w_
    if dark:
        warnings.append(f"standard wells near black in channel {pick} ({', '.join(dark)}): their values are floors")
    if values["A1"] < values["H1"]:
        warnings.append("the standard reads darker at H1 than at A1, the reverse of the hand standard (A1 "
                        "strongest): are --std-a1 and --std-h1 swapped?")
    return {"centres": centres, "radius_px": round(radius, 2), "samples": samples, "absorbance": A,
            "values": values, "glare_flagged": glare, "dark": dark, "blank": blank, "series_misfit": misfit}


def _series_misfit(v: list[float]) -> float:
    """RMS scatter (log10 units) of a dilution series about a straight line in log(value) vs step;
    infinite when a level reads at or below the blank."""
    if min(v) <= 0:
        return math.inf
    y, x = np.log10(v), np.arange(len(v))
    return float(np.sqrt(np.mean((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2)))


def _misfit_text(m: float) -> str:
    return "a level reads at or below the blank" if math.isinf(m) else f"scatter {m:.3f} in log10"


# ------------------------------------------------------------------ outputs
def draw_overlay(photo: Photo, res: dict, white_box=None) -> np.ndarray:
    """Copy of the photo with a ring on every sampled disk: green dose, blue blank, red glare,
    amber near black, cyan standard; a magenta outer ring marks A1."""
    img = photo.rgb if photo.maxval == 255 else np.round(photo.rgb * (255.0 / photo.maxval))
    img = np.array(img, dtype=np.uint8)
    hh, ww = img.shape[:2]

    def ring(x, y, r, colour, t):
        x0, x1 = max(0, int(x - r - t)), min(ww - 1, int(x + r + t) + 1)
        y0, y1 = max(0, int(y - r - t)), min(hh - 1, int(y + r + t) + 1)
        if x0 > x1 or y0 > y1:
            return
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        d = np.hypot(xx - x, yy - y)
        patch = img[y0:y1 + 1, x0:x1 + 1]
        patch[np.abs(d - r) <= t / 2] = colour
        patch[d <= 1.0] = colour

    def kind(w, part):
        if w in part["glare_flagged"]:
            return "glare"
        if w in part["dark"]:
            return "dark"
        return "blank" if part is res and w in res["blank_wells"] else ("standard" if part is not res else "dose")

    t = max(1.0, res["radius_px"] / 8)
    for w, (x, y) in res["centres"].items():
        ring(x, y, res["radius_px"], COLOURS[kind(w, res)], t)
    ring(*res["centres"]["A1"], 1.5 * res["radius_px"], COLOURS["a1"], t)
    std = res.get("standard")
    if std:
        for w, (x, y) in std["centres"].items():
            ring(x, y, std["radius_px"], COLOURS[kind(w, std)], t)
        if std["blank"]:
            glared = std["blank"]["sample"]["glare"] > GLARE_WARN
            ring(*std["blank"]["centre"], std["radius_px"], COLOURS["glare" if glared else "blank"], t)
    if white_box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in white_box)
        x0, x1 = (min(max(v, 0), ww - 1) for v in sorted((x0, x1)))
        y0, y1 = (min(max(v, 0), hh - 1) for v in sorted((y0, y1)))
        img[y0:y0 + 2, x0:x1 + 1] = img[y1 - 1:y1 + 1, x0:x1 + 1] = COLOURS["box"]
        img[y0:y1 + 1, x0:x0 + 2] = img[y0:y1 + 1, x1 - 1:x1 + 1] = COLOURS["box"]
    return img


def write_values(path, values: dict[str, float]) -> None:
    """Well,value CSV, the format flexbench.ingest.read_plate_csv reads."""
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["Well", "value"])
        for w, v in values.items():
            wr.writerow([w, f"{v:.6f}"])


def write_audit(path, res: dict, part: dict | None = None) -> None:
    """Per-well audit CSV: value (second, so ingest reads this file like the values file), centre, disk
    radius, median R G B, glare share, A in every channel, flags."""
    part = part or res
    radius = part["radius_px"]
    blank = part.get("blank") if part is not res else None
    shift = blank["offset"] if blank and blank["applied"] else 0.0
    with open(path, "w", newline="") as f:
        f.write(f"# flexbench.photo audit: {res['image']} ({res['width']} x {res['height']} px)\n")
        f.write(f"# channel {res['channel']}; I_ref R G B = {' '.join(f'{v:.3f}' for v in res['ref'])} "
                f"({res['ref_source']}); A = -log10(I / I_ref)\n")
        f.write("# median_r/g/b: per-channel median of the disk on a 0-255 scale, glare pixels left out unless "
                "they cover half of it, interpolated inside the 8-bit step\n")
        if blank and blank["applied"]:
            f.write(f"# value = A minus {blank['offset']:+.6f}, the offset of this plate's blank {blank['well']} "
                    "from the read plate's blanks (a difference in light between the plates)\n")
        elif blank:
            f.write(f"# value = A, not shifted: this plate's blank {blank['well']} reads {blank['offset']:+.6f} "
                    "against the read plate's blanks but was not used (glare, or it bends the standard)\n")
        wr = csv.writer(f)
        wr.writerow(["Well", "value", "x_px", "y_px", "radius_px", "median_r", "median_g", "median_b",
                     "glare_fraction", "A_r", "A_g", "A_b", "flags"])
        rows = [(w, xy, part["samples"][w], part["absorbance"][w], part["values"][w]) for w, xy in
                part["centres"].items()]
        if blank:
            rows.append((blank["well"], blank["centre"], blank["sample"], blank["absorbance"],
                         blank["absorbance"][CHANNELS.index(res["channel"])] - shift))
        for w, (x, y), s, a, value in rows:
            is_blank = w in res["blank_wells"] if part is res else bool(blank) and w == blank["well"]
            flags = [f for f, on in (("blank", is_blank), ("glare", s["glare"] > GLARE_WARN),
                                     ("dark", w in part["dark"])) if on]
            wr.writerow([w, f"{value:.6f}", f"{x:.1f}", f"{y:.1f}", f"{radius:.1f}",
                         *(f"{v:.3f}" for v in s["rgb"]), f"{s['glare']:.3f}", *(f"{v:.6f}" for v in a),
                         ";".join(flags)])


# ------------------------------------------------------------------ command line
def _point(s: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in s.replace(" ", "").split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"want X,Y in pixels, got {s!r}") from None
    return x, y


def _box(s: str) -> tuple[float, ...]:
    try:
        b = tuple(float(v) for v in s.replace(" ", "").split(","))
    except ValueError:
        b = ()
    if len(b) != 4:
        raise argparse.ArgumentTypeError(f"want x0,y0,x1,y1 in pixels, got {s!r}")
    return b


def _wells(s: str) -> list[str]:
    ws = [w.upper() for w in re.split(r"[,\s]+", s.strip()) if w]
    bad = [w for w in ws if not WELL_RE.fullmatch(w)]
    if bad:
        raise argparse.ArgumentTypeError(f"not 96-well names: {', '.join(bad)}")
    return ws


def _with_suffix_tag(path: pathlib.Path, tag: str) -> pathlib.Path:
    return path.with_name(f"{path.stem}{tag}{path.suffix}")


def _check_outputs(image, outputs: list[tuple[str, pathlib.Path]]) -> None:
    """Refuse an output that would overwrite the photo or another output (names compared without
    case, as the default macOS disk does)."""
    def key(p):
        return os.path.realpath(p).casefold()

    seen = {key(image): "the photo"}
    for name, p in outputs:
        same = seen.get(key(p))
        if same is None and p.exists() and os.path.exists(image) and os.path.samefile(p, image):
            same = "the photo"
        if same:
            raise ValueError(f"{name} {p} would overwrite {same}: give it another name")
        seen[key(p)] = f"{name} {p}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.photo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="top-down photo (.bmp, .ppm; .jpg .png .heic .tif via sips)")
    ap.add_argument("--a1", type=_point, required=True, help="pixel centre of well A1, X,Y")
    ap.add_argument("--a12", type=_point, required=True, help="pixel centre of well A12")
    ap.add_argument("--h1", type=_point, required=True, help="pixel centre of well H1")
    ap.add_argument("--h12", type=_point, help="pixel centre of well H12 (corrects for perspective)")
    ap.add_argument("--map", choices=["perspective", "bilinear"], default="perspective",
                    help="grid map when H12 is given (default perspective)")
    ap.add_argument("--out", default="plate.csv", help="Well,value CSV for ingest --plate (default plate.csv)")
    ap.add_argument("--audit", help="per-well RGB audit CSV (default: OUT with _rgb added)")
    ap.add_argument("--channel", choices=["auto", "r", "g", "b"], default="auto",
                    help="colour channel (default auto: the largest spread between the darkest wells and the blanks)")
    ap.add_argument("--blank-wells", type=_wells, help="wells whose median is I_ref (default A12..H12)")
    ap.add_argument("--white-box", type=_box, help="x0,y0,x1,y1 of a white-card box to use as I_ref instead")
    ap.add_argument("--overlay", help="write the photo with the sampled disks marked (.bmp, .ppm; .png .jpg via sips)")
    ap.add_argument("--std-a1", type=_point, help="pixel centre of the hand standard's A1 (second plate)")
    ap.add_argument("--std-h1", type=_point, help="pixel centre of the hand standard's H1")
    ap.add_argument("--std-out", default="standard.csv", help="Well,value CSV for ingest --standard "
                                                               "(default standard.csv)")
    ap.add_argument("--std-blank", default=STD_BLANK,
                    help=f"water well on the standard plate whose offset from the plate's blanks is taken off the "
                         f"standard (default {STD_BLANK}; none to skip)")
    ap.add_argument("--disk-frac", type=float, default=DISK_FRAC, help="disk radius / well pitch (default 0.30)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    audit = pathlib.Path(a.audit) if a.audit else _with_suffix_tag(out, "_rgb")
    sout = pathlib.Path(a.std_out)
    saudit = _with_suffix_tag(sout, "_rgb")
    targets = [("--out", out), ("--audit", audit)]
    if a.std_a1 is not None or a.std_h1 is not None:
        targets += [("--std-out", sout), ("the standard's audit", saudit)]
    if a.overlay:
        targets.append(("--overlay", pathlib.Path(a.overlay)))
    try:
        _check_outputs(a.image, targets)
        if a.overlay:
            check_writable(a.overlay)
        photo = read_image(a.image)
        res = read_plate(photo, a.a1, a.a12, a.h1, a.h12, channel=a.channel, blank_wells=a.blank_wells,
                         white_box=a.white_box, std_a1=a.std_a1, std_h1=a.std_h1,
                         std_blank=None if a.std_blank.lower() == "none" else a.std_blank,
                         disk_frac=a.disk_frac, mode=a.map)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_values(out, res["values"])
        audit.parent.mkdir(parents=True, exist_ok=True)
        write_audit(audit, res)
        wrote = [f"{out} (96 wells)", f"{audit} (audit)"]
        if res["standard"]:
            sout.parent.mkdir(parents=True, exist_ok=True)
            write_values(sout, res["standard"]["values"])
            write_audit(saudit, res, res["standard"])
            wrote += [f"{sout} (8 standard wells)", f"{saudit} (audit)"]
        if a.overlay:
            write_image(a.overlay, draw_overlay(photo, res, a.white_box))
            wrote.append(f"{a.overlay} (overlay)")
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cols = {c: np.median([res["values"][f"{L.ROWS[r]}{c}"] for r in range(8)]) for c in range(1, 13)}
    print(f"photo    {res['image']}, {res['width']} x {res['height']} px")
    print(f"grid     {res['corners']} corners, {res['map']} map; pitch {res['pitch_px']:.1f} px; disks of "
          f"{res['radius_px']:.1f} px radius ({a.disk_frac:.0%} of the pitch)")
    print(f"I_ref    R G B = {' '.join(f'{v:.1f}' for v in res['ref'])}, {res['ref_source']}")
    print(f"channel  {res['channel']} ({'auto; ' if a.channel == 'auto' else ''}spread "
          + ", ".join(f"{c} {v:.3f}" for c, v in res["spread"].items()) + ")")
    print("columns  " + "  ".join(f"{c}: {v:.4f}" for c, v in cols.items()))
    std = res["standard"]
    if std:
        print("standard " + "  ".join(f"{w}: {v:.4f}" for w, v in std["values"].items())
              + (f"  (shifted by {-std['blank']['offset']:+.4f} so its blank {std['blank']['well']} matches the "
                 "plate's blanks)" if std["blank"] and std["blank"]["applied"] else "  (not shifted by a blank)"))
    print("wrote    " + ", ".join(wrote))
    if res["standard"]:
        print(f"next     python -m flexbench ingest --plate {out} --standard {a.std_out}")
    else:
        print("next     read the hand standard from the same photo (--std-a1 X,Y --std-h1 X,Y) so it shares "
              "this channel and I_ref")
    for w in res["warnings"]:
        print(f"warning  {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
