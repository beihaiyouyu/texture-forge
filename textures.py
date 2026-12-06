#!/usr/bin/env python3
"""procedural-textures -- a seamless procedural texture pack generator.

Pure Python 3 standard library: no dependencies, no numpy, no PIL.
Generates a pack of 12 tileable textures (PNG) into ./textures/ plus a
contact_sheet.png montage at the repository root.

Run it:
    python3 textures.py

How it works
------------
The core is tileable value noise.  A coarse grid of random values wraps
around at the edges (grid cell N connects back to cell 0), so every
upsampled layer tiles seamlessly.  Layers are generated directly at full
resolution by bilinear interpolation with a smoothstep curve, which is
much faster than evaluating noise per-pixel in Python: each octave is one
tight loop over the image, and octaves are combined with zip().

fBm fields are then shaped per texture (domain warping, ridged/billow
curves, sine bands, cellular distance fields, grid logic, star splats)
and mapped to RGB through 256-entry colour-ramp lookup tables.

To add a new texture type: write a function that returns an RGB
bytearray of length SIZE*SIZE*3 (use layer()/fbm()/colorize() helpers),
then register it in the TEXTURES list at the bottom of this file.
"""

import math
import os
import random
import struct
import time
import zlib

SIZE = 1024  # every texture is SIZE x SIZE pixels
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "textures")

# ---------------------------------------------------------------------------
# PNG writer (stdlib only)
# ---------------------------------------------------------------------------

def write_png(path, width, height, rgb):
    """Write an 8-bit RGB PNG.  rgb is bytes/bytearray, len == w*h*3."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None) for every row
        raw.extend(rgb[y * stride:(y + 1) * stride])

    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)

# ---------------------------------------------------------------------------
# Tileable value noise
# ---------------------------------------------------------------------------

_axis_cache = {}

def _axis(cells):
    """Per-output-coordinate (i0, i1, smooth_blend) for one axis."""
    if cells in _axis_cache:
        return _axis_cache[cells]
    out = []
    scale = cells / SIZE
    for i in range(SIZE):
        g = i * scale
        i0 = int(g)
        frac = g - i0
        s = frac * frac * (3.0 - 2.0 * frac)  # smoothstep
        out.append((i0 % cells, (i0 + 1) % cells, s))
    _axis_cache[cells] = out
    return out

def layer(cells_x, cells_y=None, seed=0):
    """One tileable value-noise layer upsampled to SIZE x SIZE.

    Returns a flat list of floats (row-major), roughly in [0, 1].
    cells_x/cells_y control frequency per axis (use very different
    values for anisotropic noise, e.g. brushed metal or wood streaks).
    """
    if cells_y is None:
        cells_y = cells_x
    rng = random.Random(seed)
    grid = [[rng.random() for _ in range(cells_x)] for _ in range(cells_y)]
    xs = _axis(cells_x)
    ys = _axis(cells_y)
    out = [0.0] * (SIZE * SIZE)
    for y in range(SIZE):
        y0, y1, sy = ys[y]
        r0 = grid[y0]
        r1 = grid[y1]
        wy0 = 1.0 - sy
        base = y * SIZE
        for x in range(SIZE):
            x0, x1, sx = xs[x]
            wx0 = 1.0 - sx
            top = r0[x0] * wx0 + r0[x1] * sx
            bot = r1[x0] * wx0 + r1[x1] * sx
            out[base + x] = top * wy0 + bot * sy
    return out

def fbm(cells_list, seed=0):
    """Fractal Brownian motion: sum of octaves with halving weights."""
    total = None
    wsum = 0.0
    for i, cells in enumerate(cells_list):
        w = 0.5 ** i
        lay = layer(cells, seed=seed + i * 101 + 7)
        if total is None:
            total = [v * w for v in lay]
        else:
            total = [a + v * w for a, v in zip(total, lay)]
        wsum += w
    return [v / wsum for v in total]

def normalize(field, lo=0.0, hi=1.0):
    mn = min(field)
    mx = max(field)
    span = (mx - mn) or 1.0
    return [lo + (v - mn) / span * (hi - lo) for v in field]

def warp(field, wx, wy, strength):
    """Domain-warp a field: resample it at coordinates offset by two
    other fields (values 0..1, strength in pixels).  Tileable."""
    size = SIZE
    out = [0.0] * (size * size)
    for y in range(size):
        base = y * size
        for x in range(size):
            i = base + x
            fx = (x + (wx[i] - 0.5) * strength) % size
            fy = (y + (wy[i] - 0.5) * strength) % size
            x0 = int(fx)
            y0 = int(fy)
            x1 = (x0 + 1) % size
            y1 = (y0 + 1) % size
            sx = fx - x0
            sy = fy - y0
            r0 = y0 * size
            r1 = y1 * size
            top = field[r0 + x0] * (1.0 - sx) + field[r0 + x1] * sx
            bot = field[r1 + x0] * (1.0 - sx) + field[r1 + x1] * sx
            out[i] = top * (1.0 - sy) + bot * sy
    return out

# ---------------------------------------------------------------------------
# Colour ramps
# ---------------------------------------------------------------------------

def make_lut(stops):
    """stops: sorted [(pos, (r,g,b)), ...] -> list of 256 (r,g,b)."""
    lut = []
    for i in range(256):
        t = i / 255.0
        for j in range(len(stops) - 1):
            p0, c0 = stops[j]
            p1, c1 = stops[j + 1]
            if p0 <= t <= p1:
                f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                lut.append(tuple(round(c0[k] + (c1[k] - c0[k]) * f)
                                 for k in range(3)))
                break
        else:
            lut.append(stops[-1][1])
    return lut

def colorize(field, lut):
    """Map a float field (0..1) through a 256-entry LUT to RGB bytes."""
    out = bytearray(len(field) * 3)
    for i, v in enumerate(field):
        idx = int(v * 255.0)
        if idx < 0:
            idx = 0
        elif idx > 255:
            idx = 255
        r, g, b = lut[idx]
        j = i * 3
        out[j] = r
        out[j + 1] = g
        out[j + 2] = b
    return out

def _clamp255(v):
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(v)

# ---------------------------------------------------------------------------
# The 12 texture generators.  Each returns an RGB bytearray (SIZE*SIZE*3).
# ---------------------------------------------------------------------------

def tex_nebula():
    base = fbm([4, 8, 16, 32, 64], seed=11)
    wx = fbm([4, 8, 16], seed=23)
    wy = fbm([4, 8, 16], seed=37)
    f = normalize(warp(base, wx, wy, 150))
    f = [v ** 1.7 for v in f]  # deepen the darks, keep bright cores
    lut = make_lut([
        (0.00, (3, 1, 12)),
        (0.35, (22, 8, 52)),
        (0.55, (66, 22, 102)),
        (0.72, (146, 54, 148)),
        (0.87, (64, 148, 205)),
        (1.00, (232, 242, 255)),
    ])
    return colorize(f, lut)

def tex_marble():
    turb = fbm([4, 8, 16, 32], seed=41)
    low = fbm([2, 4], seed=43)
    size = SIZE
    f = [0.0] * (size * size)
    for y in range(size):
        base = y * size
        for x in range(size):
            i = base + x
            s = 0.5 + 0.5 * math.sin(2.0 * math.pi *
                                     (x / size * 3.0 + turb[i] * 2.6))
            shade = 1.0 - (1.0 - s) ** 6  # bright stone, thin dark veins
            f[i] = shade * (0.90 + 0.10 * low[i])
    lut = make_lut([
        (0.00, (26, 30, 40)),
        (0.25, (96, 104, 122)),
        (0.55, (178, 184, 196)),
        (0.80, (226, 230, 236)),
        (1.00, (246, 248, 250)),
    ])
    return colorize(f, lut)

def tex_wood():
    n = fbm([8, 16, 32, 64], seed=53)
    low = fbm([2, 4], seed=59)
    streak = layer(256, 8, seed=61)  # fine variation across x, slow along y
    size = SIZE
    f = [0.0] * (size * size)
    for y in range(size):
        base = y * size
        for x in range(size):
            i = base + x
            g = 0.5 + 0.5 * math.sin(2.0 * math.pi *
                                     (x / size * 16.0 + n[i] * 2.3
                                      + low[i] * 0.8))
            v = 0.30 + 0.62 * g + 0.16 * (streak[i] - 0.5)
            f[i] = v if 0.0 <= v <= 1.0 else (0.0 if v < 0.0 else 1.0)
    lut = make_lut([
        (0.00, (66, 40, 20)),
        (0.35, (110, 70, 36)),
        (0.65, (156, 106, 58)),
        (0.85, (188, 142, 92)),
        (1.00, (214, 172, 122)),
    ])
    return colorize(normalize(f), lut)

def tex_dragon_scales():
    size = SIZE
    cols, rows = 12, 14
    cw = size / cols
    rh = size / rows
    rough = normalize(fbm([32, 64], seed=67))
    out = bytearray(size * size * 3)
    c_deep = (14, 62, 48)
    c_mid = (30, 122, 84)
    c_gold = (112, 138, 62)
    for y in range(size):
        row = int(y / rh)
        cy = row * rh + rh * 0.5
        offset = (row % 2) * cw * 0.5
        base = y * size
        for x in range(size):
            xs_ = (x + offset) % size
            col = int(xs_ / cw)
            cx = col * cw + cw * 0.5 - offset
            dx = (x - cx + size * 0.5) % size - size * 0.5
            dy = y - cy
            nx = dx / (cw * 0.58)
            ny = dy / (rh * 0.80)
            d = math.sqrt(nx * nx + ny * ny)
            shade = 1.14 - 0.85 * d
            if d > 0.82:  # dark rim where scales meet
                t = (d - 0.82) / 0.18
                if t > 1.0:
                    t = 1.0
                shade *= 1.0 - 0.55 * t * t * (3.0 - 2.0 * t)
            hx = nx
            hy = (dy + rh * 0.28) / (rh * 0.80)
            hl = 1.0 - (hx * hx + hy * hy) * 1.7
            if hl > 0.0:
                shade += 0.38 * hl
            h = math.sin(col * 127.1 + row * 311.7) * 43758.5453
            h -= int(h)  # per-scale hue variation 0..1
            r0 = c_deep[0] + (c_mid[0] - c_deep[0]) * h
            g0 = c_deep[1] + (c_mid[1] - c_deep[1]) * h
            b0 = c_deep[2] + (c_mid[2] - c_deep[2]) * h
            if h > 0.78:  # a few olive-gold scales
                f2 = (h - 0.78) / 0.22
                r0 += (c_gold[0] - r0) * f2
                g0 += (c_gold[1] - g0) * f2
                b0 += (c_gold[2] - b0) * f2
            v = shade * (0.82 + 0.36 * rough[base + x])
            j = (base + x) * 3
            out[j] = _clamp255(r0 * v)
            out[j + 1] = _clamp255(g0 * v)
            out[j + 2] = _clamp255(b0 * v)
    return out

def tex_brushed_metal():
    streak = layer(8, 512, seed=71)   # rapid change down y, slow across x
    broad = fbm([4, 8], seed=73)
    fine = layer(64, 256, seed=79)
    size = SIZE
    f = [0.0] * (size * size)
    for y in range(size):
        light = 0.92 + 0.10 * math.sin(math.pi * y / size)  # soft sheen band
        base = y * size
        for x in range(size):
            i = base + x
            f[i] = (0.30 + 0.42 * streak[i] + 0.22 * broad[i]
                    + 0.12 * fine[i]) * light
    lut = make_lut([
        (0.00, (52, 56, 64)),
        (0.40, (116, 122, 132)),
        (0.70, (168, 174, 184)),
        (0.90, (208, 214, 222)),
        (1.00, (236, 240, 246)),
    ])
    return colorize(normalize(f), lut)

def tex_clouds():
    f = normalize(fbm([4, 8, 16, 32, 64, 128], seed=83))
    f = [v * v * (3.0 - 2.0 * v) for v in f]        # soften mid-tones
    f = [min(1.0, max(0.0, (v - 0.28) * 1.65)) for v in f]
    lut = make_lut([
        (0.00, (34, 78, 152)),
        (0.35, (96, 148, 214)),
        (0.60, (168, 204, 238)),
        (0.80, (226, 238, 250)),
        (1.00, (255, 255, 255)),
    ])
    return colorize(f, lut)

def tex_lava():
    f = normalize(fbm([4, 8, 16, 32, 64], seed=97))
    rock = normalize(fbm([16, 32, 64], seed=101))
    out_field = [0.0] * len(f)
    for i, v in enumerate(f):
        ridge = 1.0 - abs(2.0 * v - 1.0)
        heat = ridge ** 4
        out_field[i] = heat + rock[i] * 0.10 * (1.0 - heat)
    lut = make_lut([
        (0.00, (10, 5, 5)),
        (0.22, (42, 12, 7)),
        (0.45, (118, 28, 5)),
        (0.65, (208, 70, 8)),
        (0.82, (246, 146, 18)),
        (1.00, (255, 238, 176)),
    ])
    return colorize(out_field, lut)

def tex_ice_crystal():
    size = SIZE
    cells = 22
    rng = random.Random(103)
    # one jittered feature point per cell (cell-local coords 0..1)
    pts = [[(rng.random(), rng.random()) for _ in range(cells)]
           for _ in range(cells)]
    sparkle = normalize(fbm([64, 128], seed=107))
    out = bytearray(size * size * 3)
    scale = cells / size
    for y in range(size):
        gy = y * scale
        cy = int(gy)
        base = y * size
        for x in range(size):
            gx = x * scale
            cx = int(gx)
            f1 = 1e9
            f2 = 1e9
            nid = 0
            for oy in (-1, 0, 1):
                cyy = cy + oy
                prow = pts[cyy % cells]
                for ox in (-1, 0, 1):
                    cxx = cx + ox
                    px, py = prow[cxx % cells]
                    ddx = gx - (cxx + px)
                    ddy = gy - (cyy + py)
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < f1:
                        f2 = f1
                        f1 = d2
                        nid = cyy * cells + cxx
                    elif d2 < f2:
                        f2 = d2
            edge = math.sqrt(f2) - math.sqrt(f1)
            line = 1.0 - min(1.0, edge * 7.0)  # 1 at cell borders
            h = math.sin(nid * 127.1) * 43758.5453
            h -= int(h)
            tint = 0.88 + 0.20 * h
            sp = sparkle[base + x]
            r = 168 * tint + 70 * line + 26 * sp
            g = 204 * tint + 46 * line + 22 * sp
            b = 238 * tint + 16 * line + 14 * sp
            j = (base + x) * 3
            out[j] = _clamp255(r)
            out[j + 1] = _clamp255(g)
            out[j + 2] = _clamp255(b)
    return out

def tex_sand():
    grain = normalize(fbm([128, 256], seed=113))
    size = SIZE
    f = [0.0] * (size * size)
    for y in range(size):
        base = y * size
        for x in range(size):
            i = base + x
            ripple = 0.5 + 0.5 * math.sin(2.0 * math.pi *
                                          (y / size * 20.0 + grain[i] * 1.4))
            v = 0.30 + 0.52 * grain[i] + 0.20 * (ripple - 0.5)
            f[i] = v if 0.0 <= v <= 1.0 else (0.0 if v < 0.0 else 1.0)
    lut = make_lut([
        (0.00, (116, 88, 52)),
        (0.35, (164, 130, 82)),
        (0.65, (204, 172, 124)),
        (0.85, (228, 202, 152)),
        (1.00, (242, 220, 176)),
    ])
    return colorize(f, lut)

def tex_silk():
    base = fbm([3, 6, 12], seed=127)
    wx = fbm([3, 6], seed=131)
    wy = fbm([3, 6], seed=137)
    base = warp(base, wx, wy, 70)
    size = SIZE
    f = [0.0] * (size * size)
    for y in range(size):
        base_i = y * size
        for x in range(size):
            i = base_i + x
            s = 0.5 + 0.5 * math.sin(2.0 * math.pi *
                                     ((x * 0.8 + y * 0.6) / size * 2.5
                                      + base[i] * 1.3))
            f[i] = 0.30 + 0.38 * base[i] + 0.38 * s * s
    lut = make_lut([
        (0.00, (92, 80, 118)),
        (0.35, (150, 132, 178)),
        (0.65, (206, 188, 218)),
        (0.85, (236, 226, 240)),
        (1.00, (252, 248, 252)),
    ])
    return colorize(normalize(f), lut)

def tex_dense_starfield():
    tint = normalize(fbm([4, 8, 16, 32], seed=139))
    lut = make_lut([
        (0.00, (1, 1, 4)),
        (0.55, (7, 6, 18)),
        (1.00, (20, 16, 42)),
    ])
    out = colorize(tint, lut)
    size = SIZE
    rng = random.Random(149)

    def splat(x, y, r, g, b, peak, radius):
        for dy in range(-radius, radius + 1):
            yy = y + dy
            if yy < 0 or yy >= size:
                continue
            for dx in range(-radius, radius + 1):
                xx = x + dx
                if xx < 0 or xx >= size:
                    continue
                fall = 1.0 - (dx * dx + dy * dy) / (radius * radius + 1.0)
                if fall <= 0.0:
                    continue
                j = (yy * size + xx) * 3
                out[j] = _clamp255(out[j] + r * peak * fall)
                out[j + 1] = _clamp255(out[j + 1] + g * peak * fall)
                out[j + 2] = _clamp255(out[j + 2] + b * peak * fall)

    star_cols = [(255, 255, 255), (196, 216, 255), (255, 236, 200),
                 (255, 210, 190)]
    for _ in range(5200):  # dense faint stars
        x = rng.randrange(size)
        y = rng.randrange(size)
        b = rng.random() ** 2.2
        c = star_cols[rng.randrange(len(star_cols))]
        splat(x, y, c[0], c[1], c[2], 0.25 + 0.75 * b, 0)
    for _ in range(260):  # brighter stars with a small glow cross
        x = rng.randrange(size)
        y = rng.randrange(size)
        c = star_cols[rng.randrange(len(star_cols))]
        splat(x, y, c[0], c[1], c[2], 1.0, 1)
        splat(x, y, c[0], c[1], c[2], 0.5, 2)
    return out

def tex_circuit():
    size = SIZE
    cells = 28
    cw = size / cells
    rng = random.Random(151)
    # edges between cells: v_edges[border_x][row], h_edges[border_y][col]
    v_edges = [[rng.random() < 0.55 for _ in range(cells)]
               for _ in range(cells + 1)]
    h_edges = [[rng.random() < 0.55 for _ in range(cells)]
               for _ in range(cells + 1)]
    vias = [[rng.random() < 0.30 for _ in range(cells + 1)]
            for _ in range(cells + 1)]
    bg = normalize(fbm([8, 16], seed=157))
    lut = make_lut([
        (0.00, (6, 20, 16)),
        (0.60, (10, 30, 24)),
        (1.00, (16, 44, 34)),
    ])
    out = colorize(bg, lut)
    trace = (52, 196, 132)
    trace_hi = (140, 240, 190)
    pad = (216, 178, 62)
    half = 2.1  # half-width of a trace in pixels
    for y in range(size):
        cy = int(y / cw)
        ly = y - cy * cw
        base = y * size
        for x in range(size):
            cx = int(x / cw)
            lx = x - cx * cw
            col = None
            if lx <= half and v_edges[cx][cy]:
                col = trace
            elif cw - lx <= half and v_edges[cx + 1][cy]:
                col = trace
            elif ly <= half and h_edges[cy][cx]:
                col = trace
            elif cw - ly <= half and h_edges[cy + 1][cx]:
                col = trace
            # via pads at nearby vertices
            vx = round(x / cw)
            vy = round(y / cw)
            if 0 <= vx <= cells and 0 <= vy <= cells and vias[vy][vx]:
                ddx = x - vx * cw
                ddy = y - vy * cw
                d2 = ddx * ddx + ddy * ddy
                if d2 < 20.0:
                    col = pad if d2 > 5.0 else trace_hi
            if col is not None:
                j = (base + x) * 3
                out[j] = col[0]
                out[j + 1] = col[1]
                out[j + 2] = col[2]
    return out

# ---------------------------------------------------------------------------
# Pack assembly
# ---------------------------------------------------------------------------

TEXTURES = [
    ("nebula", tex_nebula),
    ("marble", tex_marble),
    ("wood-grain", tex_wood),
    ("dragon-scales", tex_dragon_scales),
    ("brushed-metal", tex_brushed_metal),
    ("clouds", tex_clouds),
    ("lava", tex_lava),
    ("ice-crystal", tex_ice_crystal),
    ("sand", tex_sand),
    ("silk", tex_silk),
    ("dense-starfield", tex_dense_starfield),
    ("circuit-geometric", tex_circuit),
]

def contact_sheet(images, thumb=256, cols=4):
    """Plain grid montage of all textures (downsampled)."""
    rows = (len(images) + cols - 1) // cols
    w = cols * thumb
    h = rows * thumb
    out = bytearray(w * h * 3)
    step = SIZE // thumb
    for n, (_name, data) in enumerate(images):
        ox = (n % cols) * thumb
        oy = (n // cols) * thumb
        for ty in range(thumb):
            sy = ty * step
            src_row = sy * SIZE * 3
            dst_row = ((oy + ty) * w + ox) * 3
            for tx in range(thumb):
                si = src_row + tx * step * 3
                di = dst_row + tx * 3
                out[di:di + 3] = data[si:si + 3]
    return bytes(out), w, h

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    images = []
    for name, fn in TEXTURES:
        t0 = time.time()
        rgb = fn()
        path = os.path.join(OUT_DIR, name + ".png")
        write_png(path, SIZE, SIZE, rgb)
        images.append((name, rgb))
        print(f"{name:18s} {SIZE}x{SIZE}  "
              f"{os.path.getsize(path) / 1e6:6.2f} MB  "
              f"{time.time() - t0:5.1f}s")
    sheet, w, h = contact_sheet(images)
    sheet_path = os.path.join(HERE, "contact_sheet.png")
    write_png(sheet_path, w, h, sheet)
    print(f"{'contact_sheet':18s} {w}x{h}  "
          f"{os.path.getsize(sheet_path) / 1e6:6.2f} MB")
    print("done:", len(images), "textures ->", OUT_DIR)

if __name__ == "__main__":
    main()
