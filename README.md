# texture-forge

A pack of 12 seamless procedural textures generated in **pure Python 3 —
standard library only**. No numpy, no PIL, no dependencies at all: the
noise, the pattern generators and even the PNG encoder are implemented
from scratch in a single file, [`textures.py`](textures.py).

Every texture is 1024×1024 and tiles seamlessly (the noise grids wrap at
the edges), so they can be dropped straight into games, shaders, 3D
materials or web backgrounds.

![Contact sheet of all 12 textures](contact_sheet.png)

## The pack

| File | Description |
| --- | --- |
| `textures/nebula.png` | Domain-warped fBm gas clouds in deep purple, magenta and cyan. |
| `textures/marble.png` | White stone with thin dark veins, bent by turbulent noise. |
| `textures/wood-grain.png` | Wavy vertical grain lines over warm brown tones with fine streaks. |
| `textures/dragon-scales.png` | Staggered overlapping scales in green-teal with per-scale hue variation. |
| `textures/brushed-metal.png` | Anisotropic streak noise giving a steel plate a brushed finish. |
| `textures/clouds.png` | Soft billowed fBm clouds over a sky-blue gradient. |
| `textures/lava.png` | Ridged-noise heat cracks glowing orange over near-black rock. |
| `textures/ice-crystal.png` | Voronoi cell borders as bright frost veins on pale blue ice. |
| `textures/sand.png` | Fine dense grain with gentle wind ripples in warm tan tones. |
| `textures/silk.png` | Smooth warped sheen bands in soft pearl-lavender. |
| `textures/dense-starfield.png` | Thousands of splatted stars over a faint nebula tint. |
| `textures/circuit-geometric.png` | Random PCB-style traces and gold via pads on a dark board. |

## Regenerate

```bash
python3 textures.py
```

This rewrites all 12 PNGs in `textures/` and rebuilds
`contact_sheet.png`. Generation is deterministic (fixed seeds), so you
get the same pack every run. Runtime is a few minutes on a typical
machine — the textures are built by upsampling coarse noise grids rather
than evaluating noise per pixel, which keeps pure Python fast enough.

## How it works

- **Tileable value noise** — a coarse grid of random values wraps around
  (cell *N* connects back to cell 0) and is bilinearly upsampled with a
  smoothstep curve, so every layer tiles perfectly.
- **fBm** — octaves of that noise are summed with halving weights
  (`fbm([4, 8, 16, 32, 64])`).
- **Shaping** — each texture bends the field differently: domain warping
  (nebula, silk), sine bands (marble, wood), ridged curves (lava),
  jittered-grid cellular distance (ice), anisotropic grids (metal,
  wood streaks), staggered circle grids (scales), grid-edge logic
  (circuit), and direct pixel splats (starfield).
- **Colour** — fields are mapped through 256-entry colour-ramp lookup
  tables and written with a small hand-rolled PNG encoder
  (`zlib` + `struct`).

## Add a new texture type

1. Write a generator function in `textures.py` that returns an RGB
   `bytearray` of length `SIZE * SIZE * 3`. The helpers do the heavy
   lifting — a typical generator is a few lines:

   ```python
   def tex_my_texture():
       f = normalize(fbm([4, 8, 16, 32], seed=999))
       lut = make_lut([(0.0, (0, 0, 0)), (1.0, (255, 255, 255))])
       return colorize(f, lut)
   ```

2. Register it in the `TEXTURES` list:

   ```python
   TEXTURES = [
       ...
       ("my-texture", tex_my_texture),
   ]
   ```

3. Run `python3 textures.py` — the new texture is generated and added
   to the contact sheet automatically.

## Requirements

- Python 3.9+ (standard library only)

## License

MIT — see [LICENSE](LICENSE). Copyright © 2026 beihaiyouyu.
