# Lens geometry API — 0.2.0.dev3 / V02-05

```python
from wave_sim2d.config import Grid
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.lenses import Lens, LensSurface

lens = Lens(x=28, y=24, aperture=8, thickness=2,
            front=LensSurface('spherical', 12),
            back=LensSurface('spherical', -12), refractive_index=1.5)
scene = prepare_scene(Grid(768, 576, 1/12, 1/24), materials=[lens])
```

Lens is a certified material specification; prepare_scene accepts it alongside
Material and material-mode RasterMask in order. Later occupied objects replace
both n and material damping. Walls retain priority. Configuration, contour and
rasterization are Qt-free. No solver stencil, time update, source or measurement
rule changes in this package.

Local a is the +x optical axis and b the transverse +y axis, rotated
counterclockwise into the world. Front/back vertices are at −t/2 and +t/2. A signed
radius points toward its curvature centre along +a. Planes use kind='plane' and
radius=None. Spheres require finite nonzero |R|>aperture/2. Stable sag is evaluated
as `(b/R)*b/(1+sqrt(1−(b/R)²))`, avoiding squared-radius overflow and cancellation.
Surfaces are `a1=−t/2+sag(front,b)`, `a2=+t/2+sag(back,b)`. Centre and edge thickness
must be strictly positive. Their minimum bounds the entire aperture for these
circular/plane branches. Indices remain in [1,4], damping is nonnegative, angles
and coordinates finite. Prepared contours must lie in the domain.

The defaults are biconvex (+12,−12,t=2,aperture=8). Other templates use plane/−12,
−12/+12, plane/+12, and +12/+16 respectively. The engine does not infer optical
power from template names; explicit surfaces/thickness are authoritative.

`Lens.vertices()` returns the same immutable tuple used by Studio's preview and
overlays. It is independent of dx. Spherical angular intervals bound chord error
by `CHORD_RELATIVE_TOLERANCE * aperture = 1e-4 * aperture`. Optional
`chord_tolerance` can request a finer approximation; `max_segments` is bounded by
4096 per surface and excess work is rejected before full contour allocation.
Both faces then use the common union of transverse heights. Every interpolated
polygon thickness is a linear interpolation of positive analytic thicknesses,
preventing crossed chords in very thin menisci. Additional collinear plane points
are intentional. Analytic topology avoids generic polygon validation's quadratic
intersection scan; the production cell-centre polygon rasterization is shared.
Minimum axial thickness below four dx produces a resolution warning, not an
accuracy guarantee.

For migrated objects use geometry_version='legacy_biconvex_v1', radius=12,
thickness=None, front=None, back=None. `geometry.lens_vertices` remains a
compatibility re-export of the **unchanged** old generator: 161 samples per arc,
zero edge thickness and its old endpoint ordering. No retessellation or implicit
conversion occurs; legacy contour/prepared arrays remain exact.

## Qualification

The frozen [policy](../validation/v02-lenses-v1.json) instantiates the original
Studio A02-04 criteria. An independent Helmholtz volume potential (analytic
contains/area fractions, integrated singular cell, GMRES) is calibrated against
an exact penetrable cylinder and refined separately from production. It passes
the λ=2 positive/negative reference prerequisites. The historical larger λ=.8
lens reference failure remains a different, unqualified case.

Both production lens fields fail the unchanged 5% complex-field gate, including
fine dx=1/24; grid, time-step, domain and window sensitivities also fail. The
shared geometry/editor is implemented, while optical qualification stays open.
No gain/phase/time fit or paraxial lens formula replaces those field checks.
[Complete evidence](../../WaveStudio/validation/V02_05_RESULTS.md), including raw
failures, current runtime hashes and the thin-meniscus hardening equivalence bridge.
