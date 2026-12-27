# Source and pulse API — V02-03 / engine 0.2.0.dev2

All four source profiles support continuous and compact Hann-pulse timing in
one solver. Directional sources are experimental: the frozen coarse-grid beam
field criterion remains open. [Results](../../WaveStudio/validation/V02_03_RESULTS.md)
retain failed and passing cases without changing the 5% gate. Dedicated Studio
controls/status presentation follow in V02-04; its file format already stores
the complete source definition.

## Configuration and lifecycle

```python
import math
import torch
from wave_sim2d.config import Grid, Source, SourceTime
from wave_sim2d.geometry import prepare_scene
from wave_sim2d.wave_simulation import WaveSimulator2D

torch.set_num_threads(1)  # reproducible small CPU example
# Functional example; not the quantitative qualification grid.
grid = Grid(384, 384, .125, .0625, border_width=3)
source = Source(
    (24, 24), profile="gaussian", wavelength=2, amplitude=1, phase=.3,
    angle=math.pi/6, waist_radius=4, time=SourceTime("pulse", 8, 8),
)
scene = prepare_scene(grid, sources=(source,))
sim = WaveSimulator2D.from_scene(scene, device="cpu")
assert sim.source_statuses() == ("Waiting",)
sim.step(160)
field = sim.snapshot()
print(sim.t, sim.source_statuses(), scene.warnings)
sim.step()        # exactly one additional step; no source reinitialization
sim.reset()       # time/fields/measurements and scheduled source states reset
```

| Profile | Geometry | Meaning of amplitude |
| --- | --- | --- |
| `point` | `start=(x,y)`, no end | Integrated delta forcing; bilinear weights sum to 1/dx² |
| `line` | Distinct start/end | Forcing per arc length; existing trapezoidal integration and bilateral radiation |
| `uniform` | Centre in start, angle, positive aperture | Relative incident displacement within the finite aperture in empty n=1 medium |
| `gaussian` | Centre, angle, waist_radius | Carrier waist-centre displacement; w0 is the 1/e field radius, w0≥2λ |

Omitting profile retains the old point/line inference. Existing positional
arguments through phase retain their meaning. `amplitude_semantics` identifies
the family explicitly; there is no universal conversion between local forcing
and incident field amplitudes. Angles are counterclockwise from +x; cardinal
angles normalize tiny sine/cosine residuals, including planes through cell centres.
The complete beam aperture, targets and stencil neighbours must fit outside the
fixed boundary and damped border, in n=1, zero material damping and no walls.
An optic farther downstream is allowed. All sources superpose additively and
allow an unrelated reverse wave to cross the injection region.

`SourceTime(mode, start_time, duration)` is immutable. Start is nonnegative;
duration is finite and positive, and Pulse requires T≥2λ. Wavelength is the
reference-medium period because c0=1. For τ=t−start:

- Continuous: zero for τ<0, sin(2πτ/λ+phase) for τ≥0.
- Pulse: sin(2πτ/λ+phase) sin²(πτ/T) for 0<τ<T, **exactly zero** otherwise.

Amplitude multiplies this waveform. `SourceTime.value(t, wavelength, phase)`
evaluates the scalar definition. The same `signal` method evaluates tensor
angular components. `effective_wavelength` is `1/(1/λ+4/T)` for pulses, λ otherwise;
preparation warnings use it divided by maximum material index. Twelve effective
cells is only a warning threshold, not a qualification certificate.

`sim.source_statuses()` returns one Waiting/Emitting/Finished string per source
in scene order, using simulation time and the complete prepared retarded support.
A local Pulse is Waiting at t≤start, Emitting inside the interval, Finished at
its end. Continuous emits from start and never finishes. A beam starts with its
earliest component and finishes after its latest component ends; zero amplitude
keeps the same schedule. A Finished source does not stop propagation or detector
sampling. Chunked steps/Resume continue the existing clock and never retrigger a
pulse. Reset and a newly constructed solver begin at zero.

## Additive strip and Gaussian field

For signed source-normal coordinate r and tangent s, H=1 where r≥0. Each directed
axial/diagonal link crossing this plane contributes
`dt² L_ij (H_i−H_j) v_j(t[n])` to u[n+1]. Axial weight is
`.184/(.316 dx²)`, diagonal weight `.066/(.316 dx²)`. Both sides of the strip
are required. Contributions precede wall enforcement, finite checks and detector
sampling. No total-field values are inspected or prescribed. The production
stencil, damping and time update are unchanged; the derivation is in
[V02_SOURCE_PILOT.md](V02_SOURCE_PILOT.md).

Uniform v is the common waveform retarded by r. Links are retained inside the
physical aperture by their tangent midpoint; aperture edges can diffract.
Gaussian v is a scalar superposition of propagating plane waveforms. With
k=2π/λ, q=k_s w0/2, a=2q/(k w0), it is

`v(r,s,t) = A/√π ∫ exp(−q²) S(t−start−r√(1−a²)−s a) dq`.

S contains the carrier, phase and the same temporal envelope. The implementation
uses 64-point Gauss–Legendre integration over q∈[−3,3], without renormalizing the
omitted waist weight erfc(3)≈2.21e-5. In the qualified w0/λ≥2 range these modes
are propagating. The independent reference integrates the full propagating
spectrum on a separate composite-Simpson grid and checks its refinement. At the
carrier the waist approaches exp(−(s/w0)²); propagation diffracts. Pulses keep a
fixed **carrier angular density** and retard both carrier and envelope in each
plane component. They are not a separable envelope times a frozen Gaussian,
nor a frequency-independent waist at every off-carrier frequency.

Gaussian links are truncated at tangent midpoints |s|<4w0. Full transient field
comparisons, rather than the small monochromatic waist tail alone, test this
choice. Earliest/latest activity includes every retained angular component and
incident node. A schedule that would emit at a support node before t=0 is
rejected with the minimum required start time, including Continuous. A default
start=0 is therefore generally unsuitable for a beam. The 8-unit start in the
example is admitted for its λ=2, w0=4 geometry; other inputs must be validated.

## Preparation and resource ownership

CPU support arrays are read-only; solver construction transfers owned tensors
once. Sparse links gather unique incident nodes. Continuous fully active fields
use prepared complex phasors. In the fully active interior of a pulse, the exact
three-harmonic Hann identity avoids a node×angle operation; onset/tail use the
masked retarded components. There is no full-grid incident stack or field history.

`prepare_scene(..., source_buffer_limit_bytes=128*1024**2)` bounds the aggregate
source reservation, including CPU/device support, staging and temporary angular
waveforms. Beam raster tiles are at most 64 rows and shrink for the available
workspace. Line endpoints and quadrature staging are admitted before allocation;
line samples stream into the unchanged weight accumulation. A failure raises
ConfigurationError before the relevant large allocation. `scene.source_buffer_bytes`
reports the source reservation, additional to `grid.estimated_bytes` and any
caller mask/old-generation reserve. The limit may be reduced by a caller; it
never raises the caller's total budget. Studio passes at most its remaining
configured numerical budget to preparation. Default Studio limits stay 512 MiB /
4096 cells per axis. Runtime/driver/render memory remains additional.

## Qualification scope

All eight CPU/MPS profile/time combinations and local/beam reverse-wave tests
pass. The frozen 24-carrier-cell continuous cases exceed the 5% field gate:
uniform 5.33–6.06%, Gaussian complex profiles 5.56–6.17%. At 48 cells they reach
2.90–3.34% and 1.40–1.56% respectively. Direction, backward RMS, Gaussian peak and
radius gates pass in those cases. This retains the coarse failure rather than
certifying the entire parameter range from visual appearance or a finer-grid
success. [Full pulse, sensitivity and provenance results](../../WaveStudio/validation/V02_03_RESULTS.md)
state the remaining acceptance boundaries.
