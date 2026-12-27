# V02-00: scalar directional-source derivation and pilot v1

Frozen policies: [v1](../validation/v02-pilot-v1.json) and [v2](../validation/v02-pilot-v2.json), each established before its respective run on 19 October 2026. The first 12/24-carrier-cell run failed the 8% field limit at its coarse grid; v2 restricts resolution to 24/36 carrier cells, retaining every numerical limit and the original failed report. This is a validation prototype, not an installed source API. At that preparation stage the runtime remained 0.1.0.dev5. V02-03 now implements the [production source API](SOURCES_0.2.md); its coarse field qualification remains open. Studio's corresponding [0.2 contract](../../WaveStudio/docs/CONTRACT_0.2.md) defines the intended product interface and later qualification gates.

## Discrete derivation

Let `L` be the **actual** calibrated nine-point spatial operator, including `dx^-2`. In a homogeneous undamped source neighbourhood, the production recurrence is

`u[n+1] = 2u[n] - u[n-1] + dt² L u[n] + dt² f[n]`.

For normal `d=(cos θ,sin θ)`, tangent `e=(-sin θ,cos θ)` and centre `p`, let `r=d·(x-p)`, `s=e·(x-p)`, and `H_i=1` for `r_i>=0`, otherwise zero. The desired incident component is `H v`. If `v` satisfies the homogeneous discrete recurrence, substitution gives

`f_i[n] = H_i (L v[n])_i - (L(H v[n]))_i`

`          = Σ_j L_ij (H_i-H_j) v_j[n]`.

The centre term cancels. Each directed crossing link contributes once at its target; repeated targets are summed. Axial neighbours have weight `.184/(.316 dx²)` and diagonal neighbours `.066/(.316 dx²)`. This produces a two-sided, at most one-neighbour strip around the staircase plane. Keeping only one side or omitting diagonals breaks the cancellation. For the damped recurrence, the increment is `dt² f_i[n]/(1+gamma_i dt/2)`; product validation nevertheless requires gamma=0, n=1 and no walls over the entire strip and incident stencil support.

The correction uses incident values at **t[n]** and is added to **u[n+1]**. It does not inspect or prescribe the total solution. Therefore an unrelated counterwave remains governed by the original recurrence; linear superposition holds. Source strips may overlap each other and sum, subject to the same medium/support checks.

The pilot subclasses `WaveSimulator2D` only to add these increments immediately after its unchanged production step. No alternate FDTD recurrence is implemented. Its detectors are empty. The product implementation must insert source increments before wall enforcement, finiteness checking and measurement sampling, and transfer prepared support to the chosen device once.

## Incident field and finite support

The plane reference is independent of the discrete step:

`v(x,t) = A sin(2π τ/λ + phase) E(τ)`, `τ=t-start_time-r`.

For Pulse, `E=sin²(πτ/T)` on `0<τ<T`, zero elsewhere. For Continuous, the carrier starts at `τ>0`; the measured case has phase zero. Both carrier and envelope share the retarded coordinate. The continuum plane is not an exact discrete mode: the local residual `H(Dtt-L)v` is intentionally **not** supplied as a volume force. Consequently, reference error and leakage must be measured and decrease on refinement. An exact manufactured solution with a compensating volume source would not establish directional feasibility.

Only links with `|s_midpoint|<aperture/2` are retained. This creates a finite aperture; its ends diffract. It is not a closed TF/SF box that cancels the beam downstream. The 32-unit aperture is wide enough that its ends cannot affect the specified central probes by t=22. Likewise, no boundary return can reach them in this window; the 48×48 domain uses fixed outer cells and **no** absorbing layer. The two resolutions keep physical dimensions and the time window fixed. Continuous startup has wider bandwidth than a smooth pulse; it is included as a separate case.

For product Gaussian beams, the intended incident solution is a propagating scalar angular spectrum, not `exp(-(s/w0)^2)` frozen along r. At the waist its field is Gaussian; propagation carries diffraction. The initial qualified range is `w0/λ>=2`, truncation at `|s|=4w0` (field ≤exp(-16) at the waist). Uniform apertures use their actual finite width; edge diffraction is part of the field, not a direction failure. These profiles, aperture sensitivity and incident-spectrum construction belong to V02-03. This pilot qualifies the scalar injection mechanism only.

## Measured quantities

Each angle (0°, 30°) and mode (Continuous, Pulse) runs at dx=1/12 and 1/18 under v2 (24/36 carrier cells), dt=dx/2, λ=2, start=8 and T=8. The retained v1 run uses dx=1/6 and 1/12; its coarse grid is underresolved relative to the pulse bandwidth cutoff. All field measurements accumulate every step from zero through t=22. No fitted gain, phase shift, time shift or background subtraction is allowed.

- Forward relative L2: `sqrt(Σ(u-v)^2 / Σv²)` over `3<=r<=5`, `|s|<=.75` and all times.
- Backward ratio: `sqrt(Σ_backward u² / Σ_forward u²)` over the mirrored `-5<=r<=-3` rectangle, identical transverse range and times. This is a windowed field RMS ratio, **not** energy flux or whole-domain power.
- Direction: dominant eigenvector of the accumulated 2×2 field-gradient structure tensor in the forward ROI, using centred differences. The forward arrival determines the vector sign. Error is relative to the commanded angle.
- Refinement: fine/coarse forward L2, each pair ≤.8. The 20% improvement gate leaves margin for startup, sampling and float32; second-order convergence is expected in the smooth part.
- Pulse amplitude scaling: global space-time L2 of `u(2A)-2u(A)`, normalized to `2u(A)`; ≤2e-5.
- Counterwave: a separately initialized reverse Gaussian packet crosses the strip. Global space-time L2 of `(u_combined-u_incident)-u_reverse`, normalized to `u_reverse`; ≤2e-4. Both initial time levels are prescribed. The backward probe must actually receive a nonzero reverse packet.
- Inactive pulse: exactly zero signal at every strip support point before its earliest arrival and after its latest end. The field itself is allowed to persist. Local support timing is also tested at the interval endpoints.

The 8% forward, 2% backward and 1° direction limits are feasibility gates, justified in the frozen policy. They do not replace the stricter and more comprehensive product A02-02/A02-03 gates.

## Reproduction and provenance

From the engine repository, using the local Python 3.12 environment:

```sh
../WaveStudio/.venv/bin/python validation/directional_pilot.py --output local-results/v02-pilot-v1.json
../WaveStudio/.venv/bin/python -m pytest tests/test_directional_pilot.py -q
```

The runner exits nonzero on any failed case/refinement and records policy contents, SHA-256 hashes, engine Git base, actual device/dtype/thread count, package versions, OS and elapsed time. Selected results must preserve failures under their original identity. Reports live in `validation/results/`; new experiments default to ignored `local-results/`.

## Primary context

[Oskooi and Johnson, Electromagnetic Wave Source Conditions (2013)](https://arxiv.org/abs/1301.5366) describes TF/SF as an equivalent-current construction. [Meep's source documentation](https://meep.readthedocs.io/en/master/Python_User_Interface/#source) describes incident-mode equivalent currents. These provide conceptual context only: the scalar commutator, its weights and temporal placement above are derived from this repository's recurrence, not transferred from a Maxwell implementation.

The [V02-00 report](../../WaveStudio/validation/V02_00_RESULTS.md) records the failed coarse case, qualified range, resource probe and remaining product acceptance boundaries. The original v1 runner can be reconstructed from the current runner using [runner-v1.patch](../validation/results/v02-00/runner-v1.patch) in a temporary copy; the reconstructed SHA-256 matches the first report. Its numerical recurrence and metrics are unchanged in v2; CLI path/provenance handling and a configurable counterwave centre were added.
