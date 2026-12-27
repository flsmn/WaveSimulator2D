# Changelog

## 0.2.0.dev3 — 20 October 2026

- V02-05: shared immutable Lens/LensSurface specifications, stable signed sag, explicit planes and positive-thickness validation. Bounded angular arc subdivision and common transverse partitions prevent thin-meniscus polygon crossings; geometry is independent of dx.
- Certified lenses participate in the ordered material stream without the generic polygon intersection scan. Legacy lens_vertices remains an exact compatibility export. Solver stencil, sources and measurements are unchanged.
- Independent cylinder-calibrated Helmholtz references pass for the new positive/negative test cases. Production field/grid/dt/domain/window gates fail the frozen A02-04 limits and stay open. See [lens API](docs/LENSES_0.2.md) and [Studio evidence](../WaveStudio/validation/V02_05_RESULTS.md).

## 0.2.0.dev2 — 20 October 2026

- V02-03: immutable SourceTime and four explicit source profiles. Existing point/line forcing keeps its weights and amplitude meaning; continuous/delayed/pulsed evaluation shares one time definition.
- Added bounded sparse uniform/Gaussian incident strips using every crossing axial/diagonal link of the existing stencil. Gaussian propagation uses retarded angular components; source values remain additive before walls and measurements. No numerical stencil change.
- Full strip/halo, homogeneous-medium, timing and allocation admission precede activation. CPU arrays are read-only; tensors transfer once; source statuses use the complete support and survive chunked stepping/reset correctly.
- Independent angular/retarded-Green references and all eight CPU/MPS combinations are exercised. Coarse continuous beam field errors exceed the unchanged 5% gate and stay open; finer grids pass. See [source contract](docs/SOURCES_0.2.md) and [evidence](../WaveStudio/validation/V02_03_RESULTS.md).

## 0.2.0.dev1 — 19 October 2026

- V02-02: validated immutable binary RasterMask objects, bounded inverse-transform rasterization, ordered material replacement and unioned opaque walls.
- Wall pixel resolution and diagonal-contact diagnostics block solver construction; source support checks and the numerical stencil remain unchanged. No Qt or image decoder dependency.
- Ten mask regression cases join the existing engine/application suite (199 combined passing tests). Native Studio CPU/MPS mask comparison is recorded in the companion V02-02 evidence.

## V02-00 preparation

- V02-00: derived a scalar TF/SF commutator including axial/diagonal links and retarded Hann pulses, exercised through the unmodified production solver.
- Added frozen pilot policies, independent plane-field/direction/linearity checks and targeted regressions. The 12-carrier-cell failure is retained; v2 measures the restricted 24/36-cell range without relaxed limits.
- Product Gaussian/aperture/backend qualification remains separate; runtime API/version was unchanged at that preparation stage.

- Consolidated setup and original-engine comparisons in the README.
- Removed superseded porting reports and ad hoc test scripts. Legacy scene/visualizer compatibility is covered by optional pytest smoke checks.
- Separated selected immutable numerical evidence under `validation/results/` from small regression fixtures under `tests/fixtures/`.
- Local numerical runs default to ignored `local-results/`; historical protocols and tolerances are unchanged.

## 0.1.0.dev5

- Passive detectors expose signed bilinear `field_values` and `field_time`, including after intensity completion.
- Configure/reset can initialize signed samples from the current field. Intensity accumulation and solver stencil are unchanged.

## 0.1.0.dev4

- Added explicit grid-axis admission budgets without changing the numerical method.
- Documented tolerance limitations and a reproducible comparison with the historical PyTorch port.

## 0.1.0.dev3

- Added homogeneous dispersion estimates and bounded polygon rasterization.

## 0.1.0.dev2

- Established the installable calibrated engine API, additive normalized sources, physical damping, complete reset and passive finite-window detectors.
- Added frozen physical demonstration protocols; these are not general quantitative certification.

## Earlier history

The fork ports the original CuPy solver to PyTorch. Historical migration/completion documents and superseded numerical reports remain in Git history. The README and numerical contract define the supported behavior.
