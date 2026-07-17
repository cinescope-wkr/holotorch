# 03 · Holographic Hardware Models
> Verified against commit `1bbe2bc` · SLM parameterization + multi-pattern state, light sources, the detector

## Purpose

Models the physical devices: the **SLM** (where the trainable pattern lives and how it maps to a
field), the **light source** (initial field, including partial coherence), and the **detector**
(intensity measurement + sensor sampling). All are `CGH_Component`/`nn.Module`s.

## Key modules & classes

| File | Symbol | Responsibility |
|------|--------|----------------|
| `HolographicComponents/SLM_PhaseOnly.py` | `SLM_PhaseOnly(Modulator_Container)` | Phase-only SLM: maps stored phase → `exp(iφ)` field. |
| `HolographicComponents/Modulator_Container.py` | `Modulator_Container` | Manages **one pattern per dataset image**; GPU/disk state paging. |
| `HolographicComponents/ValueContainer.py` | `ValueContainer` | Holds the actual trainable tensors (`data_tensor`, `scale`). |
| `HolographicComponents/SLM_Complex_*.py` | polar / cartesian / DPAC SLMs | Same store, different value→field mapping. |
| `LightSources/{Source,CoherentSource}.py` | `Source`, `CoherentSource` | Generate the initial `ElectricField`. |
| `LightSources/PartialCoherentSource.py` | `PartialCoherentSource` | Stochastic ensemble of coherent modes. |
| `Sensors/Detector.py` | `Detector` | `|E|²` → combine → incoherent average → downsample. |

## How it works

### Where the trainable pattern lives — `ValueContainer`
`SLM_PhaseOnly` is thin; it subclasses `Modulator_Container`, and the real parameters live in
`ValueContainer`, which registers two optimizable attributes via the `add_attribute` switch
(see [02](02-optical-components.md)):
- `data_tensor` (`data_tensor_opt = True`) — the raw phase tensor, 5D `B×T×C×H×W`.
- `scale` (`scale_opt = True`) — a per-`(B,T,C)` real amplitude, initialized to ones.

Both become `nn.Parameter`s. Init (`compute_init_tensor`, `ENUM_SLM_INIT`): `RANDOM` →
`init_variance · rand(...)` (tutorial uses `0.1π`), `ZEROS`, or `ONES`.

### Value → physical field
`SLM_PhaseOnly.forward(field, batch_idx)`:
1. `super().forward(batch_idx)` returns `(phases, scale)` for the requested batch.
2. `slm_field = torch.exp(1j · phases)` — **no explicit `[0, 2π]` wrap**; the exponential
   provides periodicity. (Optional bit-depth quantization exists but is off by default.)
3. Multiplies into the incident field (expanding a pupil dim), then applies `scale`.
4. Returns a fresh `ElectricField` reusing the incident wavelengths/spacing.

**The `scale` "secret sauce":** a learnable global brightness/energy factor. A strictly
unit-modulus phase-only element can't represent image energy; `scale` gives the optimizer that
degree of freedom, decoupling brightness from phase.

Sibling SLMs reuse the same store with a different mapping: `SLM_Complex_Cartesian` (raw complex),
`SLM_Complex_Polar` (`mag·e^{iφ}`), `SLM_Complex_DPAC` (`e^{iφ₁}/2 + e^{iφ₂}/2`).

### Multi-pattern state — `Modulator_Container`
For a dataset of `B` images, the container holds `n_slm_batches` groups of patterns
(`images_per_batch = dataset_size / n_slm_batches`). Two strategies:
- **GPU mode** (`store_on_gpu=True`): creates separate `ValueContainer` submodules
  `slm0, slm1, …`, all resident — all parameters registered at once.
- **Disk mode** (default): a single rolling `ValueContainer` (`self.values`) plus a temp dir.
  Each batch's state serializes to `SLM_XXXX.pt`. `load_single_slm_disk` swaps: if a different
  batch is requested it **saves the current one first** (no optimization progress lost), then
  `load_state_dict` copies weights **in place** so the optimizer's Parameter references stay
  valid. `forward` routes through `load_single_slm(batch_idx)`, so requesting a batch
  transparently pages it in.

Bulk persistence: `save_all_slms_into_folder` / `load_all_slms_from_folder`;
`set_images_per_batch` reconfigures the batch count and clears stale `.pt` files.

### Light sources
`Source.forward` builds a uniform-amplitude plane wave (`ones`), reshapes to 6D, applies a
scalar `scale`, and returns an `ElectricField`. `CoherentSource.create` defaults to RGB
`[432, 530, 630] nm`, `8 µm` pitch, `1000×1400`. Colour rides the **time** axis (temporal
multiplexing). An optional learnable `GaussianMixture` apodizes the source.

`PartialCoherentSource` models partial coherence as an **ensemble of independent coherent
modes** — sampled tilted plane waves or random-phase speckle (spatial), and sampled wavelengths
around each center (temporal). The modes live along the T/P axes and are **incoherently
averaged at the detector** (below), which is what produces partial coherence.

### Detector pipeline
`Detector.forward`: optional frequency zero-pad → **intensity** `|E|²` (`IntensityOperator`) →
`CoordinateSystemCombiner` (resample per-wavelength intensities onto a common grid, since
wavelengths propagate to different scales) → **`IncoherentAverager`** (mean over the channel/mode
axis — collapses partial-coherence modes) → **`AdaptiveAvgPool2d`** downsample to sensor
resolution (acts as a low-pass/anti-alias perceptual filter) → optional time→channel remux →
returns an `IntensityField`. The detector holds **no trainable parameters** — pure
differentiable transforms.

## File map

```
HolographicComponents/SLM_PhaseOnly.py        phase SLM (value → field)
HolographicComponents/Modulator_Container.py  multi-pattern GPU/disk state
HolographicComponents/ValueContainer.py       the trainable tensors (data_tensor, scale)
HolographicComponents/SLM_Complex_*.py        complex/polar/DPAC variants
HolographicComponents/SLM_Upsampler.py        pixel fill-ratio / DC term (optional)
LightSources/{Source,CoherentSource,PartialCoherentSource,GaussianMixture}.py
Sensors/{Detector,IntensityOperator,IncoherentAverager,CoordinateSystemCombiner,ImageNormalizer}.py
Material/, Pupils/                            DOE materials (dispersion); pupil functions
```

## Notes & gotchas

- **Where trainable parameters actually exist:** only `ValueContainer.{data_tensor, scale}`,
  optional `GaussianMixture` source apodization, optional `SLM_Upsampler` fill-ratio, and
  optional DOE `thickness`. Sources and the detector are otherwise parameter-free.
- **Disk-mode subtlety:** with `store_on_gpu=False`, only the currently-loaded batch's tensors
  are live `Parameter`s; other batches sit as `.pt` files and are swapped into the same
  Parameter objects — so optimizer state must be keyed per batch (see the per-batch optimizers
  in [04](04-optimization-and-data.md)).
- The SLM phase is an **unconstrained** real tensor mapped through `exp(iφ)` — no projection to a
  physical range; any range constraint is implicit in the exponential.
