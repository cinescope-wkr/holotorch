# 01 · Field Datatypes & Optical Algebra
> Verified against commit `1bbe2bc` · the 6D field object, physical-unit containers, dimension algebra, FFT helpers

## Purpose

Defines the central data object — a **light field** — and the algebra that carries physical
units (wavelength, pixel pitch) alongside the raw tensor and broadcasts them against the 6D
layout. Everything downstream (components, propagators, setups) speaks this datatype.

## Key modules & classes

| File | Symbol | Responsibility |
|------|--------|----------------|
| `CGH_Datatypes/Light.py` | `Light` | Base field. Bundles `data` + `wavelengths` + `spacing`; provides visualization, arithmetic, slicing, `save`, `zeros`/`ones`. **Plain class, not `nn.Module`.** |
| `CGH_Datatypes/ElectricField.py` | `ElectricField(Light)` | Complex field. `abs()`/`angle()`/`get_intensity()` reduce to an `IntensityField`. |
| `CGH_Datatypes/IntensityField.py` | `IntensityField(Light)` | Real-valued field (intensity / phase maps); overrides arithmetic to keep the subtype. |
| `Spectra/WavelengthContainer.py` | `WavelengthContainer(nn.Module)` | Per-channel wavelengths (buffer-backed) + broadcast to `BTPC`. |
| `Spectra/SpacingContainer.py` | `SpacingContainer(nn.Module)` | Pixel pitch `(dx, dy)` per `(T, C)`; canonical shape `[T, C, 2]`. |
| `Spectra/Spectrum.py` | `Spectrum(nn.Module)` | Wavelengths + irradiance spectrum with `Interp1d` interpolation. |
| `utils/Dimensions.py` | `TensorDimension` + layout subclasses | Axis bookkeeping and broadcast-shape computation. |
| `utils/transformer_6d_4d.py` | `transform_6D_to_4D` / `transform_4D_to_6D` | Collapse `B·T·P ↔ batch` to reuse 4D torch kernels. |
| `utils/Helper_Functions.py` | `ft2` / `ift2` | Centered unitary 2D FFT. |
| `utils/units.py` | `nm, um, mm, …` | SI unit scale factors (everything is SI internally). |

## How it works

### The 6D model `B × T × P × C × H × W`
Axis positions are fixed constants on `Light` (`_BATCH=0 … _WIDTH=5`). Named accessors
(`num_batches`, `height`, …) index `self.data.shape`. The rank-6 contract is **asserted only
in `ElectricField.like` / `IntensityField.like`** (`assert data.ndim == 6`); the base
`Light.__init__` only checks `torch.is_tensor(data)`, so a raw `Light` can hold non-6D data.

### Fields carry their own units
Every field bundles three payloads plus a `FIELD_IDENTIFIER` tag (`NOTHING/MEASURED/PATTERN/
TARGET`): the `data` tensor, a `WavelengthContainer` (C-axis physics), and a `SpacingContainer`
(H/W pixel pitch). Scalars passed to the constructor are auto-promoted to containers. Every op
that returns a new field re-passes `wavelengths`/`spacing`/`identifier` **by reference** —
there is **no automatic unit validation** (see I-02 caveat about amplitude vs intensity).

### Containers are `nn.Module`s with *buffers*, not parameters
`WavelengthContainer` and `SpacingContainer` register their tensors via `register_buffer`
(`_data_tensor`). Consequence: they **move with `.to(device)`** but are **not trainable** and
do **not** appear in `model.parameters()`. To make wavelength/spacing learnable you would
register `Parameter`s yourself.

### Dimension algebra (`utils/Dimensions.py`)
`TensorDimension` records each axis's position (`idx_batch`, `idx_channel`, …). The key helper
`get_new_shape(new_dim)` computes a view-shape that maps a small metadata tensor into a target
layout, filling absent axes with `1` — this is how a `[T, C]` wavelength tensor broadcasts
against `[B, T, P, C, H, W]` field data. Named layouts include `BTPCHW` (the field layout),
`BTPC` (wavelength broadcast target), and `TCD` (spacing). The `transform_6D_to_4D`/`4D_to_6D`
round-trip folds `B·T·P` into one axis so ops can call standard 4D kernels; it is a pure
reshape, hence **autograd-safe**.

### FFT conventions (`ft2`/`ift2` → `perform_ft`)
- **Unitary**: default `norm='ortho'` (forward and inverse each scale by `1/√N`).
- **Centered**: an fftshift sandwich `fftshift(fft2(fftshift(x)))` centers both spatial and
  frequency origins (optics convention).
- Optional `delta**2` physical scaling; operates on the last two dims so it works on 6D fields.
- Consumers: `ASM_Prop`, `FT_Lens` (via `my_ft`), `Resize_Field`.

### Autograd flow
Gradients flow through `data` for arithmetic, `abs`/`angle`, indexing, `log`, `rescale`, and
all propagators (differentiable FFT/interpolate). Gradients are blocked only at explicit
`detach()`/`cpu()`, the visualization/`save` paths, and `WavelengthContainer.write_data_tensor`
(a `no_grad` + `copy_`).

## File map

```
CGH_Datatypes/{Light,ElectricField,IntensityField}.py   field types
Spectra/{WavelengthContainer,SpacingContainer,Spectrum}.py   unit containers
utils/Dimensions.py        dimension/axis algebra
utils/transformer_6d_4d.py 6D↔4D reshape
utils/Helper_Functions.py  ft2/ift2 (+ set_default_device, tt)
utils/units.py             SI scale factors
utils/Enumerators.py       FIELD_IDENTIFIER, DIM, UNITS, plot enums
```

## Notes & gotchas

- **Fields are not `nn.Module`s** — only the unit containers are. There is **no unified
  `field.to(device)`**; to move a field to GPU you must move `field.data`, `field.wavelengths`,
  and `field.spacing` individually. This bites when propagating on GPU.
- Tracked rough edges in [known-issues.md](known-issues.md): I-01 (misleading `abs`/`angle`
  docstrings), I-02 (`abs()` returns `|E|`, not `|E|²`), I-03 (`abs` NaN gradient at 0),
  I-06 (`WavelengthContainer.__str__` NameError), I-07 (`Spectrum` duplicate property),
  I-08 (`Light` recursive early properties), I-09 (`SpacingContainer` shared-memory `expand`).
