# 02 · Optical Components & Propagators
> Verified against commit `1bbe2bc` · the `CGH_Component` base, free-space (ASM) and Fourier (lens/4F) propagation, encoders, factories

## Purpose

Defines the component base class shared by every optical element, the mechanism that makes
component attributes trainable, and the concrete propagators (free-space and Fourier) plus the
factory that builds them from config.

## Key modules & classes

| File | Symbol | Responsibility |
|------|--------|----------------|
| `Optical_Components/CGH_Component.py` | `CGH_Component(nn.Module)` | Base for every optical element; `add_attribute`, output hooks, pickle rehydration. |
| `utils/torch_buffer_switcher.py` | `add_attribute`, `helper_set_function` | The parameter/buffer switch behind `CGH_Component.add_attribute`. |
| `Optical_Propagators/Propagator.py` | `Propagator(CGH_Component)` | Thin abstract base (`pass`) for propagators. |
| `Optical_Propagators/ASM_Prop.py` | `ASM_Prop` | Band-limited Angular Spectrum Method (near-field free-space). |
| `Optical_Components/FT_Lens.py` | `FT_Lens` | Ideal Fourier-transform lens; recomputes output spacing. |
| `Optical_Components/Four_F_system.py` | `Four_F_system` | `lens1 → aperture → lens2` relay. |
| `Optical_Components/DPAC.py` | `DPAC` | Double-phase amplitude coding (complex → phase-only). |
| `Optical_Components/{SimpleMask,Radial_Optical_Aperture,Resize_Field}.py` | masks / resamplers | Learnable masks, hard apertures, grid resizing. |
| `ComponentWrapper/Propagator_Factory.py` | `create_propagator` | Builds `FT_Lens` or `ASM_Prop` from `PARAM_PROPAGATOR`. |

## How it works

### The component contract
`CGH_Component` **is** a `torch.nn.Module`. There is no enforced `forward` signature in the
base; by convention every component implements `forward(self, field: ElectricField) ->
ElectricField`, always constructing a **fresh** `ElectricField` rather than mutating in place.
Components compose freely because they all speak the same datatype (e.g. `Four_F_system.forward`
chains `lens1 → aperture → lens2`).

### ⭐ The optimizability switch (`add_attribute` + `_opt`)
The most important mechanism in the codebase. `add_attribute("x")` installs two `property`
descriptors on the **class**: `x` (backed by `_x`) and a companion flag `x_opt` (backed by
`_x_opt`). The `x` **setter is the switch** — on assignment it reads `x_opt` and calls
`register_parameter` (if `True` → trainable `nn.Parameter`) or `register_buffer` (if `False` →
fixed). Order matters: set `x_opt` *before* assigning `x`.

```python
self.add_attribute("z")   # ASM propagation distance
self.z_opt = z_opt         # choose trainable vs fixed
self.z     = init_distance # registration happens here
```

Used for: `ASM_Prop.z` (learnable propagation distance), `SimpleMask.mask` (learnable aperture),
`Radial_Optical_Aperture` radii (fixed buffers), and the SLM values (`ValueContainer`, see
[03](03-hardware-models.md)). Because the descriptors live on the class, unpickled objects lose
them — `CGH_Component.renitialize_attributes` re-installs them recursively at load time
(driven by `Base_Setup.load_pickle_object`).

### Output hooks
`add_output_hook()` registers a PyTorch `register_forward_hook` whose `SaveOutput` callable
appends each `module_out.detach().cpu()` (the outgoing `ElectricField`) to a list. This captures
the field at any plane **without editing `forward`**. `outputs`, `clear_outputs()`,
`remove_output_hook()` manage it.

### `ASM_Prop` — Angular Spectrum Method
Free-space near-field diffraction. Kernel built in `create_kernel`:
1. Normalized frequency grid `Kx, Ky` (lazy, regenerated only when H/W change via the `shape`
   setter); stored as buffers.
2. Convert to physical angular frequencies using the field's `dx, dy` and wavelength.
3. Transfer-function phase — `FULL_KERNEL`: `ang = -z·√(k² − K²)`; `PARAXIAL_KERNEL`: a
   sqrt-free Fresnel approximation.
4. **Band-limiting** (Matsushima 2009): a binary frequency mask suppressing aliased frequencies
   that the grid can't support at distance `z`.
5. `kernel = H_filter · exp(1j · H_filter · ang)`.

`forward` FFTs the field, multiplies by the kernel (broadcast over B and P), inverse-FFTs.
**ASM preserves pixel spacing.** Note `linear_conv=True` means *no padding* (circular
convolution) — the docstring is inverted (I-05).

### `FT_Lens` and `Four_F_system`
A Fourier lens maps a field to its Fourier-plane field via `ft2`/`ift2`. The critical optical
detail is spacing: `calculate_output_spacing` applies `dx_out = λ·|f| / (N · dx_in)` and stores
a center-wavelength-normalized variant so all wavelengths share a common grid (partial
coherence). `Four_F_system` chains two `FT_Lens` with a pupil between them; its aperture is a
learnable `SimpleMask` or a hard `Radial_Optical_Aperture`, and it re-initializes the aperture
to the Fourier-plane sampling on resize.

### `DPAC` — double-phase amplitude coding
Encodes a complex target into a **phase-only** pattern. `double_phase_amp_phase` splits each
pixel into two phase candidates `φ ∓ acos(amp)` (their phasor sum reproduces `amp·e^{iφ}`) and
spatially multiplexes them — default `CHECKERBOARD`. Returns a **bare tensor**, not an
`ElectricField` (it's an encoder, not a propagator).

### Propagator factory + PARAM
`create_propagator(prop: PARAM_PROPAGATOR)` switches on `prop.prop_type`: `FOURIER → FT_Lens`,
`ASM → ASM_Prop` (mapping `pad → not linear_conv`). `PARAM_PROPAGATOR` is a plain config bag
(default `focal_length=35mm`, `prop_type=FOURIER`). This is the general **PARAM → factory →
registered nn.Module** pattern used across the framework (see [04](04-optimization-and-data.md)).

## File map

```
Optical_Components/CGH_Component.py     base class + hooks + add_attribute
Optical_Components/{FT_Lens,Four_F_system,DPAC}.py   Fourier optics + encoder
Optical_Components/{SimpleMask,Radial_Optical_Aperture,AbstractMask,Optical_Aperture,Resize_Field}.py
Optical_Propagators/{Propagator,ASM_Prop}.py    free-space propagation
utils/torch_buffer_switcher.py          the parameter/buffer switch
ComponentWrapper/{Propagator_Factory,PARAM_PROPAGATOR}.py   factory + config
```

## Notes & gotchas

- **Extension recipe:** to add a component, subclass `CGH_Component`, implement
  `forward(field)->field`; make any tunable quantity learnable via `add_attribute` + `_opt`;
  regenerate shape-dependent buffers lazily in a `shape` setter (as ASM/4F do).
- **New propagator type:** add an `ENUM_PROP_TYPE` value, a `PARAM_*` field, a branch in
  `create_propagator`, and (for declarative setups) a branch in
  `Base_Setup.create_component_from_param`.
- Tracked rough edges in [known-issues.md](known-issues.md): I-05 (`linear_conv` inverted),
  I-10 (dead branches / empty stubs), I-11 (per-forward `empty_cache` / host sync in ASM).
