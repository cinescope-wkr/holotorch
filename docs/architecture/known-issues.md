# Known Issues & Rough Edges
> Verified against commit `1bbe2bc` · living document — append as you find/fix

A tracked list of bugs, traps, and sharp edges found while documenting the codebase. This is
an **unmaintained upstream** (facebookresearch/holotorch) being modernized in this fork, so
expect API drift and dead branches. When you fix one, flip **Status** to `Fixed in <sha>` and
link the commit.

Severity — **High**: can produce wrong results or crashes on a common path · **Med**: crashes
on an uncommon path, or silently misleads · **Low**: cosmetic, perf, or dead code.

## Open

| ID | Area | Issue | Sev | Status |
|----|------|-------|-----|--------|
| I-01 | `CGH_Datatypes/Light.py` — `abs()`, `angle()` | Docstrings say the data is *detached*; it is **not** — gradients keep flowing. Anyone relying on the docstring to stop gradients will silently keep the graph. | Med | Open |
| I-02 | `CGH_Datatypes/ElectricField.py` — `abs()`, `get_intensity()` | Return **amplitude `|E|`, not intensity `|E|²`**. Loss/metrics expecting optical intensity must square explicitly. Naming invites the mistake. | Med | Open |
| I-03 | complex `abs` on fields | Gradient of `|E|` is **NaN at zero** — a real phase-retrieval failure mode near dark pixels. Needs an eps or a smooth surrogate for robust optimization. | Med | Open |
| I-04 | `Optical_Setups/Expansion_setup.py`, `Simple_CGH.py` — component accessors | `.source/.slm/.propagator/…` getters read `self.component_dict[...]`, which is **never defined anywhere**. Works only because the `AttributeError` falls through to `nn.Module.__getattr__` and resolves from `_modules`. Fragile; breaks any refactor that trusts the literal lookup. | Med | Open |
| I-05 | `Optical_Propagators/ASM_Prop.py` — `linear_conv` | Flag meaning is **inverted vs the docstring**: `linear_conv=True` actually means *no padding* (circular/wrap convolution); `False` pads to suppress wrap-around. | Med | Open |
| I-06 | `Spectra/WavelengthContainer.py` — `__str__` | References `nm`, which is **not imported** in the module → printing a container raises `NameError`. | Low | Open |
| I-07 | `Spectra/Spectrum.py` | Duplicate `values` property + mis-named setter (`sigma_wavelengths`); `.to()` reads `self.device`, which is **never defined**. | Low | Open |
| I-08 | `CGH_Datatypes/Light.py` — early property defs | The first `wavelengths`/`spacing` getters recurse infinitely (`return self.wavelengths`); they are shadowed by the correct `_`-backed versions later. Harmless only due to definition order — a maintenance trap. | Low | Open |
| I-09 | `Spectra/SpacingContainer.py` — scalar init | Uses `.expand(...)`, producing a memory-shared, non-contiguous tensor; a later in-place write can corrupt shared storage. | Low | Open |
| I-10 | `ASM_Prop.compute_pad_size`, `Optical_Components/FT_Lens.py`, `Optical_Aperture`, `AbstractMask` | Dead/fragile branches: `pad_size == None` compared on a tensor; `FT_Lens._init_dimensions` and the base aperture/mask `forward` are empty `pass` stubs. | Low | Open |
| I-11 | perf — `Optical_Components/Resize_Field.py`, `ASM_Prop.py` | `Resize_Field.forward` calls `torch.cuda.empty_cache()` **every** forward; ASM computes `field.abs().max().cpu()` (a host-device sync) each call. Costly inside an optimization inner loop. | Low | Open |
| I-12 | `Loggers/CustomTensorBoardLogger.py` | Imports fine but needs the `tensorboard` package (not in `requirements.txt`); import fails without it. Not on the tutorial path. | Low | Open |

## Fixed

| ID | Area | Issue | Status |
|----|------|-------|--------|
| F-01 | `Lightning_Modules/Base_Lightning.py`, `Loggers/BaseLogger.py` | PL 2.0 removed `pytorch_lightning.loggers.base` (`LightningLoggerBase`→`Logger`, `LoggerCollection` deleted) and moved `cloud_io` to `lightning_fabric`. | Fixed in `1bbe2bc` |
| F-02 | `Base_Lightning.py` | `training_epoch_end` hook removed in PL 2.0 → renamed to `on_train_epoch_end`. | Fixed in `1bbe2bc` |
| F-03 | `Base_Lightning.logger` | In PL 2.x `Trainer(logger=None)` attaches a default logger lacking holotorch's `log_scalar`, crashing training. Property now returns a filtered list of compatible loggers. | Fixed in `1bbe2bc` |
| F-04 | `Base_Lightning.compute_psnr` | kornia ≥0.7 renamed `psnr(input=…)` → `psnr(image=…)`. | Fixed in `1bbe2bc` |
