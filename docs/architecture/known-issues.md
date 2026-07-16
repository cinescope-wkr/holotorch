# Known Issues & Rough Edges
> Baseline observed at commit `1bbe2bc`; fixes linked below (modernize branch) · living document — append as you find/fix

A tracked list of bugs, traps, and sharp edges found while documenting the codebase. This is
an **unmaintained upstream** (facebookresearch/holotorch) being modernized in this fork, so
expect API drift and dead branches. When you fix one, move its row to **Fixed** and link the
commit.

Severity — **High**: can produce wrong results or crashes on a common path · **Med**: crashes
on an uncommon path, or silently misleads · **Low**: cosmetic, perf, or dead code.

## Open

| ID | Area | Issue | Sev | Status |
|----|------|-------|-----|--------|
| I-03 | complex `abs` on fields | Gradient of `|E|` is **NaN at zero** — a real phase-retrieval failure mode near dark pixels. Needs an eps or a smooth surrogate for robust optimization. Left open deliberately: adding an eps to `abs` would change numerics on every path, so it should be handled in the loss/objective, not globally. | Med | Open |
| I-10 | `ASM_Prop.compute_pad_size`, `Optical_Components/FT_Lens.py`, `Optical_Aperture`, `AbstractMask` | Dead/fragile branches: `pad_size == None` compared on a tensor; `FT_Lens._init_dimensions` and the base aperture/mask `forward` are empty `pass` stubs. Harmless today; clean up when touching those classes. | Low | Open |

## Fixed

| ID | Area | Issue | Status |
|----|------|-------|--------|
| I-01 | `Light`/`ElectricField` `abs`,`angle`,`cpu`,`get_intensity` | Docstrings claimed these detach from the graph — they do not. Clarified. | Fixed in `6cf402d` |
| I-02 | `ElectricField.abs`/`get_intensity` | Return amplitude `|E|`, not intensity `|E|²`. Documented explicitly. | Fixed in `6cf402d` |
| I-05 | `ASM_Prop` `linear_conv` | Docstring described the flag backwards (`True` = circular/no-pad, not linear). Corrected. | Fixed in `6cf402d` |
| I-06 | `WavelengthContainer.__str__` | Referenced an unimported `nm` → `NameError` on print. Imported `nm`. | Fixed in `6cf402d` |
| I-07 | `Spectrum` | Dead duplicate `values` getter + mis-named setter; `.to()` referenced undefined `self.device`. Removed/fixed. | Fixed in `6cf402d` |
| I-08 | `Light` early property defs | Dead, infinitely-recursive `wavelengths` property (shadowed). Removed. | Fixed in `6cf402d` |
| I-04 | `Expansion_setup`/`Simple_CGH` accessors | `.source` etc. read an undefined `self.component_dict`; worked only via an accidental `__getattr__` fallback. Added a real `Base_Setup.component_dict` property. | Fixed in `6601391` |
| I-09 | `SpacingContainer` scalar init | `.expand([1,1,2])` aliased dx/dy storage; an in-place write to one corrupted the other. Added `.contiguous()`. | Fixed in `96e5145` |
| I-11 | `Resize_Field.forward` | `torch.cuda.empty_cache()` on every forward (perf anti-pattern). Removed. | Fixed in `96e5145` |
| I-12 | `CustomTensorBoardLogger` | Import failed without the `tensorboard` package. Added `tensorboard` to dependencies (`pyproject.toml`). | Fixed in `93986b9` |
| F-01 | `Base_Lightning.py`, `Loggers/BaseLogger.py` | PL 2.0 removed `pytorch_lightning.loggers.base` (`LightningLoggerBase`→`Logger`, `LoggerCollection` deleted) and moved `cloud_io` to `lightning_fabric`. | Fixed in `1bbe2bc` |
| F-02 | `Base_Lightning.py` | `training_epoch_end` hook removed in PL 2.0 → renamed to `on_train_epoch_end`. | Fixed in `1bbe2bc` |
| F-03 | `Base_Lightning.logger` | In PL 2.x `Trainer(logger=None)` attaches a default logger lacking holotorch's `log_scalar`, crashing training. Property now returns a filtered list of compatible loggers. | Fixed in `1bbe2bc` |
| F-04 | `Base_Lightning.compute_psnr` | kornia ≥0.7 renamed `psnr(input=…)` → `psnr(image=…)`. | Fixed in `1bbe2bc` |
