# 04 · Optimization, Setups & Data
> Verified against commit `1bbe2bc` · the setup container, the Lightning training layer, datasets, the PARAM/factory config system

## Purpose

Ties the components into a runnable forward model (`Base_Setup`), drives optimization
(PyTorch Lightning), feeds it target images (datasets/datamodule), and provides a declarative
config layer (PARAM bags + factories) for assembling systems.

## Key modules & classes

| File | Symbol | Responsibility |
|------|--------|----------------|
| `Optical_Setups/Base_Setup.py` | `Base_Setup(CGH_Component)` | Forward-model container; component registration; pickle save/load. |
| `Optical_Setups/Expansion_setup.py` | `Expansion_setup(Base_Setup)` | Concrete forward model (source→slm→expander→pupil→prop→detector). |
| `Optical_Setups/Simple_CGH.py` | `Simple_CGH(Base_Setup)` | SLM-only variant (no expander). |
| `Lightning_Modules/Base_Lightning.py` | `Base_Lightning(pl.LightningModule)` | Training scaffold: manual optimization, metrics, logging, loss/PSNR/SSIM. |
| `Lightning_Modules/SLM_Lightning.py` | `SLM_Lightning` | Optimizes SLM patterns (one Adam per SLM batch). |
| `Lightning_Modules/Neural_Expander_Lightning.py` | `Neural_Expander_Lightning` | Alternating SLM + shared-expander optimization. |
| `CGH_Datasets/HoloDataModule.py` | `HoloDataModule(pl.LightningDataModule)` | DataLoader wrapper; GPU preloading; `IntensityField` batches. |
| `CGH_Datasets/{Single_Image,Directory_Image}_Dataset.py`, `DataTransformer.py` | datasets | Image → normalized 5D tensor. |
| `ComponentWrapper/PARAM_*.py`, `*_Factory.py` | config bags + `create_*` | Declarative component assembly. |

## How it works

### `Base_Setup` — the forward-model container
`Base_Setup` is a `CGH_Component` (hence `nn.Module`). `add_component(name, component)` accepts
a live component **or** a `PARAM_*` bag (converted via `create_component_from_param`) and
registers it as a named submodule so it appears in `state_dict`/`parameters()`. `forward` is
abstract. Persistence: `save_model` pickles the whole setup; `load_pickle_object` unpickles then
**re-registers modules and calls `renitialize_attributes`** to rebuild the dynamic
`add_attribute` property descriptors (which are class-level and lost on unpickle).

### `Expansion_setup.forward` — the pipeline
Chains `source → slm(batch_idx) → expander → pupil → propagator → detector` and returns an
`IntensityField`. `__normalize_output_to_be_unit_mean__` runs one forward under `no_grad` and
sets `source.scale = 1/√(mean_intensity)` so the detector output has unit mean. `Simple_CGH` is
the same minus the expander.

> ⚠️ The `.source/.slm/.propagator/…` accessors read `self.component_dict[...]`, which is
> **never defined**; they work only via an `nn.Module.__getattr__` fallback. Fragile — see
> [known-issues.md](known-issues.md) I-04.

### The Lightning training layer
`Base_Lightning` sets **`self.automatic_optimization = False`** — the defining choice. Every
`training_step` drives `zero_grad`/`manual_backward`/`step` by hand, which is what makes custom
objectives and alternating optimization straightforward.
- **Metrics**: running CPU tensors `list_loss`, `list_psnr`, `list_ssim`, appended each batch by
  `on_train_batch_end → log_val`, and forwarded to loggers via `log_scalar`. (`self.count_batches`
  is the global step.)
- **Loss = intensity MSE**: `compute_loss(output, target) = ((output − target).data.abs()²).mean()`
  where both are `IntensityField`s (detector output is `|E|²`). **No perceptual/SSIM term is in
  the training loss** — PSNR/SSIM are metrics only (`kornia.metrics`).
- **Targets**: the raw image tensor from the batch is wrapped inline as an `IntensityField` in
  `training_step`.

**`SLM_Lightning`** — `configure_optimizers` creates **one Adam per SLM batch**, each with two
param groups (`data_tensor` at `lr_slm`, `scale` at `lr_scale`); it loads that batch's
`ValueContainer` first (matching the disk/GPU paging in [03](03-hardware-models.md)).
`training_step`: page in batch → `forward` → `compute_loss`/`compute_psnr` →
`manual_backward` → that batch's `optimizer.step()`.

**`Neural_Expander_Lightning`** (subclass) — adds a single Adam over the expander's parameters.
`training_step` is **two-phase**: while `it < num_preinitialize`, defer to the SLM-only step
(warm-start); then jointly zero-grad both, one `forward`, one `manual_backward`, and step **both**
optimizers. Not adversarial — both update from the same backward pass.

### Data layer
`HoloDataModule` wraps a dataset in a `DataLoader` (`drop_last=True`). `preload_dataset(device)`
moves the whole dataset to GPU (`GPU_Dataset`) and rebuilds the loader — important for speed.
`get_batch_IF` normalizes the collate shape and returns `IntensityField`(s).

**Image → target tensor (`DataTransformer`)**: expand grayscale, drop alpha, crop to aspect,
optional RGB→gray, resize (minus border), optional pad, **mean-normalize**, then `image[None,
None]` → a **5D** `1×1×C×H×W` tensor. The DataLoader's collate prepends the batch dim → **6D**
`B×T×P×C×H×W`, the layout the forward model expects. Metric helpers collapse 6D→4D for kornia.

`Single_Image_Dataset` serves one transformed image for `data_sz` indices;
`Directory_Image_Dataset` globs a folder (e.g. DIV2K) with optional `.pt` caching;
`Factory_Dataset.create_data_module(PARAM_DATASET)` selects the dataset class by
`TYPE_dataloader` and wraps it in a `HoloDataModule`.

### PARAM / factory config system
`PARAM_COMPONENT` subclasses (`PARAM_SLM`, `PARAM_SOURCE`, `PARAM_PROPAGATOR`, `PARAM_DETECTOR`,
`PARAM_EXPANDER`, `PARAM_DATASET`, …) are plain class-attribute config bags. Each `create_*`
factory turns a bag into a concrete `nn.Module` (`create_slm` dispatches on `SLM_TYPE`, etc.).
Flow: `PARAM_* → Base_Setup.create_component_from_param → factory → add_component`. Because
`Expansion_setup.__init__` accepts PARAM objects per slot, a whole system can be declared as
config and built by the factories.

## File map

```
Optical_Setups/{Base_Setup,Expansion_setup,Simple_CGH}.py   forward-model containers
Lightning_Modules/{Base_Lightning,SLM_Lightning,Neural_Expander_Lightning}.py   training
CGH_Datasets/{HoloDataModule,Single_Image_Dataset,Directory_Image_Dataset,
              GPU_Dataset,DataTransformer,Factory_Dataset,CGH_Dataset}.py   data
ComponentWrapper/{PARAM_*,*_Factory}.py                     config + factories
Loggers/{BaseLogger,CustomTensorBoardLogger}.py            custom Lightning loggers
```

## Notes & gotchas

- **Manual optimization is deliberate.** Because `automatic_optimization=False`, swapping the
  objective is local: edit `compute_loss` or the `training_step` loss expression; add param
  groups in `configure_optimizers`. Nothing else needs to change.
- **Per-batch optimizers pair with per-batch SLM paging** — the optimizer for a batch is created
  after that batch's `ValueContainer` is loaded, so their Parameter references match.
- Tracked rough edges in [known-issues.md](known-issues.md): I-04 (`component_dict` undefined),
  plus the modernization fixes F-01…F-04 that made this layer run on PL 2.x.
