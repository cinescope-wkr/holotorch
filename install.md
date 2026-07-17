# Installation

Holotorch runs on **Python 3.9+** (tested on 3.12) with **PyTorch 2.x** and
**PyTorch Lightning 2.x**. After these steps `import holotorch` works from any
directory and the example notebook runs end to end.

## 1. Clone with submodules

Holotorch vendors a few small helper libraries as git submodules, so clone
recursively (or initialize them afterwards):

```bash
git clone --recurse-submodules https://github.com/cinescope-wkr/holotorch.git
cd holotorch

# if you already cloned without --recurse-submodules:
git submodule update --init --recursive
```

## 2. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

(Conda works too: `conda create -n holotorch python=3.12 && conda activate holotorch`.)

## 3. Install PyTorch for YOUR GPU — do this first

PyTorch is installed separately because the correct build depends on your
CUDA/GPU. Pick the command from <https://pytorch.org/get-started/locally/>.
Examples:

```bash
# NVIDIA, CUDA 12.8 — required for Blackwell / RTX 50-series (e.g. RTX 5090):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# NVIDIA, CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only:
pip install torch torchvision
```

> ⚠️ The original upstream instructions used CUDA 11.3 (`cu113`), which does
> **not** support recent GPUs. Match the build to your hardware.

## 4. Install Holotorch (editable)

```bash
pip install -e .
```

This puts `holotorch` on your path, so `import holotorch` works from any
directory — **no `PYTHONPATH` needed**. All remaining dependencies install
automatically.

Optional extras:

```bash
pip install -e ".[imagej]"   # interactive Fiji/ImageJ viewer (needs a JDK)
pip install -e ".[dev]"      # black formatter
```

## 5. Verify

```bash
python -c "import holotorch, torch; print('holotorch OK; cuda:', torch.cuda.is_available())"
```

## 6. Run the example notebook

```bash
pip install jupyter          # if not already installed
jupyter notebook SIGGRAPH_Tutorial/tutorial.ipynb
```

The notebook runs top-to-bottom on the modern stack (PyTorch Lightning 2.x).

## Optional: DIV2K dataset (neural etendue-expansion section)

The tutorial's neural-etendue section trains on the DIV2K image set. The
notebook downloads `DIV2K_valid_HR` automatically on first run, or fetch it
manually into `ExampleImages/div2k/`:

```
https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
```

(This dataset is large and is gitignored — it is not part of the repo.)

## Troubleshooting

- **`torch.cuda.is_available()` is `False` on a supported GPU** — you likely
  installed a CPU or wrong-CUDA PyTorch build. Reinstall torch with the index
  URL matching your driver (step 3).
- **`ModuleNotFoundError: holotorch`** — run `pip install -e .` from the repo
  root, and make sure the submodules are initialized (step 1).
- **Architecture reference** — see [docs/architecture/](docs/architecture/).
