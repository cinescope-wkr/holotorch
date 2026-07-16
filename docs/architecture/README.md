# Holotorch Architecture Documentation

Reference documentation for the Holotorch codebase — a PyTorch framework for
**differentiable coherent light transport** / computer-generated holography (CGH).

> **Scope:** the `holotorch/` Python package.
> **Stack:** reflects this fork's modernized state — Python 3.12, torch 2.11+cu128,
> PyTorch Lightning 2.6.5, kornia 0.8.3. See the `modernize/*` branch history for the
> API-drift fixes that made the 2022-era code run on the current stack.

## How to read these docs

Start with **[00-overview.md](00-overview.md)** for the big picture — the forward-model
pipeline, the four layers, and a glossary. Then open the layer that concerns you.

| #  | Doc | Scope | Status | Verified @ |
|----|-----|-------|--------|------------|
| 00 | [overview](00-overview.md) | forward model, layer map, glossary | Complete | `1bbe2bc` |
| 01 | [field-datatypes](01-field-datatypes.md) | `ElectricField`/`IntensityField`, the 6D model, Spectra containers, FFT helpers | Complete | `1bbe2bc` |
| 02 | [optical-components](02-optical-components.md) | `CGH_Component`, propagators (ASM/FT), 4F system, DPAC, factories | Complete | `1bbe2bc` |
| 03 | [hardware-models](03-hardware-models.md) | SLM / `ValueContainer`, sources, detector | Complete | `1bbe2bc` |
| 04 | [optimization-and-data](04-optimization-and-data.md) | `Base_Setup`, the Lightning layer, datasets, PARAM/factory | Complete | `1bbe2bc` |
| —  | [known-issues](known-issues.md) | tracked bugs / rough edges | Living | `1bbe2bc` |

Status legend — **Complete**: subsystem covered · **Partial**: major pieces only ·
**Stub**: placeholder · **Living**: continuously appended.

## Maintaining these docs

These are meant to be **kept in sync with the code**, not a one-time snapshot.

1. **Reference by symbol, not by line.** Anchor every claim to `path.py` + `Class.method` —
   those survive edits. Line numbers **rot**; where one appears it is only a hint "as of the
   verified commit," written like `SLM_PhaseOnly.forward (≈L94 @1bbe2bc)`. If a line ref no
   longer matches, grep the symbol — the symbol is the source of truth.
2. **Every doc carries a `Verified against commit` header.** When you change a subsystem,
   update its doc and bump that header to the new commit; re-check its symbol references.
3. **New subsystem → new doc.** Copy the template below, add a row to the coverage table.
4. **Found a bug / rough edge?** Append it to [known-issues.md](known-issues.md) with a status
   (`Open` / `Fixed in <sha>`). When you fix one, flip its status and link the commit.
5. **Keep the architecture objective.** Research-specific extensions (e.g. probabilistic /
   variational CGH) belong in their own doc, not woven into this reference.

## Template for a new subsystem doc

```
# NN · Title
> Verified against commit `<sha>` · <one-line scope>

## Purpose
## Key modules & classes      (table: file → symbol → responsibility)
## How it works               (data flow / mechanisms)
## File map
## Notes & gotchas            (link tracked items to known-issues.md)
```
