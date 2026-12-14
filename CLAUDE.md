# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

traiNNer-redux trains PyTorch models for image/video super-resolution and restoration (a BasicSR descendant). Trained models are run in chaiNNer, so Spandrel weight compatibility matters.

## Commands

Activate the venv first: `source venv/bin/activate` (Linux, macOS), `source venv/Scripts/activate` (Git Bash on Windows) or `venv\Scripts\activate` (cmd, PowerShell).

```bash
pip install -e .[dev,lmdb,onnx,scripts,segmentation]   # what the CI test, pyright and generated-files jobs install

ruff format && ruff check --fix
pyright
pytest tests/
pytest tests/test_archs/test_archs.py -k "span"

python train.py --new span_s            # creates options/train/SPAN/4x_SPAN_S.yml from a template
python train.py -opt options/train/SPAN/4x_SPAN_S.yml   # saves experiments/4x_SPAN_S/models/net_g_ema_1000.safetensors at update 1000
python test.py --new span_s             # creates options/test/SPAN/4x_SPAN_S.yml, which runs that model
python test.py -opt options/test/SPAN/4x_SPAN_S.yml
python convert_to_onnx.py --new span_s  # creates options/onnx/SPAN/4x_SPAN_S.yml
python convert_to_onnx.py -opt options/onnx/SPAN/4x_SPAN_S.yml
```

The templates train and test on the 4x sample data in `datasets/`. With `--scale 2` (and `--name`), training stops at startup because the sample pairs aren't 2x; point the config's `dataroot_gt`/`dataroot_lq` at 2x data first.

Keep `-e` in every `pip install` of this repo: a plain `pip install .` installs a copy of `traiNNer` in site-packages, which scripts in `scripts/` and `pytest` import instead of the repo and `git pull` doesn't update.

The checked-in sample dataset in `datasets/` lets shipped configs run without any data prep. Output is written to `experiments/<name>/` (train) or `results/<name>/` (test).

## Architecture

**Discovery by filename.** Every `*_arch.py`, `*_loss.py` and `*_dataset.py` is auto-imported and registers itself through a decorator from `traiNNer/utils/registry.py`. Registry keys are lowercased names, so `type: span_f64` resolves to the function `span_f64`.

**Arch registries.** `build_network` checks `SPANDREL_REGISTRY` first (state dicts must stay Spandrel-loadable), then `ARCH_REGISTRY` (traiNNer-only), then `TESTARCH_REGISTRY` (experimental, undocumented). Arch files are self-contained: never import from another `*_arch.py`; copy the shared code instead.

**Config.** YAML is decoded into strict msgspec Structs (`traiNNer/utils/redux_options.py`, `forbid_unknown_fields`), so every new YAML key needs a Struct field. Derived values are filled in by `traiNNer/utils/options.py`. The parsed config is a global singleton (`traiNNer/utils/config.py`). Loading a config from `options/_templates/` is rejected. User configs live in `options/{train,test,onnx}/<ARCH>/`, which are gitignored; `--new` on `train.py`, `test.py` and `convert_to_onnx.py` creates them from a template (`create_config` in `options.py`).

**Training batches are uint8.** `build_dataloader` sets `keep_uint8` on the training dataset, so `BaseDataset.to_tensor` returns 8-bit images as uint8 there (float32 everywhere else) and the model's `feed_data` makes them float32 on the GPU through `batch_to_device`. Call `to_tensor` last in a dataset's `__getitem__`, and move batch tensors with `batch_to_device`.

**Model class.** `build_model` chooses it from config flags, not from a `type` key: `high_order_degradation` → `RealESRGANModel`/`RealESRGANPairedModel`, `network_ae` alone → `AEModel`, otherwise `SRModel`.

**`traiNNer/archs/arch_info.py`** catalogs every arch: variants, scales, official training settings, and capability sets (`ARCHS_WITHOUT_FP16`, `ARCHS_WITHOUT_CHANNELS_LAST`, `REQUIRE_32_HW`/`REQUIRE_64_HW`, `TEMPORAL_ARCHS`). The options generator, tests and ONNX export all read it, so add an entry for each new arch. New archs are picked up by `tests/test_archs/test_archs.py` automatically; list exclusions and unsupported scales in that file.

To deprecate an arch, add it to `DEPRECATED_ARCHS` in `arch_info.py` with a reason (usually its replacement), then run `generate_all.py` and delete its template folders. Keep the arch registered and its other `arch_info.py` entries and tests, so existing models still load. Never change a released arch's state dict layout in place: register the changed version under a new name (like `temporalspanv2`) and deprecate the old one.

## Generated files

Don't hand-edit these. Change the inputs, then run `python scripts/options/generate_all.py` from the repo root and commit what it produces. CI runs it too and fails if any generated file changes.

| Output | Generator | Inputs |
|---|---|---|
| `options/_templates/{train,test,onnx}/<ARCH>/*.yml` | `scripts/options/generate_default_options.py` | `scripts/options/*_default_options*.yml`, `arch_info.py` |
| `schemas/redux-config.schema.json` | `scripts/options/generate_schema.py` | `redux_options.py` |
| Reference docs in `docs/source/` | `scripts/options/generate_docs_from_{archs,losses,msgspec}.py` | registries, `redux_options.py` |

These are generated too, but not by `generate_all.py` or CI: they need a manual GPU run.

| Output | Generator | Inputs |
|---|---|---|
| `docs/source/benchmarks.md`, `docs/source/resources/benchmark*x.csv` | `scripts/benchmarking/benchmark_archs.py` (CUDA GPU) | arch registries, `arch_info.py` |
| `docs/source/resources/benchmark*x_*.png` | `scripts/benchmarking/generate_charts.py` | `docs/source/resources/benchmark{2,3,4}x.csv` |
