# Scripts

The `scripts` folder holds helper scripts that are not part of training itself. Run them from the repo root with the virtual environment active, unless a script says otherwise. Scripts that use `traiNNer` import it from the repo, so either install the project (`pip install .` or `pip install -e .`) or run them from the repo root with the repo on the module path, for example `python -m scripts.benchmarking.benchmark_training`.

Each script has a status:

- **Supported**: used by train.py, CI or the tests, or documented for users. Keep these working and don't move them.
- **Legacy**: older data preparation and metric scripts from BasicSR. They still run, but most have their paths written into the file instead of command line options.
- **Research**: written for one experiment or benchmark. They may need a GPU, extra packages or specific datasets, and aren't kept up to date with the rest of the repo.

For scripts with an argument parser, run them with `--help` for the full list of options. Scripts without a command line interface are marked as such: edit the values in the file before running them.

## What CI and the tests depend on

- `scripts/options/generate_all.py` and the five generators it runs: the generated-files CI job runs `generate_all.py` and fails if any file changes.
- `scripts/options/generate_default_options.py` is also imported by `train.py`, which uses it to log how your config differs from the template it came from.
- `scripts/data_preparation/convert_to_vips.py` and `scripts/data_preparation/symlinks_to_manifest.py` are run by the tests (`tests/test_utils/test_data_wait.py`, `tests/test_data/test_manifest.py`), and so are `check_dataset.py`, `make_lr.py` and `tile_dataset.py` (`tests/test_scripts/test_data_preparation.py`). Those three share `scripts/data_preparation/_common.py`, which copies a few trainer rules (file listing, pairing, image loading) so the scripts don't import torch; the tests check the copies against the trainer.
- Pyright checks every script in CI, so the scripts must type-check with the `dev`, `onnx` and `scripts` extras installed.

## options: generated files (supported)

| Script | What it does | How to run |
|---|---|---|
| `options/generate_all.py` | Runs the five generators below from the repo root, in order. Run it after changing any of their inputs, and commit what it produces. | `python scripts/options/generate_all.py` |
| `options/generate_default_options.py` | Writes the config templates in `options/_templates/{train,test,onnx}/<ARCH>/` from `scripts/options/*_default_options*.yml` and `traiNNer/archs/arch_info.py`. | Through `generate_all.py` |
| `options/generate_schema.py` | Writes `schemas/redux-config.schema.json` from the option structs in `traiNNer/utils/redux_options.py`. | Through `generate_all.py` |
| `options/generate_docs_from_archs.py` | Writes `docs/source/arch_reference.md` from the arch registries. | Through `generate_all.py` |
| `options/generate_docs_from_losses.py` | Writes `docs/source/loss_reference.md` from the loss registry. | Through `generate_all.py` |
| `options/generate_docs_from_msgspec.py` | Writes `docs/source/config_reference.md` from the option structs. | Through `generate_all.py` |

The generators write to paths relative to the current folder, so if you run one on its own, run it from the repo root.

## data_preparation: datasets

| Script | Status | What it does | How to run |
|---|---|---|---|
| `data_preparation/check_dataset.py` | Supported | Checks a paired, HR-only or manifest dataset before training, with the trainer's pairing rules: files without a partner, same names apart from extension or letter case, hidden files, unreadable images, wrong HR/LR size ratio, images smaller than the patch, grayscale/color pairs. Prints a grouped summary and exits 0 (no problems), 1 (problems) or 2 (unusable command line). Doesn't read zips, `meta_info` or lmdb. | `python scripts/data_preparation/check_dataset.py --hr HR [HR ...] [--lr LR [LR ...]] [--scale N] [--filename-tmpl TMPL] [--lq-size SIZE \| --gt-size SIZE] [--verbose] [--report FILE]`, `--manifest FILE.tsv --scale N`, or `-opt CONFIG.yml` |
| `data_preparation/make_lr.py` | Supported | Makes LR images by downscaling every image in a folder tree, keeping subfolders, names, channels and bit depth. Replaces `create_lrs_bicubic_downscale.py` (same Catmull-Rom filter, the default) and `create_lrs_bicubic_chroma_subsample_downscale.py` (`--chroma-subsample`). | `python scripts/data_preparation/make_lr.py --input HR --output LR --scale N [--filter {catrom,mitchell,lanczos,linear,box,nearest}] [--chroma-subsample] [--jpeg-quality Q] [--png] [--workers N] [--overwrite] [--dry-run]` |
| `data_preparation/tile_dataset.py` | Supported | Cuts images into PNG tiles so training decodes less per crop; with `--lr` it cuts HR and LR images at matching positions with matching names. Can drop nearly blank tiles. Replaces `extract_subimages.py`. | `python scripts/data_preparation/tile_dataset.py --input HR --output HR_TILES --size N [--step N] [--min-size N] [--lr LR --lr-output LR_TILES --scale N [--filename-tmpl TMPL]] [--skip-flat T] [--workers N] [--overwrite] [--dry-run]` |
| `data_preparation/convert_to_vips.py` | Supported (tests) | Converts an image folder to libvips `.v` files, which load faster in training. Keeps the folder structure and file names, so convert HR and LR folders separately. | `python scripts/data_preparation/convert_to_vips.py INPUT OUTPUT [--workers N] [--overwrite]` |
| `data_preparation/symlinks_to_manifest.py` | Supported (tests) | Turns paired HR/LR folders of symlinks (used to repeat images) into a manifest file that lists each pair once with its repeat count, for the dataset's `manifest` option. | `python scripts/data_preparation/symlinks_to_manifest.py --gt HR_DIR --lq LR_DIR -o OUT.tsv [--group {gt,lq,none}] [--relative] [--overwrite]` |
| `data_preparation/create_lmdb.py` | Legacy | Packs DIV2K, REDS or Vimeo90K into LMDB files. The dataset paths are written in the file, and it needs the `lmdb` package, which isn't a dependency of the project (`pip install lmdb`; without it even `--help` fails). | Edit the paths in the `create_lmdb_for_*` function, then `python scripts/data_preparation/create_lmdb.py --dataset {DIV2K,REDS,Vimeo90K}` |
| `data_preparation/generate_meta_info_multidirectory_lr.py` | Legacy | Writes a text file with one `lr_path, hr_path` line per pair, for an HR folder and an LR folder that holds one subfolder per degradation. LR files are matched to HR files by name with a `.png` extension. The paired dataset's `meta_info` reader takes only the text before the first space of each line as the HR name, so it can't read this format. | `python scripts/data_preparation/generate_meta_info_multidirectory_lr.py --hr_folder HR --lr_folder LR --meta_info OUT.txt` |

## metrics

| Script | Status | What it does | How to run |
|---|---|---|---|
| `metrics/calculate_psnr_ssim.py` | Legacy | Prints PSNR and SSIM for each restored image against its ground truth and the average over the folder. | `python scripts/metrics/calculate_psnr_ssim.py --gt GT_DIR --restored RESTORED_DIR [--crop_border N] [--suffix SUFFIX] [--test_y_channel] [--correct_mean_var]` |

## benchmarking

| Script | Status | What it does | How to run |
|---|---|---|---|
| `benchmarking/benchmark_archs.py` | Supported, manual GPU run, no CLI | Measures inference speed and VRAM of every registered arch at each scale and writes `docs/source/benchmarks.md` and `docs/source/resources/benchmark{1,2,3,4}x.csv`. Needs a CUDA GPU; CI doesn't run it. | `python scripts/benchmarking/benchmark_archs.py` |
| `benchmarking/generate_charts.py` | Supported, manual run, no CLI | Reads `docs/source/resources/benchmark{2,3,4}x.csv` and writes the charts `docs/source/resources/benchmark{2,3,4}x_{fast,medium,slow,all}.png`. Needs the `scripts` extra (matplotlib, pandas). Run it after `benchmark_archs.py`. | `python scripts/benchmarking/generate_charts.py` |
| `benchmarking/benchmark_training.py` | Research | Runs short `train.py` jobs for one or more generators on paired images and reports update speed. Needs a CUDA GPU. Imports `scripts.benchmarking.benchmark_paired_training`, so run it as a module from the repo root. | `python -m scripts.benchmarking.benchmark_training --arch NAME [NAME ...] [--scale N] [--batch-size N] [--lr-size N] [--cuda-graph] ...` |
| `benchmarking/benchmark_paired_training.py` | Research | Runs four `train.py` jobs with SPANF3 on matched 2x pairs (made from the bundled sample images by default): with and without fused training, each with and without the decoded image cache, and reports crops per second. Needs a CUDA GPU. Writes to `tmp/` and `experiments/` and reads the bundled dataset relative to the current folder, so run it from the repo root. | `python scripts/benchmarking/benchmark_paired_training.py [--paired-root DIR] [--workers N] [--cache-mib N]` |
| `benchmarking/benchmark_span_training.py` | Research | Times SPANF3 forward, backward and optimizer steps on random data, with and without the fused training path. Needs a CUDA GPU. | `python scripts/benchmarking/benchmark_span_training.py [--preset {performance,balanced}] [--precision {fp32,bf16,fp16}] [--cuda-graph] ...` |

## hatx: HAT-X experiments (research)

Scripts from the HAT-X experiments. They use hardcoded dataset and checkpoint paths from those runs.

| Script | What it does | How to run |
|---|---|---|
| `hatx/hatx_init.py` | Builds a HAT-X starting checkpoint from a HAT-L aligned one, or scores a checkpoint on Urban100. | `python scripts/hatx/hatx_init.py VARIANT --src HAT_L_ALIGNED.safetensors --out INIT.safetensors`, or `python scripts/hatx/hatx_init.py VARIANT --ckpt CKPT.safetensors --eval datasets/benchmark/Urban100` |
| `hatx/split_pairs.py` | Holds out validation pairs from a symlinked paired dataset by source image, and writes symlinked train and cropped validation folders. | `python scripts/hatx/split_pairs.py SRC_DIR OUT_TRAIN OUT_VAL [--n 100] [--lq 256] [--seed 0]` |
| `hatx/gen_configs.py` | Writes the HAT-X training configs `options/train/hatx/4x_hatx_<variant>.yml`. No CLI. | Edit the variants and paths in the file, create `options/train/hatx`, then run it from the repo root |
| `hatx/gen_dn_configs.py` | Writes the HAT-X denoise fine-tune configs `options/train/hatx/4x_hatx_dn_<variant>.yml`. No CLI. | Same as `gen_configs.py` |

## training

| Script | Status | What it does | How to run |
|---|---|---|---|
| `training/train_vgg19.py` | Research | Trains a VGG19 (optionally antialiased) on ImageNet, as a backbone for the perceptual loss. | `python scripts/training/train_vgg19.py --data-path /path/to/imagenet [--model {vgg19,vgg19_bn}] [--antialiased] ...` |
