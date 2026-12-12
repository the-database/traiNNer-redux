# Contributing
## Prerequisites
This project targets [Python 3.14](https://www.python.org/). [Visual Studio Code](https://code.visualstudio.com/) is the recommended IDE, with the [Pylance](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance), [Ruff](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff), and [YAML](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml) extensions.

This repo includes a tiny test dataset so it's ready to run the training pipeline out of the box, with no need to prepare your own dataset.

To set up your environment, do the following:
1. [Fork and clone the repository](https://docs.github.com/en/get-started/quickstart/fork-a-repo).
2. Create and activate a virtual environment (`python -m venv venv`, then `source venv/bin/activate` on Linux and macOS or `venv\Scripts\activate` on Windows).
3. [Install PyTorch](https://pytorch.org/get-started/locally/) with CUDA or whatever is most suitable for your hardware.
4. Install the project in editable mode with the extras the CI jobs use:
  `pip install -e .[dev,lmdb,onnx,scripts,segmentation]`

   `dev` has ruff, pyright and pytest. Pyright checks the whole project, including `convert_to_onnx.py` and the scripts, so it needs the other extras too, and some tests are skipped without them (`lmdb`, `scripts`) or need them (`onnx`, `segmentation`). With only `.[dev]`, pyright reports missing imports that CI doesn't.

## Launch training code

1. To start training, do one of the following:
   - In VS Code's Run and Debug tab, run the `Create SPAN_S training config` launch configuration once, which creates `options/train/SPAN/debug_SPAN_S.yml`. Then run the `Train SPAN_S` launch configuration to start debugging the training code.
   - Run the commands `python train.py --new span_s --name test_SPAN_S` and then `python train.py -opt ./options/train/SPAN/test_SPAN_S.yml` (change `span_s` to test a different architecture) to start training without debugging.
2. Verify that you see lines like the following within a few minutes, depending on your GPU speed. This is an example of the format: `...` stands for numbers that depend on your hardware and the run.
   ```
   ...
   INFO: Model [SRModel] is created.
   INFO: Start training from epoch: 0, iter: 0.
   INFO: [epoch:   0, iter:     100, lr:(...)] [performance: ... it/s, ... samples/s, data wait: ...] [eta: ...] [peak VRAM: ... GB] l_g_...: ... l_g_total: ...
   ```
3. Press `ctrl+C` to end the training run.

## PR Requirements

All PRs run the checks in `.github/workflows/lint.yml`, `.github/workflows/test.yml` and `.github/workflows/docs.yml` on Ubuntu with Python 3.14, and the tests also on Windows. To save time, run the same checks locally from the repo root before you push:

| CI job | Local command |
|---|---|
| formatting | `ruff format --check` (`ruff format` fixes it) |
| lint | `ruff check` (`ruff check --fix` fixes what it can) |
| pyright | `pyright` |
| generated-files | `python scripts/options/generate_all.py`, then `git status` must show no changes |
| tests, tests-windows | `pytest ./tests`, or the [VS Code test runner](https://code.visualstudio.com/docs/python/testing#_run-tests) |
| sphinx | `pip install -r docs/source/requirements.txt`, then `sphinx-build -W --keep-going -b html docs/source docs/build/html` (any warning, such as a broken link, fails it) |

CI runners on Linux and Windows have no GPU, so tests that need CUDA are skipped there. To check that your change passes without a GPU, run the tests with CUDA hidden: `CUDA_VISIBLE_DEVICES=-1 pytest ./tests` on Linux and macOS, or `set CUDA_VISIBLE_DEVICES=-1` (Command Prompt) or `$env:CUDA_VISIBLE_DEVICES="-1"` (PowerShell) and then `pytest ./tests` on Windows. Use `-1`, not an empty value: an empty value doesn't hide the GPU on Windows.

### Generated files

Some files are generated, so don't edit them by hand: change their inputs and run `python scripts/options/generate_all.py` from the repo root, then commit what it produces. The generated-files job runs the same command and fails if anything changes.

- The config templates in `options/_templates/{train,test,onnx}/`, from `scripts/options/*_default_options*.yml` and `traiNNer/archs/arch_info.py`.
- `schemas/redux-config.schema.json`, from `traiNNer/utils/redux_options.py`.
- `docs/source/config_reference.md`, `arch_reference.md` and `loss_reference.md`, from the option structs and the arch and loss registries.

The benchmark pages are generated too, but not by `generate_all.py` or CI, because they need a GPU: `docs/source/benchmarks.md` and `docs/source/resources/benchmark*x.csv` come from `scripts/benchmarking/benchmark_archs.py`, and the charts in `docs/source/resources/benchmark*x_*.png` from `scripts/benchmarking/generate_charts.py`.
