# Contributing
## Prerequisites
This project targets [Python 3.14](https://www.python.org/). [Visual Studio Code](https://code.visualstudio.com/) is the recommended IDE, with the [Pylance](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance), [Ruff](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff), and [YAML](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml) extensions.

This repo includes a tiny test dataset so it's ready to run the training pipeline out of the box, with no need to prepare your own dataset.

To set up your environment, do the following:
1. [Fork and clone the repository](https://docs.github.com/en/get-started/quickstart/fork-a-repo).
2. [Install PyTorch](https://pytorch.org/get-started/locally/) with CUDA or whatever is most suitable for your hardware.
3. Install other project dependencies including dev dependencies:
  `pip install -e .[dev]`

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

All PRs have the following build checks. To save time, you can run these tests locally to ensure your code passes these tests.
- Formatting and linting checks with Ruff
  - `ruff format`
  - `ruff check --fix`
- Static type checks with Pyright
  - `pyright`
- Unit tests with pytest
  - `pytest tests/` or use the [VS Code test runner](https://code.visualstudio.com/docs/python/testing#_run-tests).
