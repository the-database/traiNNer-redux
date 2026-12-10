# Troubleshooting

Common errors and warnings, with the message as traiNNer-redux prints it, what causes it and how to fix it. Messages in tracebacks are shortened with `...` where they contain paths or numbers from your setup.

## Before training starts

### CUDA is not available

```text
RuntimeError: CUDA is not available. Please ensure that you have a GPU with CUDA
support and that you have installed the correct CUDA-enabled version of PyTorch.
You can check the installation guide at https://pytorch.org/get-started/locally/
```

`train.py` needs a GPU that PyTorch can use: an NVIDIA GPU with a CUDA build of PyTorch, or an AMD GPU on Linux with a ROCm build. This error means PyTorch found none. Check what is installed, with the virtual environment active:

```shell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- A version ending in `+cpu`, or `False` on a machine with an NVIDIA GPU, means a CPU-only PyTorch is installed. Run `install.bat` (Windows) or `./install.sh` (Linux) again, which installs the CUDA build.
- With an AMD GPU, install the ROCm build as described in [Getting Started](getting_started.md).
- If the CUDA build is installed and the GPU still isn't found, update the NVIDIA driver. Inside a container or VM, the GPU must be passed through to it.

`train.py --new` doesn't need a GPU, so creating a config works on any machine.

### Run from the traiNNer-redux folder

```text
FileNotFoundError: [Errno 2] No such file or directory: 'pyproject.toml'
```

`train.py` checks its dependencies against `pyproject.toml` in the current folder. Change to the traiNNer-redux folder first (`cd traiNNer-redux`) and run `python train.py ...` from there. Relative dataset paths in the config, and the `experiments/` folder that `--auto_resume` searches, are also read from the current folder.

### Missing or outdated dependencies

```text
RuntimeError: <package> is not installed. Please run this command to install: ./install.sh
RuntimeError: <package> version <installed> does not satisfy <required>. Please run this command to update dependencies: ./install.bat
```

`train.py` compares the installed packages with `pyproject.toml` on every start. After a `git pull` that changes the requirements, run `install.bat` (Windows) or `./install.sh` (Linux) again, or run `pip install .` with the virtual environment active.

### Loading a template

```text
RuntimeError: You are attempting to use a template config. Templates are updated
by git, so don't edit or train from them directly.

To create your own config from this template, run this command (change my_model
to your model's name):
  python train.py --new span_s --name my_model
...
```

The files in `options/_templates/` are overwritten by `git pull`, so `train.py`, `test.py` and `convert_to_onnx.py` refuse to load them. Run the `--new` command from the message to create your own copy in `options/train/`, or copy the file as the message shows. Test and ONNX templates have no `--new` command; copy them to `options/test/` or `options/onnx/` as described in [Getting Started](getting_started.md).

### Config errors

The config is checked against the list of known options before anything else happens. A misspelled option name stops with:

```text
ValidationError: Object contains unknown field `bach_size_per_gpu` - at
`$.datasets[...]`
```

A value of the wrong type stops with:

```text
ValidationError: Expected `int | array | null`, got `str` - at
`$.datasets[...].lq_size`
```

The part after `at` is where the problem is: `$` is the top of the file, and `datasets[...]` means one of the datasets. Compare the name or value with the [Config Reference](config_reference.md), or with the template the config came from. An unknown option name stops training instead of being ignored, so a typo can't silently leave an option at its default.

A line indented wrongly, or another YAML syntax mistake, stops with the line and column:

```text
DecodeError: mapping values are not allowed in this context
  in "<unicode string>", line 87, column 12
```

YAML uses indentation to nest options. Check the indentation of that line and the line above it, and use spaces, not tabs.

### Config warnings at startup

These don't stop training, but mean the config probably doesn't do what you meant. They appear after the training statistics in the log.

```text
WARNING  train.scheduler.milestones [400000] are past total_iter (300,000), so
         training ends before the learning rate drops there.
```

The learning rate never reaches the later steps of the schedule. Lower the milestones or raise `total_iter`.

```text
WARNING  The data loader runs 64 worker processes on a CPU with 32 usable logical
         cores. Workers past the core count compete for the CPU instead of loading
         faster; lower datasets.train.num_worker_per_gpu.
```

With several GPUs the count is `num_worker_per_gpu` times the number of GPU processes on this machine.

```text
WARNING  Number of training image pairs is low: 6, training quality may be impacted.
         Please use more training image pairs for best training results.
```

Shown when the training set has fewer than 100 images or pairs. It's expected for the bundled sample data.

## During training

### CUDA out of memory

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a
total capacity of 15.53 GiB of which ... is free. ...
```

The model, its activations for the current batch, the losses and the optimizer state didn't fit in the GPU's memory. The trainer doesn't catch this, so training stops; resume with `--auto_resume` after lowering one of the following. The log line shows `peak VRAM` for each interval, so you can see how close a setting is to the limit.

The amounts below are from the SPAN_S GAN template at batch 16 and `lq_size: 64` on an RTX 5080, where training peaked at 5.14 GB; [Choosing a Training Recipe](choosing_a_recipe.md) has the full table and setup. Other architectures and settings give other amounts.

1. **`use_amp: true`**, if it's off. Turning it off raised the peak to 7.95 GB. The templates turn it on.
2. **`batch_size_per_gpu`**. Batch 8 peaked at 2.64 GB. To keep the same effective batch, raise `accum_iter` by the same factor, for example batch 8 with `accum_iter: 2` instead of batch 16. Its speed wasn't measured here.
3. **`lq_size`** (the crop size). 48 instead of 64 peaked at 2.96 GB, since memory grows with the crop's area.
4. **The discriminator and the feature losses** of a GAN config. Without the GAN loss and discriminator the peak was 2.83 GB, and `aux_crop_size: 128`, which shows them a smaller window of each patch, gave 4.27 GB. DISTS (8.25 GB) and the ConvNeXt perceptual loss (6.75 GB) added the most.
5. **`use_cuda_graph`** uses somewhat more memory than running without it. Turn it off when memory limits the batch or crop size.
6. **`reuse_d_fake_forward`** raises peak memory when it's on; it's off by default.

Other programs using the GPU (a game, a browser, a second training run) count against the same memory; the out-of-memory message lists them as `Process <pid> has ... memory in use`.

### NaN or Inf in the loss

When a loss is not a finite number, that update is skipped: the weights aren't changed, and the next log line is preceded by:

```text
WARNING  NaN/Inf in loss on 3 update(s) since the last log, skipped those updates
```

An occasional skipped update is harmless. If more than 10 updates in a row fail, training stops at the next log line with:

```text
RuntimeError: Training failed: NaN/Inf found in loss. Try reducing the learning rate.
If training still fails, please file an issue: https://github.com/the-database/traiNNer-redux/issues
```

Things to try, one at a time:

- Lower `lr` under `optim_g` (and `optim_d` in a GAN config). A learning rate change only applies to a new run started from the last good weights, not to a resumed one; see [Resuming and Checkpoints](resuming.md).
- Set `amp_bf16: true` if the GPU supports it (RTX 3000 series or newer), since bf16 has the range of fp32 and doesn't overflow where fp16 does. Architectures known not to work with fp16 switch to bf16 by themselves, or turn AMP off on GPUs without bf16, and say so in a startup warning.
- Turn on `grad_clip`.
- With `use_compile` and `use_chk` on some architectures, the log warns at startup that this combination has given NaN losses on recent PyTorch versions; turn off `use_compile` and use `use_cuda_graph` instead.
- `detect_anomaly: true` makes PyTorch report the first operation that produced a NaN, at a large cost in speed. Use it only to find the cause, then turn it off.

### The discriminator stays at chance

```text
WARNING  The discriminator has stayed at chance (l_d_real 0.6931, ln 2 = 0.6931) for
         3000 iterations with R1/R2 on (r1_weight 0.001, r2_weight 0.001), so the GAN
         loss is doing almost nothing. The penalties are likely too strong for this
         recipe: try 10x lower r1_weight and r2_weight in the ganloss options.
```

This warning only appears when the R1 or R2 gradient penalty is on, which is the default for `gan_type: rpgan`. A discriminator at chance can't tell real from generated images, so the generator gets no useful GAN gradient, though the log looks calm. Lower both weights in the `ganloss` entry and resume:

```yaml
    - type: ganloss
      gan_type: rpgan
      loss_weight: 0.1
      r1_weight: 0.0001
      r2_weight: 0.0001
```

The opposite problem, penalties that are too weak, shows as a discriminator that oscillates, with bursts in `out_d_real - out_d_fake`; raise the weights then. The description of `r1_weight` in `traiNNer/losses/gan_loss.py` explains the trade-off, with the weights that worked for SPAN and HAT-L fine-tunes.

### Slow training and the data wait

Each log line includes the training speed and the share of time spent waiting for images:

```text
[epoch:   0, iter:     100, lr:(5.000e-04)] [performance: 83.535 it/s, 668.3 samples/s, data wait: 1%] [eta: 0:00:01] [peak VRAM: 0.57 GB] ...
```

`data wait` is the share of the logging interval the GPU sat idle waiting for the next batch. Near 0% means the GPU sets the pace, and only GPU-side settings (`use_cuda_graph`, `use_amp`, a smaller model) make training faster. The first interval of each start usually shows a high value while the loader workers start, so judge from the later ones.

If the wait stays at 20% or more for three intervals after the first one, training warns once with suggestions that fit the dataset. This run used one loader worker for a batch of 32 on the sample data:

```text
[epoch:   0, iter:     150, lr:(2.500e-04)] [performance: 9.237 it/s, 295.6 samples/s, data wait: 88%] [eta: 0:00:27] [peak VRAM: 2.23 GB] ...
WARNING: Training spends 88% of its time waiting for the data loader, so the GPU is idle for that share. Options:
  - Raise datasets.train.num_worker_per_gpu (now 1) if the CPU has free cores.
  - Store the images in a format that needs no decoding, such as libvips '.v' files (scripts/data_preparation/convert_to_vips.py).
  - datasets.train.decoded_cache_mib keeps decoded images in memory, which helps when the whole dataset fits.
```

When the training images are at least 16 times the crop's area, the list starts with a suggestion to cut them into tiles with `scripts/data_preparation/extract_subimages.py`.

[Performance Tuning](performance_tuning.md) explains each of these, with measurements.

## Windows

### Paging file too small

```text
OSError: [WinError 1455] The paging file is too small for this operation to complete.
```

On Windows, each data loader worker is a separate Python process that loads its own copy of PyTorch, and Windows reserves memory for all of it up front, counted against RAM plus the paging file. Many workers can use up that limit before training starts, even with free RAM. Either lower `num_worker_per_gpu`, or enlarge the paging file: System Properties, Advanced, Performance Settings, Advanced, Virtual memory, Change, then set a larger custom size or "System managed size" for the drive.

### Long paths

Windows limits paths to 260 characters unless long paths are turned on. A dataset or experiment folder deep inside other folders can hit that limit, which shows as `FileNotFoundError` for a file that exists. Move the folder closer to the drive root, or turn on long paths with the `LongPathsEnabled` setting described in [Microsoft's documentation](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation).

### torch.compile and Triton

PyTorch on Windows doesn't include Triton, which `torch.compile` needs to generate GPU code, so the install scripts add the `triton-windows` package. Its version must match PyTorch's, and the dependency check at startup stops with a `does not satisfy` message when it doesn't; run `install.bat` again.

Compiling is used in two places. `use_compile` compiles the generator and the losses, and is off in almost all templates (the HEART and NERVE fidelity templates turn it on). `compile_losses`, on by default, compiles the perceptual, HSLuv and Oklab wavelet losses; the log says `Loss ... will be compiled (compile_losses)` and the first run takes up to a minute longer. If compiling fails on your machine, set `compile_losses: false` and `use_compile: false` in the config. Training then runs those losses without compiling, which is slower but gives the same results.

### Background throttling

Windows 11 can move processes without a window to the efficiency cores of CPUs that have them, which slows the data loader. `train.py` opts out of this throttling at startup, so no setting is needed.
