# Troubleshooting

Errors and warnings whose message doesn't already say the fix, with the first line of the message, what causes it and how to fix it.

## Before training starts

### CUDA is not available

```text
RuntimeError: CUDA is not available. Please ensure that you have a GPU with CUDA
```

`train.py` needs a GPU that PyTorch can use: an NVIDIA GPU with a CUDA build of PyTorch, or an AMD GPU on Linux with a ROCm build. This error means PyTorch found none. Check what is installed, with the virtual environment active:

```shell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- A version ending in `+cpu`, or `False` on a machine with an NVIDIA GPU, means a CPU-only PyTorch is installed. Run `install.bat` (Windows) or `./install.sh` (Linux) again, which installs the CUDA build.
- With an AMD GPU, install the ROCm build as described in [Getting Started](getting_started.md).
- If the CUDA build is installed and the GPU still isn't found, update the NVIDIA driver. Inside a container or VM, the GPU must be passed through to it.

`train.py --new` doesn't need a GPU, so creating a config works on any machine.

### Config errors

A `ValidationError` names the unknown option or wrong type and where it is (`$` is the top of the file); a `DecodeError` gives the line and column of a YAML mistake, usually wrong indentation or a tab. Compare with the [Config Reference](config_reference.md) or the template the config came from.

## During training

### CUDA out of memory

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a
```

The model, its activations for the current batch, the losses and the optimizer state didn't fit in the GPU's memory. The trainer doesn't catch this, so training stops; resume with `--auto_resume` after lowering one of the following. The log line shows `peak VRAM` for each interval, so you can see how close a setting is to the limit.

1. **`use_amp: true`**, if it's off; the templates turn it on. The amounts in this list are from the SPAN_S 4x GAN template at batch 16 and `lq_size: 64` on an RTX 5080, which peaked at 5.14 GB; other architectures and settings give other amounts. Turning AMP off raised the peak to 7.95 GB.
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
```

Things to try, one at a time:

- Lower `lr` under `optim_g` (and `optim_d` in a GAN config) and resume; see [Resuming and Checkpoints](resuming.md).
- Set `amp_bf16: true` if the GPU supports it (RTX 3000 series or newer), since bf16 has the range of fp32 and doesn't overflow where fp16 does. Architectures known not to work with fp16 switch to bf16 by themselves, or turn AMP off on GPUs without bf16, and say so in a startup warning.
- Turn on `grad_clip`.
- With `use_compile` and `use_chk` on some architectures, the log warns at startup that this combination has given NaN losses on recent PyTorch versions; turn off `use_compile` and use `use_cuda_graph` instead.
- `detect_anomaly: true` makes PyTorch report the first operation that produced a NaN, at a large cost in speed. Use it only to find the cause, then turn it off.

### The discriminator stays at chance

```text
WARNING  The discriminator has stayed at chance (l_d_real 0.6931, ln 2 = 0.6931) for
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
