# Choosing a Training Recipe

`train.py --new` creates a config from one of up to four templates for each architecture variant (fidelity, GAN, and their OTF versions; some architectures have fewer). This page explains the choice between them, what the main losses do, and what each common option costs in speed and memory.

## Fidelity or GAN

| | Fidelity template (`--new <variant>`) | GAN template (`--new <variant> --gan`) |
|---|---|---|
| **Starts from** | Random weights | A pretrained model (`pretrain_network_g`, required) |
| **Losses** | Charbonnier (a pixel loss) | MS-SSIM, perceptual (VGG19), HSLuv (color) and GAN, with a discriminator |
| **Learning rate** (SPAN_S templates) | 5e-4 | 1e-4 for both the generator and the discriminator |
| **Result** | Faithful to the input, but soft, without invented texture | Sharper, with generated texture, but less faithful and less stable to train |

A fidelity model is the usual starting point for a GAN model: train it first (or download a research pretrain), then fine-tune it with the GAN template. [Training Guidelines](training_guidelines.md) describes the stages and the settings that suit each. Train a fidelity model on its own when faithfulness matters more than sharpness, or when you want a pretrain.

The GAN template expects a pretrain: [Training Guidelines](training_guidelines.md) recommends always starting a GAN run from one, and the template's lower learning rate is set for fine-tuning.

## Paired or OTF data

| | Paired (default) | OTF (`--otf`) |
|---|---|---|
| **You provide** | HR images and matching LR images (`dataroot_gt` and `dataroot_lq`) | HR images only (`dataroot_gt`) |
| **LR images come from** | Your files | Degradations applied on the GPU during training: blur, resizing, noise and JPEG, each with its own probability and range |
| **Dataset** | `pairedimagedataset` | `realesrgandataset`, with `high_order_degradation: true` |

Use paired data when you have real pairs, or when you made the LR images yourself with the exact degradations you want the model to undo. The model learns what is in your LR images and nothing else.

Use OTF when you only have HR images, or when you want each image degraded differently on every pass. The OTF templates turn on JPEG and random resizing and leave blur and noise off; adjust the `*_prob` and `*_range` options to match the images your model will see. Set `high_order_degradations_debug: true` to save the generated LR and HR tiles to `debug/otf` in the traiNNer-redux folder (one image per batch, up to `high_order_degradations_debug_limit` batches, 100 by default), and check them before a long run.

## What the main losses do

The SPAN GAN template turns on `mssimloss`, `perceptualloss`, `hsluvloss` and `ganloss`. `distsloss` and `ldlloss` are in it with `loss_weight: 0` and the suggested weight in a comment; set a weight above 0 to use one. The ResNet and ConvNeXt perceptual losses, `charbonnierloss` and `l1loss` aren't in the GAN template and have to be added by hand. The [Loss Reference](loss_reference.md) lists every loss and its options.

- **Pixel losses** (`charbonnierloss`, `l1loss`, `mssimloss`) compare the output with the HR image pixel by pixel or by local structure. Alone they give faithful, soft results.
- **`perceptualloss`** compares the two images in the features of a pretrained VGG19 network, which rewards matching texture and edges more than exact pixels. It is the one the GAN templates use.
- **`resnetperceptualloss` and `convnextperceptualloss`** do the same with ResNet or ConvNeXt features and DISTS-style statistics, without VGG. They are alternatives to try, not replacements. Their docstrings note that on flat areas they weigh tiny differences much more heavily than VGG does, so datasets with large flat areas, such as illustrations, put more of the gradient into matching those areas exactly.
- **`distsloss`** compares structure and texture statistics with the DISTS image quality metric.
- **`hsluvloss`** compares hue, saturation and lightness, to keep colors from drifting.
- **`ganloss`** trains a discriminator (`network_d`) to tell generated images from real ones, and the generator to fool it. This is what produces convincing texture, and also what makes training less stable. `gan_type: rpgan` uses a relativistic objective with R1 and R2 gradient penalties, which are on by default for it; see [Troubleshooting](troubleshooting.md) if the discriminator stays at chance.
- **`ldlloss`** (locally discriminative learning) adds a pixel loss weighted toward areas that look like artifacts rather than detail, judged by comparing the output and the EMA model's output with the HR image. It needs `ema_decay` above 0, which most templates set (the CascadedGaze templates set 0).

## Cost of common options

Each row changes one thing in the SPAN_S 4x GAN template and reports training speed and peak memory. The numbers are speed and memory only: they don't say which option gives better images.

| Change from the GAN template | Updates/s | vs template | Peak VRAM |
|---|---:|---:|---:|
| **GAN template, unchanged** (MS-SSIM, VGG perceptual, HSLuv, vanilla GAN, `dunet`) | 5.92 | 1.00× | 5.14 GB |
| Fidelity template instead (Charbonnier only, no discriminator) | 60.4 | 10.2× | 1.12 GB |
| No GAN loss and no discriminator, other losses kept | 16.9 | 2.86× | 2.83 GB |
| `aux_crop_size: 128` (feature and GAN losses see a 128×128 window of the 256×256 patch) | 16.9 | 2.85× | 4.27 GB |
| Batch 8 instead of 16 | 11.8 | 1.99× | 2.64 GB |
| `lq_size: 48` instead of 64 (192×192 HR patches) | 10.5 | 1.77× | 2.96 GB |
| Discriminator `metagan2` instead of `dunet` | 9.00 | 1.52× | 3.78 GB |
| No perceptual loss | 7.72 | 1.30× | 5.07 GB |
| Perceptual loss `resnetperceptualloss` instead of VGG | 6.14 | 1.04× | 5.15 GB |
| `use_compile: true` | 6.01 | 1.02× | 5.14 GB |
| `use_cuda_graph: auto` (kept eager, see below) | 5.96 | 1.01× | 5.16 GB |
| `amp_bf16: true` | 5.88 | 0.99× | 5.14 GB |
| Add `ldlloss` (weight 1.0) | 5.62 | 0.95× | 5.15 GB |
| Discriminator `unetdiscriminatorsn` instead of `dunet` | 5.29 | 0.89× | 5.27 GB |
| Perceptual loss `convnextperceptualloss` instead of VGG | 5.20 | 0.88× | 6.75 GB |
| `gan_type: rpgan` (R1 and R2 on by default) | 4.74 | 0.80× | 5.72 GB |
| Add `distsloss` (weight 0.3) | 3.75 | 0.63× | 8.25 GB |
| `use_amp: false` | 2.68 | 0.45× | 7.95 GB |

**How this was measured.** One RTX 5080 (16 GB) on Linux (CachyOS, kernel 7.3.7, NVIDIA driver 620.85.02) with a Ryzen 9 9950X3D, PyTorch 2.15.0+cu132 and Python 3.14.10. The desktop and other programs used about 2 GB of the GPU's memory during the runs. Each row is one `train.py` run of the SPAN_S 4x GAN template on the bundled sample data, with batch 16, `lq_size: 64` (256×256 HR patches), fp16 AMP and channels-last as in the template, 8 loader workers, no pretrain and validation off, for 400 updates. Updates/s is the mean of the four 50-update log windows ending at updates 250 to 400, after startup and the loss compilation (`compile_losses`) are over. `data wait` was 0-1% in those windows for every row, so the GPU set the pace. Two runs of the unchanged template measured 5.99 and 5.85 updates/s, and three runs of the fidelity template 59.7 to 61.2, so differences under about 3% are noise. Peak VRAM is the log's `peak VRAM`, the largest memory PyTorch allocated for tensors; the GPU's own memory counter shows more, since it includes the CUDA context and PyTorch's cache.

The same setup with the fidelity template:

| Change from the fidelity template | Updates/s | Peak VRAM |
|---|---:|---:|
| **Fidelity template, unchanged** (paired data) | 60.4 | 1.12 GB |
| OTF template instead (`--otf`, degradations made on the GPU) | 39.1 | 1.23 GB |
| `use_cuda_graph: true` | 59.7 | 1.14 GB |

What the tables show on this setup:

- **Batch and crop size** set most of the memory. Batch 8 used about half the memory of batch 16 and ran about twice as many updates per second, so it processed the same number of images per second (94 against 95). `lq_size: 48` used 42% less memory than 64.

- **The discriminator is most of a GAN step.** Removing the GAN loss made the step almost 3× faster, and so did `aux_crop_size: 128`, which runs the discriminator and the feature losses on a quarter of the patch area. `aux_crop_size` is experimental and changes training: its description in the [Config Reference](config_reference.md) reports slightly worse image corners in one test, so compare results at equal training time before relying on it.
- **OTF degradations** cost a third of the fidelity template's speed here, since SPAN_S itself is fast. For a larger generator they are a smaller share of each step.
- **The perceptual loss** cost about a quarter of the template's step (7.72 to 5.92 updates/s). `resnetperceptualloss` cost about the same as VGG, and `convnextperceptualloss` cost more time and 1.6 GB more memory. DISTS was the most expensive addition.
- **fp16 AMP** more than doubled the speed and saved 2.8 GB compared with no AMP. bf16 ran at the same speed as fp16 here.
- **`use_compile` and `use_cuda_graph` gained nothing at batch 16**, in either template. The perceptual and HSLuv losses are already compiled by default (`compile_losses`), and at this batch the GPU is busy enough that launching kernels isn't the bottleneck. With `auto`, the trainer timed both and kept eager mode, logging `CUDA graph (auto): 162.6 ms per update with replay vs 163.5 ms eager ...; replay isn't at least 5% faster, so training continues without the graph.` CUDA graphs help most for small models at small batches: [Performance Tuning](performance_tuning.md) has RTX 5090 measurements, where SPAN-S at batch 2 went from 114.94 to 533.28 LR crops/s with graph replay and a decoded-image cache together.

For a different architecture, batch or patch size, the costs change: a larger generator makes the losses and discriminator a smaller share of each step. To compare options for your own config, run it for a few hundred updates with each change and read `it/s` and `peak VRAM` from the log after the first few log lines.

## Suggested starting points

- **First model, or a pretrain:** the fidelity template on paired data.
- **Fine-tuning for sharper output:** the GAN template as shipped, from a fidelity pretrain. Keep `perceptualloss` (VGG) as the perceptual loss; try the ResNet or ConvNeXt losses as an experiment, and compare against the VGG run at equal training time.
- **GAN training is too slow:** try `metagan2` as the discriminator, or `aux_crop_size`, and compare the output against the template's.
- **Out of memory:** see the list in [Troubleshooting](troubleshooting.md).
