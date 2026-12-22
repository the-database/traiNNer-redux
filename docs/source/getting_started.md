# Getting Started

## Initial Setup
1. Install [Python](https://www.python.org/) if it's not already installed. Python 3.14 is recommended, and Python 3.12 and 3.13 are also supported. **Python 3.15 is not supported yet**.
2. Clone the repository:
   - To use the git command line, navigate to where you want to install traiNNer-redux, and enter this command (install [git](https://git-scm.com/) first if it's not already installed):
      ```
      git clone https://github.com/the-database/traiNNer-redux.git
      ```
   - To use a GUI for git, follow the instructions for that git client. For [GitHub Desktop](https://desktop.github.com/), for example, click on the green Code button near the top of this page, click Open with GitHub Desktop and follow the instructions.
3. For Windows users, double click `install.bat`, and for Linux users, from the terminal in the traiNNer-redux folder run `chmod +x install.sh && ./install.sh` to install all Python dependencies to a new virtual environment. The `install.sh` script is tested on Ubuntu and may need adjustments to work on other Linux distros.

   Both scripts install PyTorch built for NVIDIA GPUs (CUDA 13.2). For an AMD GPU (ROCm, Linux only) or for a CPU-only install, run the script, then replace PyTorch with the build for your hardware: activate the virtual environment (see below), run `pip uninstall -y torch torchvision`, then run the `pip install` command that the [PyTorch install selector](https://pytorch.org/get-started/locally/) shows for your platform. Training needs a GPU: `train.py` stops with an error if PyTorch can't find a CUDA or ROCm device. A CPU-only install is only useful for the scripts and tests that don't train.

### Activate the virtual environment
The install scripts create a virtual environment in the `venv` folder. Activate it in every new terminal before running the commands on this page, from the traiNNer-redux folder:
- Windows (Command Prompt or PowerShell): `venv\Scripts\activate`
- Linux and macOS: `source venv/bin/activate`

The commands below assume the virtual environment is active.

### Updating
The install scripts install traiNNer-redux in editable mode (`pip install -e .`), so the virtual environment uses the code in the traiNNer-redux folder and `git pull` updates it without reinstalling. Run the install script or `pip install -e .` again when a pull changes the dependencies in `pyproject.toml`; `train.py`, `test.py` and `retest.py` stop with an error that says so when one is missing or too old.

With a ROCm or CPU-only build of PyTorch, run `pip install -e .` instead of the install script, which would replace it with the CUDA build. When a pull raises the required version of `torch` or `torchvision`, install the newer build for your hardware with the command from the [PyTorch install selector](https://pytorch.org/get-started/locally/). The error message gives the right command for the PyTorch build you have.

If you installed traiNNer-redux before the install scripts switched to editable mode, run the install script (or `pip install -e .` with a ROCm or CPU-only PyTorch) again once. Until then, `pytest` and most scripts in the `scripts` folder keep using the copy of traiNNer-redux from the first install, which `git pull` doesn't update; `python train.py`, the other scripts in the traiNNer-redux folder and the dataset scripts in `scripts/data_preparation` already use the current code. The install script also deletes the `build` and `traiNNer_redux.egg-info` folders the old install left in the traiNNer-redux folder.

## Training a Model

### Do a quick test run
The repository comes with config templates that are ready to use out of the box, as well as a tiny dataset for testing purposes only. To confirm that your PC can run the training software successfully, run the following commands from the `traiNNer-redux` folder. The first command creates a config file from the SPAN_S template, and the second starts training with it:

```
python train.py --new span_s --name test_SPAN_S
python train.py --auto_resume -opt ./options/train/SPAN/test_SPAN_S.yml
```

Within a few minutes, depending on your GPU speed, you should see lines like the following. This is an example of the format: `...` stands for numbers that depend on your hardware and the run.

```
...
INFO: Model [SRModel] is created.
INFO: Start training from epoch: 0, iter: 0.
INFO: [epoch:   0, iter:     100, lr:(...)] [performance: ... it/s, ... samples/s, data wait: ...] [eta: ...] [peak VRAM: ... GB] l_g_...: ... l_g_total: ...
```

The last line shows the progress of training after 100 iterations, followed by the loss values. If you get this far without any errors, your PC is able to train successfully. Press `ctrl+C` to end the training run.

### Create a config file
Training settings are stored in a YAML config file. To create a config file for the architecture you want to train, run `train.py` with `--new`, for example:

```
python train.py --new span_s --scale 2 --name 2x_my_model
```

This creates `options/train/SPAN/2x_my_model.yml` from the matching template, and prints the command to start training with it. The options are:
- `--new`: The architecture variant to train, such as `span_s`, `dat_2` or `hat_l`. Run `python train.py --new` without a variant to list all variants.
- `--scale`: The scale to train the model at. 2x doubles the width and height of the image, for example. Not all architectures support all scales, and you'll get an error that lists the supported scales if you choose one that isn't supported. Defaults to the template's scale, which is 4 for most architectures.
- `--name`: The name of the model. It's used as the file name of the config and as the name of the model's folder in `experiments`, so give each training run a unique name. Defaults to the scale and variant, such as `2x_SPAN_S`.
- `--gan`: Use the GAN template, for fine-tuning a pretrained model with GAN training, instead of the fidelity template for training from scratch.
- `--otf`: Use the OTF template, which creates LR images from your HR images with on-the-fly degradations during training, instead of training on a dataset of matching HR and LR images.

The templates in `options/_templates` are updated by git, so don't edit them. The config files you create in `options/train` are ignored by git, so `git pull` doesn't overwrite your changes.

### Edit the config file
1. Open the config file in a text editor. A text editor that supports YAML syntax highlighting is recommended, such as [VS Code](https://code.visualstudio.com/) (with the [YAML](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml) extension) or [Sublime Text](https://www.sublimetext.com/) (with the [LSP](https://packagecontrol.io/packages/LSP) and [LSP-yaml](https://packagecontrol.io/packages/LSP-yaml) packages). The `name` and `scale` at the top of the file are already set from `--new` and `--scale`.
2. Set the paths to your dataset HR and LR images, at `dataroot_gt` and `dataroot_lq` under the `train:` section. The HR images and LR images should match in number of images and filenames. For each matching LR/HR pair, the image resolutions should work with the selected scale, so if a scale of 2 is selected then each HR must be exactly 2x the width and height of its matching LR image, and each LR image must be at least `lq_size` in both dimensions. Training checks this when it starts: it reads each pair's image header and stops with a list of the pairs that don't fit. Validation images aren't cropped, so validation datasets aren't checked. lmdb datasets are checked from the sizes `create_lmdb.py` stored in their `meta_info.txt`. The check takes roughly 0.3 ms per pair on every start and resume; for a very large dataset you have already checked, set `check_image_sizes: false` in its dataset section to skip it. With `--otf`, only `dataroot_gt` is needed, since the LR images are created during training.
3. If you want to enable validation during training, set `val_enabled` to `true` and set the paths to your validation HR and LR images, at `dataroot_gt` and `dataroot_lq` under the `val` section.
4. If you want to use a pretrain model, set the path of the pretrain model at `pretrain_network_g` and remove the `#` to uncomment that line. With `--gan`, this line is already uncommented, and it must point to the pretrained model you want to fine-tune.

### Run command to start training

#### Single GPU

Run the following command to start training. This is the command printed by `--new`. Change `./options/train/arch/config.yml` to point to the config file you set up in the previous step.
```
python train.py --auto_resume -opt ./options/train/arch/config.yml
```

For example, to train with the config created above:
```
python train.py --auto_resume -opt ./options/train/SPAN/2x_my_model.yml
```

To pause training, press `ctrl+C` or close the command window. To resume training, run the same command that was used to start training. The `--auto_resume` flag will resume training from when it was paused. [Resuming and Checkpoints](resuming.md) explains what is saved and which config changes apply when you resume.

#### Multi GPU

Run the following command to start training with multiple GPUs. Change `--nproc-per-node 4` to the number of GPUs you want to use for training.

```
torchrun --nproc-per-node 4 train.py --launcher pytorch --auto_resume -opt ./options/train/arch/config.yml
```

`use_cuda_graph: true` works with multiple GPUs too, and at small batches per GPU it's often much faster, since launching kernels is then the bottleneck on each GPU.

### Test models

Models are saved in the `safetensors` format to `traiNNer-redux/experiments/<name>/models`, where `name` is whatever was used in the config file. [chaiNNer](https://github.com/chaiNNer-org/chaiNNer) can be used to run most models. If you want to run the model on images during training to monitor the progress of the model, set up validation in the config file, and find the validation results in `traiNNer-redux/experiments/<name>/visualization`.

The test script can also be used to test trained models, which is required to test models with architectures not yet supported by chaiNNer. First create a test config for the architecture variant you trained, the same way as a training config. For example, if you trained a 2x `SPANPlus_STS` model:
```
python test.py --new spanplus_sts --scale 2 --name 2x_my_model
```

This creates `options/test/SPANPlus/2x_my_model.yml`. `--new`, `--scale` and `--name` work as they do for `train.py`. The `options/test` folder is ignored by git, so `git pull` doesn't overwrite your config. Open the config file and update the following:
1. Edit the `dataroot_lq` option to point to a folder that contains the images you want to run the model on.
2. Make sure the options under `network_g` match the options under `network_g` in the training config file that you used.
3. Update `pretrain_network_g` to point to the path of the model you want to test.

Then run this command to run the model on the images as specified in the config file:
```
python test.py -opt ./options/test/SPANPlus/2x_my_model.yml
```

### Compare models on an image set

`scripts/evaluation/evaluate.py` runs one or more model files on a folder of LR images, scores the outputs against the matching GT images and prints a table with each model's mean PSNR and SSIM, computed with the same metric code as validation during training. It needs no config file. For example, to compare two checkpoints on the bundled validation images:

```
python scripts/evaluation/evaluate.py --lr datasets/val/dataset1/lr --gt datasets/val/dataset1/hr --model experiments/4x_my_model/models/net_g_ema_1000.safetensors experiments/4x_my_model/models/net_g_ema_2000.safetensors
```

The commands in this section are the same on Windows and Linux. LR and GT images are paired by name without extension, like a paired dataset pairs them. Useful options:
- `--crop-border` (default 4) and `--y-channel` work like `crop_border` and `test_y_channel` in the `val` section of a config.
- `--save-outputs DIR`: save each model's outputs as PNG files.
- `--crops N --crop-dir DIR` (and `--crop-size`, default 128): save N side-by-side crops per image as PNG files: the LR image enlarged without smoothing, each model's output and the GT, at native resolution. They are a handy way to share a comparison.
- `--fp16` or `--bf16`, and `--tile` with `--tile-overlap`: run the models like `use_amp`, `amp_bf16`, `tile_size` and `tile_overlap` do in a config.

It runs on the GPU if there is one and on the CPU otherwise, which is much slower. `--model` finds the architecture and scale of a model file with spandrel, the library chaiNNer uses. For an architecture that spandrel doesn't support, use `test.py` with a test config as described above.

To score images you already have, such as the outputs of `test.py` or another program, give their folder with `--sr` instead of a model. This replaces the removed `scripts/metrics/calculate_psnr_ssim.py`. The file names must match the GT names, so leave `suffix` unset in the test config. For example, the SPAN_S test template (`python test.py --new span_s`, then `python test.py -opt options/test/SPAN/4x_SPAN_S.yml`) runs `experiments/4x_SPAN_S/models/net_g_ema_1000.safetensors` on the bundled `datasets/val/dataset1/lr` images. To score its outputs against their GT:

```
python scripts/evaluation/evaluate.py --gt datasets/val/dataset1/hr --sr "results/4x_SPAN_S/visualization/Val Dataset"
```

## Convert models to ONNX

If you want to convert your PyTorch models to ONNX format, you can use the `convert_to_onnx.py` script to do so. First install the additional dependencies for ONNX:
```
pip install -e .[onnx]
```

Keep the `-e`: without it, pip replaces the editable install with a copy of the code, which `git pull` doesn't update.

Then create an ONNX config for the architecture variant you trained. For example, if you trained a 2x `SPANPlus_STS` model:
```
python convert_to_onnx.py --new spanplus_sts --scale 2 --name 2x_my_model
```

This creates `options/onnx/SPANPlus/2x_my_model.yml`. `--new`, `--scale` and `--name` work as they do for `train.py`. Open the config file and update the following:
1. The `name` is set from `--name`. The ONNX filename will include this name.
2. Make sure the setting under `network_g` match the settings you used to train your model.
3. Set `pretrain_network_g` to point to the path of your `.safetensors` or `.pth` model that you want to convert.
4. Set the options in the `onnx` section of the config file as needed.

Then run this command to do the conversion (make sure the path points to the `.yml` file you edited):

```
python convert_to_onnx.py -opt ./options/onnx/SPANPlus/2x_my_model.yml
```

The converted onnx files will be saved to the `onnx` directory.

A TFDATv2 model exported with a dynamic frame size (`shape: 1x5x3xHxW`) needs a frame height and width that are a multiple of 32 at 1x, 16 at 2x and 8 at 4x. Pad other sizes before running the model and crop the output.

### Next steps

- [Training Guidelines](training_guidelines.md): how to train a perceptual model, with or without an existing pretrain.
- [Resuming and Checkpoints](resuming.md): what training saves, resuming, and fine-tuning from a pretrained model.
- [Troubleshooting](troubleshooting.md): errors and warnings whose message doesn't already say the fix.
- [Performance Tuning](performance_tuning.md): making the data loader and the training step faster.
