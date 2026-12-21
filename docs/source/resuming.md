# Resuming and Checkpoints

This page explains what training saves, how to continue a stopped run, and how starting from a pretrained model differs from resuming.

## What training saves

Everything for a run goes to `experiments/<name>/`, where `<name>` is the `name` in the config (or `--name` on the command line):

```text
experiments/<name>/
├── models/
│   ├── net_g_ema_1000.safetensors     EMA generator weights, the ones to use in chaiNNer
│   ├── net_g_ema_latest.safetensors
│   └── resume_models/
│       ├── net_g_1000.safetensors     raw generator weights, used to resume
│       ├── net_d_1000.safetensors     discriminator, only when GAN loss is on
│       └── net_g_latest.safetensors
├── training_states/
│   └── 1000.state                     optimizer, scheduler and progress, used to resume
├── visualization/                     validation images, if save_img is on
├── <config>.yml                       copy of the config, rewritten on every start
└── train_<name>_<date>_<time>.log     one log file per start
```

This is the layout with EMA on (`ema_decay` above 0, as in most templates; the CascadedGaze templates set 0). With EMA off, the generator is saved as `models/net_g_<iter>` and `resume_models/` holds only the discriminator.

- **Numbered files** are written every `logger.save_checkpoint_freq` updates, and for the last update when training ends. By default nothing deletes them, so they add up over a long run. The log line `Saving update 1000 to experiments folder. Free space: ...` shows the free disk space at each save.
- **`logger.keep_resume_freq`** deletes old resume points as training goes, so you can save often without filling the disk. After each save, the `.state` files and `resume_models/` weights of earlier updates are deleted unless their update is a multiple of it. The newest resume point is always kept, and so are the weights in `models/` (such as every `net_g_ema_<iter>`), so you can still compare and pick any checkpoint. With `save_checkpoint_freq: 1000` and `keep_resume_freq: 10000`, a run can always resume from its last 1000 updates, and also from every 10000th update. `0` keeps only the newest resume point.
- **`*_latest` files** are written once, when the run reaches `total_iter`. They have no matching `.state` file, so they can't be resumed from.
- **On Ctrl+C**, a single-GPU run finishes the current update, saves numbered files for it and stops. With several GPUs, the processes stop together at the next log or checkpoint boundary. If the process is killed or its window is closed instead, the run resumes from the last numbered checkpoint.
- **Format:** `logger.save_checkpoint_format` chooses `safetensors` (the default) or `pth`.
- **TensorBoard** logs go to `tb_logger/<name>/` in the traiNNer-redux folder, not under `experiments/`, when `logger.use_tb_logger` is on.

Starting a run without resuming, when `experiments/<name>/` already exists, renames the old folder to `experiments/<name>_archived_<date>_<time>` and starts empty. The same happens to `tb_logger/<name>/`. Nothing is deleted, but the new run starts from update 0.

## Resuming a run

### With `--auto_resume`

```shell
python train.py --auto_resume -opt options/train/SPAN/2x_my_model.yml
```

`--auto_resume` looks in `experiments/<name>/training_states/` for the `.state` file with the highest update number and continues from it. If the folder has no `.state` file, training starts from update 0, so the same command works for the first start and every restart. The command that `train.py --new` prints already includes it.

The console shows which files were loaded:

```text
Set pretrain_network_g_ema to .../experiments/<name>/models/net_g_ema_1000.safetensors
Set pretrain_network_g to .../experiments/<name>/models/resume_models/net_g_1000.safetensors
...
Resuming training from epoch: 0, iter: 1000.
```

### From a specific state with `path.resume_state`

To continue from an earlier checkpoint instead of the newest one, set its `.state` file in the config and start without `--auto_resume`:

```yaml
path:
  resume_state: experiments/2x_my_model/training_states/5000.state
```

The weights are loaded from the numbered files with the same update number, so `net_g_5000` (and `net_g_ema_5000` and `net_d_5000` when they are in use) must still exist. If one is missing, training stops with `Unable to resume, pretrain_network_... not found at path: ...`, naming the missing file.

Later numbered files from the first attempt stay in the folder and are overwritten as the new attempt reaches them. If you later switch back to `--auto_resume`, it picks the highest number in `training_states/`, which may be a file from the first attempt. Move those later files out of the folder, or keep using `resume_state`. When `--auto_resume` is given, it takes priority and `resume_state` is ignored.

### What a resumed run restores

From the `.state` file:

- The update number, the epoch and how many images of that epoch were already used.
- The optimizer state, including its betas and weight decay. The learning rate comes from the config (see below).
- How far the scheduler has stepped. Its settings come from the config (see below).
- The fp16 loss scale, when `use_amp` is on with fp16.
- The EMA step count, so the EMA warmup (`ema_power`) doesn't start over.
- The best validation values and the update they were reached at. They carry over only for a metric that is still computed the same way on the same images. If its direction, its options or its validation dataset changed, the log says `Starting the best <metric> on <dataset> over: ...` and that metric's best starts again.

From the numbered weight files: the generator, the EMA generator and the discriminator.

Everything else is read from the config as it is now.

## Changing the config before resuming

Each start reads the config again, so most changes apply to a resumed run. The exceptions come from the saved state.

**Saved state wins:** the optimizer settings other than the learning rate. `betas`, `weight_decay` and `eps` under `optim_g` and `optim_d` are restored from the `.state` file, so changing them in the config has no effect on a resumed run.

**Config wins:**

- **Learning rate and scheduler.** A changed `lr` under `optim_g` or `optim_d`, or a changed setting in the `scheduler` section, applies from the resumed update on: the learning rate is what a fresh run with the new config would have at that update. Each change is logged as a warning, with the learning rate before and after, so check the startup log when you resume with an edited schedule. A schedule that depends on `total_iter`, such as KneeLR, also changes when `total_iter` does. `restart_scheduler` is no longer needed; it is ignored with a warning and can be deleted from the config.
- **`total_iter`.** Raise it to train longer than planned.
- **Batch size, `accum_iter` and `lq_size`.** These take effect on resume.
- **Losses and their weights, datasets, degradations, validation and logging.** These are built from the config on each start.
- **`ema_decay` and the other EMA settings.**
- **`pretrain_network_g` and `pretrain_network_d` are ignored** while resuming, since the weights come from the checkpoint. A message says `pretrain_network path will be ignored during resuming.`

**Must stay the same:** the architecture (`network_g`, `network_d`) and `scale`. The checkpoint weights are loaded with the config's `strict_load_g`, which is `true` by default, so a changed architecture stops the run. With `strict_load_g: false` (see fine-tuning below) a changed architecture does not stop it: the layers that match are loaded and the rest start from random weights, with warnings. Set it back to `true` once a fine-tuning run has started, so a later resume can't silently load the wrong architecture. For example, resuming a `span_s` run with `type: span` fails with:

```text
RuntimeError: Error(s) in loading state_dict for SPAN:
        size mismatch for conv_1.sk.weight: copying a param with shape
torch.Size([48, 3, 1, 1]) from checkpoint, the shape in current model is
torch.Size([52, 3, 1, 1]).
```

Under strict loading, a checkpoint whose layer names differ stops with `Unable to load pretrain network due to mismatched state dict keys (see above for missing keys)`, after warnings that list up to 10 of the missing keys. To train a different architecture, start a new run under a new `name`.

## Fine-tuning from a pretrained model

Resuming continues one run. Fine-tuning starts a new run whose generator begins with weights from another model: a research pretrain, a model you trained earlier, or your own model at a different scale. Use a new `name`, don't use `--auto_resume` on an old run's folder, and point the config at the weights:

```yaml
path:
  pretrain_network_g: experiments/pretrained_models/4x_pretrain.safetensors
  param_key_g: ~
  strict_load_g: true
```

- **`pretrain_network_g`** accepts `.safetensors` and `.pth` files. `pretrain_network_d` does the same for the discriminator; without it, the discriminator starts from random weights.
- **`param_key_g`** picks the weights inside a `.pth` file that holds several sets, such as `params` and `params_ema`. With `~` (empty), the loader takes the first of `model_state_dict`, `state_dict`, `params_ema`, `params-ema`, `params`, `model` and `net` that exists, so EMA weights are preferred when a file has both. With `~`, the log line `Loading SPAN model from ..., with param key: params_ema.` shows which one was used. `.safetensors` files hold one set and ignore this.
- **`strict_load_g: true`** requires every layer to match. Set it to `false` to load a model with a different scale or slightly different settings: layers with the same name and shape are loaded, and the others are listed as `Size different, ignore ...` and start from random weights. The log then reports the share of layers that loaded. Loading a SPAN_S checkpoint into the wider SPAN, for example, logs `Pretrain model ... matched 1.95% of the keys of the currently training model.`, a sign that the two don't fit. If no layers match, it warns that the pretrain will have no effect.

A fine-tuning run starts with a fresh optimizer and scheduler, the learning rate from the config and the EMA warmup from step 0. See [Training Guidelines](training_guidelines.md) for which pretrain to use and the learning rates that suit each stage.
