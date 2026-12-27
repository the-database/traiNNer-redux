# Config file reference
## Top level options

### name

  Name of the experiment. It should be a unique name if you want to run a new experiment. If you enable auto resume, the experiment with this name will be resumed instead of starting a new training run.

  Type: str
### scale

  Scale of the model. Most architectures support a scale of 1, 2, 3, 4, or 8. A scale of 1 can be used for restoration models that don't change the resolution of the input image. A scale of 2 means the width and height of the input image are doubled, so a 640x480 input will be upscaled to 1280x960.

  Type: int
### num_gpu

  The number of GPUs to use for training, if using multiple GPUs.

  Type: Literal, int

### input_pixel_format

  Input pixel format.

  Options: rgb, y, uv, yuv444
### output_pixel_format

  Output pixel format.

  Options: rgb, y, uv, yuv444
### network_g

  The options for the generator model.

  Type: dict
### network_g_teacher

  The options for the teacher generator model.

  Type: dict
### network_d

  The options for the discriminator model.

  Type: dict
### network_ae

  The options for the autoencoder model.

  Type: dict
### manual_seed

  Random seed for training, useful for removing randomness when testing the effect of different settings.

  Type: int
### deterministic

  Enables torch.use_deterministic_algorithms. Slows down training, only use when reproducibility is critical.

  Type: bool










### use_amp

  Speed up training and reduce VRAM usage. NVIDIA only.

  Type: bool
### amp_bf16

  Use bf16 instead of fp16 for AMP, RTX 3000 series or newer only. Only recommended if fp16 doesn't work.

  Type: bool
### use_channels_last

  Enable channels last memory format while using AMP. Reduces VRAM and speeds up training for most architectures, but some architectures are slower with channels last.

  Type: bool
### fast_matmul

  Trade precision for performance.

  Type: bool
### use_cuda_graph

  Record the training step (forward, backward and optimizer step) as a CUDA graph after a few warmup iterations, then replay it every iteration. This removes most of the per-kernel launch overhead, which is often the bottleneck for small archs or small batches, and unlike use_compile it only takes seconds on startup and leaves no cache. It uses somewhat more VRAM, and the speedup shrinks as the batch grows, so leave it off when VRAM limits the batch or crop size. With auto, training times eager steps and then replays at startup (on the GPU, without pausing training, comparing medians of 10 steps, until two such windows in a row agree within 3% so the GPU has reached its full clock, or for at most 6 windows, which the log then says) and keeps the graph only if replay is at least 5% faster per update; the choice and both times are logged. The trial runs again on every start or resume, so the choice can differ between runs. Requires a fused optimizer (Adam or AdamW) and fixed training patch sizes. On several GPUs it needs distributed training (torchrun), and the recorded step averages the gradients itself instead of DistributedDataParallel, which stays so when auto keeps eager, so on several GPUs auto can be slower than false. If the step can't be recorded, training continues without it and the reason is logged (with auto under torchrun, a failure on any GPU means every GPU continues without it).

  Type: bool, Literal
### compile_losses

  Compile the perceptual (perceptualloss, resnetperceptualloss, convnextperceptualloss), HSLuv, FLIP and Oklab wavelet losses with torch.compile even when use_compile is off. This fuses their elementwise work without making their gradients less accurate: on a SPAN GAN template the perceptual loss goes from 43 to 19 ms and HSLuv from 11 to 3 ms. The first run compiles for about 45 seconds and adds about 70 MB to the compile cache. These losses don't change, so later runs with the same batch and patch size reuse it, even after changing the arch.

  Type: bool
### use_compile

  Enable torch.compile for the generator model and the losses, which takes time on startup to compile the model, but can speed up training after the model is compiled. However, compilation must be redone when starting training each time, as the compiled model is not saved, so for models that take too long to compile it may not worth it.

  Type: bool
### compile_mode

  Mode to use with torch.compile. See https://docs.pytorch.org/docs/stable/generated/torch.compile.html for more info.

  Options: default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs
### detect_anomaly

  Whether or not to enable anomaly detection, which can be useful for debugging NaNs that occur during training. Has a significant performance hit and should be disabled when not debugging.

  Type: bool
### high_order_degradation

  Whether or not to enable OTF (on the fly) degradations, which generates LRs on the fly.

  Type: bool
### high_order_degradations_debug

  Whether or not to enable debugging for OTF, which saves the OTF generated LR images so they can be inspected to view the effect of different OTF settings.

  Type: bool
### high_order_degradations_debug_limit

  The maximum number of OTF images to save when debugging is enabled.

  Type: int
### dataroot_lq_prob

  Probability of using paired LR data instead of OTF LR data.

  Type: float
### lq_usm

  Whether to enable unsharp mask on the LQ image.

  Type: bool
### lq_usm_radius_range

  For the unsharp mask of the LQ image, use a radius randomly selected from this range.

  Type: tuple
### blur_prob

  Probability of applying the first blur to the LQ, between 0 and 1.

  Type: float
### thicklines_prob

  Probability of applying custom ThickLines filter to the LQ, between 0 and 1.

  Type: float
### resize_prob

  List of 3 probabilities for the first resize which should add up to 1: the probability of upscaling, the probability of downscaling, and the probability of no resize.

  Type: list
### resize_mode_list

  List of possible resize modes to use for the first resize.

  Type: list
### resize_mode_prob

  List of probabilities for the first resize of selecting the corresponding resize mode in `resize_mode_list`.

  Type: list
### resize_range

  The resize range for the first resize, in the format `[min_resize, max_resize]`.

  Type: tuple
### gaussian_noise_prob

  The probability of applying the first gaussian noise to the LQ, between 0 and 1.

  Type: float



### jpeg_prob

  The probability of applying the first JPEG degradation to the LQ, between 0 and 1.

  Type: float
### jpeg_range

  The range of JPEG quality to apply for the first JPEG degradation, in the format `[min_quality, max_quality]`.

  Type: tuple
### blur_prob2

  Probability of applying the second blur to the LQ, between 0 and 1.

  Type: float
### resize_prob2

  List of 3 probabilities for the second resize which should add up to 1: the probability of upscaling, the probability of downscaling, and the probability of no resize.

  Type: list
### resize_mode_list2

  List of possible resize modes to use for the second resize.

  Type: list
### resize_mode_prob2

  List of probabilities for the second resize of selecting the corresponding resize mode in `resize_mode_list2`.

  Type: list
### resize_range2

  The resize range for the second resize, in the format `[min_resize, max_resize]`.

  Type: tuple
### gaussian_noise_prob2

  The probability of applying the second gaussian noise to the LQ, between 0 and 1.

  Type: float



### jpeg_prob2

  The probability of applying the second JPEG degradation to the LQ, between 0 and 1.

  Type: float
### jpeg_range2

  The range of JPEG quality to apply for the second JPEG degradation, in the format `[min_quality, max_quality]`.

  Type: list
### resize_mode_list3

  List of possible resize modes to use for the final resize.

  Type: list
### resize_mode_prob3

  List of probabilities for the final resize of selecting the corresponding resize mode in `resize_mode_list3`.

  Type: list
### queue_size

  Queue size for OTF processing, must be a multiple of `batch_size_per_gpu`.

  Type: int








## Dataset options (`datasets.train` and `datasets.val`)

### name

  Name of the dataset. It should be unique compared to other datasets in this config, but the exact name isn't very important.

  Type: str

### io_backend

  Where the dataset's images are read from. `{type: disk}` reads image files, folders and .zip archives. `{type: lmdb}` reads LMDBs made by `scripts/data_preparation/create_lmdb.py`: set `dataroot_gt`/`dataroot_lq` to the .lmdb folders. LMDB needs `pip install -e .[lmdb]` and works with PairedImageDataset, SingleImageDataset, SingleGtDataset and RealESRGANDataset.

  Type: dict
### decoded_cache_mib

  MiB per data-loader worker for decoded PairedImageDataset images. Random crops and augmentation run on every visit. Zero disables the cache. libvips .v files are never cached, since they are memory-mapped and a crop reads only its own pixels.

  Type: int
### num_worker_per_gpu

  Number of subprocesses to use for data loading with PyTorch dataloader.

  Type: int
### batch_size_per_gpu

  Increasing stabilizes training but going too high can cause issues. Use multiple of 8 for best performance with AMP. A higher batch size, like 32 or 64 is more important when training from scratch, while smaller batches like 8 can be used when training with a quality pretrain model.

  Type: int
### accum_iter

  Using values larger than 1 simulates higher batch size by trading performance for reduced VRAM usage. If accum_iter = 4 and batch_size_per_gpu = 6 then effective batch size = 4 * 6 = 24 but performance may be as much as 4 times as slow.

  Type: int
### use_hflip

  Randomly flip the images horizontally.

  Type: bool
### use_rot

  Randomly rotate the images.

  Type: bool
### grain_prob

  Training only. Chance to add film grain to a sample (an image pair, or a whole video stream with fresh grain each frame), matched to DaVinci Resolve's film grain: Gaussian-filtered grain from Resolve's five sizes and between them, 1.5-15 codes in midtones, weaker in deep shadows and near white, mostly monochrome. The LR gets the same grain area-downscaled, so the model learns to keep grain while removing other damage. With on-the-fly LR (`recurrent_lq_degradation: dvd`, Real-ESRGAN datasets) the grain is added to the HR before degrading.

  Type: float
### flat_color_overlay_prob

  Training only. Chance to blend one flat colour (dark, balanced or light) over HR and LR at 15-80 % opacity, as in AnimeJaNai's flat colour overlay variants.

  Type: float
### pattern_overlay_prob

  Training only. Chance to blend a scanline pattern (squares of line gratings at random angles, periods and softness on near-white) over the HR at 5-50 % opacity, with the LR getting it area-downscaled, as in AnimeJaNai's pattern overlay variants.

  Type: float
### invert_prob

  Training only. Chance to invert the colours of HR and LR.

  Type: float
### content_aug_size_scale

  Scales grain size and pattern line period, which are set for 3840x2160 HR. Use about 0.5 for 1080p-sized HR of the same content.

  Type: float
### check_image_sizes

  Check at startup that every training pair can be cropped: each HR image exactly scale times its LR image, and each LR image at least lq_size. Reads every image header, which adds roughly 0.3 ms per pair on each start and resume. Turn it off for very large datasets you have already checked.

  Type: bool



### lq_size

  During training, a square of this size is cropped from LR images. Larger is usually better but uses more VRAM. Previously gt_size, use lq_size = gt_size / scale to convert. Use multiple of 8 for best performance with AMP. Paired image and video datasets also accept a [width, height] rectangle. To train on full frames, set it to the LR image size; 90 degree rotation is then skipped for images the rotated crop doesn't fit.

  Type: int, tuple



### dataset_enlarge_ratio

  Increase if the dataset is less than 1000 images to avoid slowdowns. Auto will automatically enlarge small datasets only.

  Type: Literal, int





### clip_size

  Number of frames per clip in `PairedVideoDataset`. Must match the `clip_size` option for video generator networks such as `tscunet`.

  Type: int
### temporal_window

  Number of consecutive center HR frames returned per training sample by `PairedVideoDataset` (default 1). Set to 3 or more when training with temporal losses such as `spatiotemporalloss`; the dataset loads `clip_size + temporal_window - 1` LR frames and `temporal_window` HR frames with identical crop and augmentation, and the generator runs once per HR frame, so an iteration costs about `temporal_window` times as much. Without a temporal loss only the center frame is trained on, so leave it at 1. Training only: validation and test datasets always use 1.

  Type: int
### recurrent_reset_prob

  Probability of resetting a recurrent stream slot to h=0 at a window boundary (StatefulVideoBatchSampler).

  Type: float
### recurrent_cut_prob

  Probability of injecting an unreset mid-window scene cut in a recurrent training window (StatefulVideoBatchSampler).

  Type: float
### recurrent_held_skip_prob

  Probability of applying precomputed full-frame core/held v2 skip traces to a recurrent training window (default 1.0).

  Type: float
### recurrent_long_span_prob

  Probability that a recurrent stream slot draws a long span for long-horizon stability training: as many frames as the scene has, placed so every frame is equally likely to be covered (a span starting mid-scene is cut short at its end, so it averages about half a scene), and exempt from mid-window cuts. Other spans are max(2T, 16) to max(8T, 64) frames long, for window length T.

  Type: float
### recurrent_held_tile_thresh

  Held-frame 8x8 tile-max diff threshold T in 8-bit levels (core/held v2 default 2.5).

  Type: float
### recurrent_held_fade_thresh

  Held-frame 4x4 luma-region fade guard threshold F in 8-bit levels (core/held v2 default 0.15).

  Type: float
### recurrent_held_max_run

  Maximum consecutive held-frame skips before forcing an upscale (core/held v2 default 24).

  Type: int
### recurrent_lq_degradation

  How `PairedVideoDataset` gets LR frames for training. `none` (default) reads them from `dataroot_lq`. `dvd` needs only `dataroot_gt` and synthesizes NTSC-DVD LR on the fly from each HR crop: an antialiased downscale by `scale`, mastering softness and halos, optional composite (dot crawl, cross-colour), chroma loss, noise, MPEG-2 4:2:0 at fixed quantisers with an optional H.264 re-encode, and chroma upsampling as the AnimeJaNai player does it. Parameters are drawn per stream and held for its whole length. Recurrent networks get streams from the stateful sampler; other archs get each sample as a short stream around the indexed frame, encoded from a random earlier frame so it can land anywhere in a GOP (with `clip_size: 1` and `temporal_window: 1` a sample is a plain image pair, for single-frame archs). HR frames should already be at `scale` times the LR geometry the model will see (for a 2x NTSC model, the coded 720x480 grid: 1440x960, not aspect-corrected). Held-frame traces come from HR frames area-downscaled by `scale`; a skip is dropped when the synthetic LR frame visibly changed. Rotation and vertical flips are disabled, since the artefacts are axis- and line-order-specific; `use_hflip` still applies.

  Options: none, dvd
### recurrent_dvd_clean_prob

  With `recurrent_lq_degradation: dvd`, share of streams that get only a clean downscale and a light MPEG-2 encode, so the model does not over-process good sources.

  Type: float
### recurrent_dvd_composite_prob

  With `recurrent_lq_degradation: dvd`, share of degraded streams that get an NTSC composite round trip (dot crawl and cross-colour).

  Type: float
### recurrent_dvd_line_wobble_prob

  With `recurrent_lq_degradation: dvd`, share of degraded camera streams (see `recurrent_camera_prob`) whose thin lines wobble: each stroke shifts by its own sub-pixel snap error as the camera moves, while the picture as a whole moves smoothly.

  Type: float
### recurrent_dvd_line_wobble_lines_only

  With `recurrent_dvd_line_wobble_prob`, move only thin high-contrast strokes (lines, small highlights); false moves every detail, soft shading included.

  Type: bool
### recurrent_camera_prob

  With `recurrent_lq_degradation: dvd`, share of streams rendered as a synthetic camera move (pan and zoom at sub-pixel steps) over the scene's HR frames, with fresh noise and grain every frame.

  Type: float
### recurrent_camera_still_prob

  Share of camera streams that move over a single HR frame, like an anime pan over one cel. Their frame-to-frame motion is exact and supervises RVSR's flow (`flow_sup_weight`).

  Type: float
### recurrent_camera_max_speed

  Fastest camera pan, in LR px per frame. Speeds are drawn skewed towards slow, sub-pixel moves.

  Type: float
### recurrent_camera_zoom_prob

  Share of camera streams that also zoom.

  Type: float
### recurrent_camera_max_zoom

  Widest camera zoom, as source px per output px; the output never upsamples the source.

  Type: float
### recurrent_layer_prob

  Share of still camera streams (`recurrent_camera_still_prob`) that also get a moving layer: a cel cut from another frame of the scene, outlined like line art, moving on its own path (position, rotation, scale and a smooth bend that changes over time, like hair or cloth) over the camera's frames. Its exact per-pixel flow, with occluded and uncovered pixels left out, supervises RVSR's flow and `CameraTemporalLoss` on character-like motion.

  Type: float
### recurrent_layer_static_camera_prob

  Share of moving-layer streams (`recurrent_layer_prob`) whose camera holds still, so only the layer moves.

  Type: float
### dataroot_gt

  Path to the HR (high res) images in your training dataset. Specify one or multiple folders or uncompressed (Store / level 0) .zip archives (works with default io_backend type 'disk'; if the HR and LR files only pair without their wrapper folders, wrappers in zips are stripped when they name the same content and differ only in their HR/LR role, such as hr/ vs lr/, ds/hr/ vs ds/lr/, train_HR/ vs train_LR/, frames/ vs frames_lr/, HR/ vs LR/x4/, or DIV2K_train_HR/ vs DIV2K_train_LR_bicubic/X4/ (the DIV2K and Flickr2K unknown, mild, difficult and wild tracks too). Other layouts, such as REDS train_sharp/ vs train_sharp_bicubic/X4/ or BasicSR's _sub folders, are not stripped: re-create those archives without the wrapper folder.) Files and folders whose name starts with a dot, such as .DS_Store, are skipped, and so are sidecar files such as Thumbs.db, readme.txt or a caption next to each image.

  Type: str, list
### dataroot_lq

  Path to the LR (low res) images in your training dataset. Specify one or multiple folders or uncompressed (Store / level 0) .zip archives (works with default io_backend type 'disk'; if the HR and LR files only pair without their wrapper folders, wrappers in zips are stripped when they name the same content and differ only in their HR/LR role, such as hr/ vs lr/, ds/hr/ vs ds/lr/, train_HR/ vs train_LR/, frames/ vs frames_lr/, HR/ vs LR/x4/, or DIV2K_train_HR/ vs DIV2K_train_LR_bicubic/X4/ (the DIV2K and Flickr2K unknown, mild, difficult and wild tracks too). Other layouts, such as REDS train_sharp/ vs train_sharp_bicubic/X4/ or BasicSR's _sub folders, are not stripped: re-create those archives without the wrapper folder.) Files and folders whose name starts with a dot, such as .DS_Store, are skipped, and so are sidecar files such as Thumbs.db, readme.txt or a caption next to each image.

  Type: str, list
### lq_resize_mode

  If set, synthesize LQ from GT on the GPU each batch using this resize mode. Intended for GT-only datasets such as `SingleGtDataset`. Skips all other degradations, so it runs faster and is simpler to configure than the full on-the-fly (`high_order_degradation`) pipeline when you only need a plain downsample.

  Options: bilinear, bicubic, nearest-exact, lanczos, area
### meta_info

  Path to a text file listing the images to use instead of every image in the dataroot folders. Each line is an image path relative to each folder (`dataroot_gt` for paired datasets, whose LQ names follow `filename_tmpl`), optionally followed by ` (h,w,c)` and a compression level as in the `meta_info.txt` that `create_lmdb.py` writes. Blank lines are skipped.

  Type: str
### manifest

  Path to a manifest file listing the training pairs of `PairedImageDataset`, used instead of `dataroot_gt` and `dataroot_lq`. Each line is `count<TAB>lq_path<TAB>gt_path`, with an optional fourth `group` column; the pair is used `count` times per epoch, so the counts set each category's share without a folder of symlinks. Relative paths are resolved against the manifest's folder, and lines starting with `#` are skipped. Training only, with the default `disk` io_backend. `scripts/data_preparation/symlinks_to_manifest.py` converts an existing symlink dataset.

  Type: str
### line_sources

  Path to a text file with one `lq_path<TAB>hr4x_path<TAB>recipe` per line. Pairs whose LR is listed get thin smooth curves drawn on their 4x HR with a chance of `line_prob`, and a new 2x GT and LR made from it with the degradations their saved LR was made with (`dejpeg`, `dejpeg gg`, `dejpeg128 gg`, `text`, `halftone` or `halftone 108`, IllustrationJaNai's denoise LRs; the halftones need `line_halftone_profile` in the train section, `text` needs `pip install chainner_ext`). Teaches a model to restore the colour of thin lines on degraded LRs too. `PairedImageDataset` at scale 2 only. Needs ImageMagick 7 and `pip install wand`.

  Type: str
### line_prob

  Chance for each pair listed in `line_sources` to get lines.

  Type: float
### line_flat_prob

  Share of the pairs with lines that also get a patch of flat colour behind them, which often covers most of the crop.

  Type: float
### remake_prob

  Chance for each pair listed in `line_sources` that gets no lines to be made anew from its 4x HR all the same, so its LR has new random settings each time. 1 makes every listed pair on the fly.

  Type: float
### filename_tmpl

  Filename template to use for LR images. Commonly used values might be `{}x2` or `{}x4`, which should be used if the HR dataset filename is in the format `filename.png` while the LR dataset filename is in the format `filenamex2.png` or `filenamex4.png`. This is common on some research datasets such as DIV2K or DF2K. With a template other than `{}`, HR files with no matching LR file are skipped with one warning, unless none pair or a wrapper folder is the likely cause, which raises an error. Sidecar files such as Thumbs.db, readme.txt or a caption next to each image are left out on both sides.

  Type: str


















## Path options (`path`)








### pretrain_network_g

  Path to the pretrain model for the generator. `pth` and `safetensors` formats are supported.

  Type: str
### pretrain_network_g_teacher

  Path to the pretrain model for the teacher of the generator. `pth` and `safetensors` formats are supported.

  Type: str



### strict_load_g

  Whether to load the pretrain model for the generator in strict mode. It should be enabled in most cases, unless you want to partially load a pretrain of a different scale or with slightly different hyperparameters.

  Type: bool


### pretrain_network_d

  Path to the pretrain model for the discriminator. `pth` and `safetensors` formats are supported.

  Type: str

### strict_load_d

  Whether to load the pretrain model for the discriminator in strict mode. It should be enabled in most cases.

  Type: bool
### pretrain_network_ae

  Path to the pretrain model for the autoencoder. `pth` and `safetensors` formats are supported.

  Type: str

### pretrain_network_ae_decoder

  Path to the pretrain model for the decoder of the autoencoder. `pth` and `safetensors` formats are supported.

  Type: str


## Train options (`train`)

### total_iter

  The total number of iterations to train.

  Type: int
### adaptive_d

  Whether the discriminator updates adaptively. That is, discriminator updates are paused whenever the generator falls behind the discriminator (whenever smoothed l_g_gan increases). Can mitigate GAN collapse by preventing the discriminator from overpowering the generator.

  Type: bool


### aux_crop_size

  Experimental. When above 0, the feature losses (perceptualloss, resnetperceptualloss, convnextperceptualloss, fdlloss, distsloss, adistsloss, contextualloss, perceptualanimeloss, linedistillerloss) and the GAN loss, for both the generator and the discriminator, see one random aux_crop_size x aux_crop_size window of the HR patches per iteration instead of the whole patches. The window is drawn once per batch, so every sample in it uses the same position. Pixel, SSIM and color losses (including oklabwaveletloss), and aesoploss, still see the whole patch. For light generators, those losses and the discriminator are most of a GAN step, so a smaller window makes the step much cheaper, at the cost of noisier gradients for those terms. Since the window position is uniform, pixels near the patch borders are inside it less often than central ones and get less gradient from those losses. In one test at equal training time (aux_crop_size 128 on a 256 HR patch), image corners came out slightly but measurably worse, and centres slightly better. With adaptive_d, the pauses follow the EMA of l_g_gan computed on the window, which is noisier than on the whole patch. It changes training, so compare quality at equal training time before relying on it. On a patch side no larger than aux_crop_size, the window uses the whole side, so the window can be rectangular. The discriminator must accept the window size: it's checked with one discriminator forward at startup. Must be a multiple of 16, and smaller than the HR patch to have any effect. Only SR models (not the autoencoder model) support it. 0 turns it off.

  Type: int
### reuse_d_fake_forward

  Whether the discriminator's update reuses the discriminator forward on the generator output from the generator's GAN loss, instead of running it again. Saves one of the three discriminator forwards per iteration: about 6-8% faster on light generators, but peak VRAM rises by about 3-10%, because the discriminator's graph on the generator output is kept through the generator's backward and step. With gan_type rpgan the generator's loss also runs the discriminator on the real image, so both forwards are reused: two of the four discriminator forwards per iteration, and two discriminator graphs are kept. On the SPAN-S GAN template with dunet that was 17% faster with 41% more peak VRAM (2.6 to 3.7 GB). The forwards of rpgan's R1/R2 gradient penalties are separate and not reused. The generator's gradients are the same. The discriminator's differ only because its spectral norm runs one power iteration fewer per iteration, or two fewer with rpgan (and a discriminator with batch norm or dropout sees that many forwards fewer). That difference is small for dunet, but for discriminators using the older spectral norm (patchgandiscriminatorsn, multiscalepatchgandiscriminatorsn, metagan2, metagan3) the first iterations of a run from scratch differ noticeably until the power iteration warms up. Has no effect without a GAN loss and both optimizers.

  Type: bool
### optim_g

  The optimizer to use for the generator model.

  Type: dict
### ema_decay

  The decay factor to use for EMA (exponential moving average). Set to 0 to disable EMA.

  Type: float
### ema_switch_iter

  How often to switch EMA model to online model, in iterations. Set to 0 to disable.

  Type: float


### grad_clip

  Whether or not to enable gradient clipping, which can improve stability when using higher learning rates, but can also cause issues if the grad clip max norm is too small.

  Type: bool
### grad_clip_max_norm

  Max norm of gradients for gradient clipping.

  Type: float
### warmup_iter

  Gradually ramp up learning rates until this iteration, to stabilize early training. Use -1 to disable.

  Type: int
### restart_scheduler

  Deprecated and ignored; delete it from the config. A resume always continues the scheduler from its saved progress with the settings in the training config (such as milestones, T_max and the optimizer lr), logs the changed settings as warnings, and recomputes the learning rate for the resumed iteration. WarmupStableDecayLR changes are only reported when they change the learning rate at the resumed iteration, and a change to warmup_iter alone is not detected.

  Type: bool
### scheduler

  Options for the optimizer scheduler. If there are multiple optimizers, both will use the same scheduler options.

  Type: dict
### optim_d

  The optimizer to use for the discriminator model.

  Type: dict
### optim_ae

  The optimizer to use for the autoencoder model.

  Type: dict
### losses

  The list of loss functions to optimize.

  Type: list


















### use_moa

  Whether to enable mixture of augmentations, which augments the dataset on the fly to create more variety and help the model generalize.

  Type: bool
### moa_augs

  The list of augmentations to choose from, only one is selected per iteration.

  Type: list
### moa_probs

  The probability each augmentation in moa_augs will be applied. Total should add up to 1.

  Type: list
### moa_debug

  Save images before and after augment to debug/moa folder inside of the root training directory.

  Type: bool
### moa_debug_limit

  The max number of iterations to save augmentation images for.

  Type: int
### line_prob

  Chance for each training image to get thin smooth curves in random colours drawn on its GT, and a new LQ made from that GT with a bicubic downscale. Together with `lq_chroma_prob` it teaches a model to restore the colour of thin lines, which photos rarely show. Needs LQ images that are plain bicubic downscales of the GT, so it suits pretraining, not datasets with other degradations. Applied before all `lq_` options. 0 turns it off.

  Type: float
### line_flat_prob

  Chance for an image picked by `line_prob` to also get a patch of flat colour behind the lines.

  Type: float
### lq_chroma_prob

  Chance for each LQ training image to get half resolution chroma, as 4:2:0 images have, scaled back up with nearest neighbour or bilinear, with the GT unchanged. Teaches a model to restore chroma. Applied after `lq_halftone_prob` and before `lq_noise_prob`. 0 turns it off.

  Type: float
### lq_noise_prob

  Chance for each LQ training image to get random colour noise (half of the time followed by JPEG compression), with the GT unchanged. Helps a restoration model remove noise its dataset doesn't contain. 0 turns it off.

  Type: float
### lq_noise_sigma

  Upper limit of the strength of the `lq_noise_prob` noise: its luma standard deviation in 8-bit codes. The lower limit is 1.

  Type: float
### lq_noise_min_chroma

  Leaves an image clean when its `lq_noise_prob` noise has a chroma to luma ratio under this, as JPEG compression can leave the noise almost grey. Keeps a model from learning to remove fine grey texture. 0 turns it off.

  Type: float
### lq_halftone_prob

  Chance for each LQ training image to be replaced with a downscaled CMYK halftone of its GT, made on the fly with random dot spacing, screen angle, resizing and JPEG quality. Gives a dataset of offline halftone LQs patterns that never repeat. Applied before `lq_noise_prob`. 0 turns it off.

  Type: float
### line_halftone_profile

  Path to `JapanColor2011Coated.icc`, which comes with Photoshop. Needed when the dataset's `line_sources` lists LRs with the recipe `halftone` or `halftone 108`: their new LRs are made on the GPU as Photoshop's Color Halftone makes them.

  Type: str
### line_halftone_fine_prob

  Share of those halftone LRs whose dots end up 0.7 to 1 LR px apart whatever the image's size, which often leaves a fine regular pattern like a printed scan's. The others are enlarged to a fixed height first, as in the Photoshop script, so small images keep little or no pattern.

  Type: float
### line_halftone_grey_prob

  Share of those halftone LRs whose pattern loses a random part of its colour, from none to all. Scanned prints can have a nearly grey pattern, which a model that has only seen colourful ones leaves in. The image's own colours stay.

  Type: float

## Validation options (`val`)

### val_enabled

  Whether to enable validations. If disabled, all validation settings below are ignored.

  Type: bool
### save_img

  Whether to save the validation images during validation, in the experiments/<name>/visualization folder.

  Type: bool
### tile_size

  Tile size of input to use during validation, reduce VRAM usage but slower inference. 0 to disable.

  Type: int
### tile_overlap

  Tile overlap to use during validation, larger is slower but reduces tile seams. Must be 0 or more, and smaller than tile_size when tiling is on.

  Type: int
### val_freq

  How often to run validations, in iterations.

  Type: int
### suffix

  Optional suffix to append to saved filenames.

  Type: str
### metrics_enabled

  Whether to run metrics calculations during validation.

  Type: bool
### metrics

  Metrics to calculate during validation, keyed by name. Each validation dataset's best value and iteration for each metric are saved in the training state. On resume, a best value is kept only if the metric's options and the dataset's dataroots and image count are unchanged. Options and dataroots are compared as written. Defaults aren't filled in, so writing out a default (such as `test_y_channel: false`) also starts that metric's best over. Paths aren't normalized, so a trailing slash, backslashes for slashes, a different drive-letter case or a reordered dataroot list also starts that dataset's bests over.

  Type: dict

## Logging options (`logger`)

### print_freq

  How often to print logs to the console, in iterations.

  Type: int
### save_checkpoint_freq

  How often to save model checkpoints and training states, in iterations.

  Type: int
### use_tb_logger

  Whether or not to enable TensorBoard logging.

  Type: bool
### save_checkpoint_format

  Format to save model checkpoints.

  Options: safetensors, pth
### keep_resume_freq

  Delete old resume points to save disk space. After each save, the training states and resume weights (`resume_models/`) of earlier updates are deleted unless their update is a multiple of this. The newest resume point and every EMA or generator weight in `models/` are always kept. 0 keeps only the newest resume point. Must be a multiple of `save_checkpoint_freq`. Leave empty to keep every resume point.

  Type: int

