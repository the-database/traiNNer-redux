from typing import Annotated, Any, Literal

from msgspec import Meta, Struct, field

from traiNNer.utils.types import PixelFormat


class StrictStruct(Struct, forbid_unknown_fields=True):
    pass


class WandbOptions(StrictStruct):
    resume_id: str | None = None
    project: str | None = None


class DatasetOptions(StrictStruct):
    name: Annotated[
        str,
        Meta(
            description="Name of the dataset. It should be unique compared to other datasets in this config, but the exact name isn't very important."
        ),
    ]
    type: str
    io_backend: Annotated[
        dict[str, Any],
        Meta(
            description="Where the dataset's images are read from. `{type: disk}` reads image files, folders and .zip archives. `{type: lmdb}` reads LMDBs made by `scripts/data_preparation/create_lmdb.py`: set `dataroot_gt`/`dataroot_lq` to the .lmdb folders. LMDB needs `pip install -e .[lmdb]` and works with PairedImageDataset, SingleImageDataset, SingleGtDataset and RealESRGANDataset."
        ),
    ] = field(default_factory=lambda: {"type": "disk"})
    decoded_cache_mib: Annotated[
        int,
        Meta(
            ge=0,
            description="MiB per data-loader worker for decoded PairedImageDataset images. Random crops and augmentation run on every visit. Zero disables the cache. libvips .v files are never cached, since they are memory-mapped and a crop reads only its own pixels.",
        ),
    ] = 0

    num_worker_per_gpu: Annotated[
        int | None,
        Meta(
            description="Number of subprocesses to use for data loading with PyTorch dataloader."
        ),
    ] = None
    batch_size_per_gpu: Annotated[
        int | None,
        Meta(
            description="Increasing stabilizes training but going too high can cause issues. Use multiple of 8 for best performance with AMP. A higher batch size, like 32 or 64 is more important when training from scratch, while smaller batches like 8 can be used when training with a quality pretrain model."
        ),
    ] = None
    accum_iter: Annotated[
        int,
        Meta(
            description="Using values larger than 1 simulates higher batch size by trading performance for reduced VRAM usage. If accum_iter = 4 and batch_size_per_gpu = 6 then effective batch size = 4 * 6 = 24 but performance may be as much as 4 times as slow."
        ),
    ] = 1

    use_hflip: Annotated[
        bool, Meta(description="Randomly flip the images horizontally.")
    ] = True
    use_rot: Annotated[bool, Meta(description="Randomly rotate the images.")] = True
    grain_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Training only. Chance to add film grain to a sample (an image pair, or a whole video stream with fresh grain each frame), matched to DaVinci Resolve's film grain: Gaussian-filtered grain from Resolve's five sizes and between them, 1.5-15 codes in midtones, weaker in deep shadows and near white, mostly monochrome. The LR gets the same grain area-downscaled, so the model learns to keep grain while removing other damage. With on-the-fly LR (`recurrent_lq_degradation: dvd`, Real-ESRGAN datasets) the grain is added to the HR before degrading.",
        ),
    ] = 0.0
    flat_color_overlay_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Training only. Chance to blend one flat colour (dark, balanced or light) over HR and LR at 15-80 % opacity, as in AnimeJaNai's flat colour overlay variants.",
        ),
    ] = 0.0
    pattern_overlay_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Training only. Chance to blend a scanline pattern (squares of line gratings at random angles, periods and softness on near-white) over the HR at 5-50 % opacity, with the LR getting it area-downscaled, as in AnimeJaNai's pattern overlay variants.",
        ),
    ] = 0.0
    invert_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Training only. Chance to invert the colours of HR and LR.",
        ),
    ] = 0.0
    content_aug_size_scale: Annotated[
        float,
        Meta(
            gt=0,
            description="Scales grain size and pattern line period, which are set for 3840x2160 HR. Use about 0.5 for 1080p-sized HR of the same content.",
        ),
    ] = 1.0
    check_image_sizes: Annotated[
        bool,
        Meta(
            description="Check at startup that every training pair can be cropped: each HR image exactly scale times its LR image, and each LR image at least lq_size. Reads every image header, which adds roughly 0.3 ms per pair on each start and resume. Turn it off for very large datasets you have already checked."
        ),
    ] = True
    mean: list[float] | None = None
    std: list[float] | None = None
    gt_size: int | tuple[int, int] | None = None
    lq_size: Annotated[
        int | tuple[int, int] | None,
        Meta(
            description="During training, a square of this size is cropped from LR images. Larger is usually better but uses more VRAM. Previously gt_size, use lq_size = gt_size / scale to convert. Use multiple of 8 for best performance with AMP. Paired image and video datasets also accept a [width, height] rectangle. To train on full frames, set it to the LR image size; 90 degree rotation is then skipped for images the rotated crop doesn't fit."
        ),
    ] = None
    color: Literal["y"] | None = None
    phase: str | None = None
    scale: int | None = None
    dataset_enlarge_ratio: Annotated[
        Literal["auto"] | int,
        Meta(
            description="Increase if the dataset is less than 1000 images to avoid slowdowns. Auto will automatically enlarge small datasets only."
        ),
    ] = "auto"
    prefetch_mode: str | None = None
    pin_memory: bool = True
    persistent_workers: bool = True
    num_prefetch_queue: int = 1
    prefetch_factor: int | None = 2

    clip_size: Annotated[
        int | None,
        Meta(
            description="Number of frames per clip in `PairedVideoDataset`. Must match the `clip_size` option for video generator networks such as `tscunet`."
        ),
    ] = None
    temporal_window: Annotated[
        int,
        Meta(
            ge=1,
            description="Number of consecutive center HR frames returned per training sample by `PairedVideoDataset` (default 1). Set to 3 or more when training with temporal losses such as `spatiotemporalloss`; the dataset loads `clip_size + temporal_window - 1` LR frames and `temporal_window` HR frames with identical crop and augmentation, and the generator runs once per HR frame, so an iteration costs about `temporal_window` times as much. Without a temporal loss only the center frame is trained on, so leave it at 1. Training only: validation and test datasets always use 1.",
        ),
    ] = 1
    recurrent_reset_prob: Annotated[
        float,
        Meta(
            ge=0.0,
            le=1.0,
            description="Probability of resetting a recurrent stream slot to h=0 at a window boundary (StatefulVideoBatchSampler).",
        ),
    ] = 0.1
    recurrent_cut_prob: Annotated[
        float,
        Meta(
            ge=0.0,
            le=1.0,
            description="Probability of injecting an unreset mid-window scene cut in a recurrent training window (StatefulVideoBatchSampler).",
        ),
    ] = 0.05
    recurrent_held_skip_prob: Annotated[
        float,
        Meta(
            ge=0.0,
            le=1.0,
            description="Probability of applying precomputed full-frame core/held v2 skip traces to a recurrent training window (default 1.0).",
        ),
    ] = 1.0
    recurrent_long_span_prob: Annotated[
        float,
        Meta(
            ge=0.0,
            le=1.0,
            description="Probability that a recurrent stream slot draws a long span for long-horizon stability training: as many frames as the scene has, placed so every frame is equally likely to be covered (a span starting mid-scene is cut short at its end, so it averages about half a scene), and exempt from mid-window cuts. Other spans are max(2T, 16) to max(8T, 64) frames long, for window length T.",
        ),
    ] = 0.2
    recurrent_held_tile_thresh: Annotated[
        float,
        Meta(
            ge=0.0,
            description="Held-frame 8x8 tile-max diff threshold T in 8-bit levels (core/held v2 default 2.5).",
        ),
    ] = 2.5
    recurrent_held_fade_thresh: Annotated[
        float,
        Meta(
            ge=0.0,
            description="Held-frame 4x4 luma-region fade guard threshold F in 8-bit levels (core/held v2 default 0.15).",
        ),
    ] = 0.15
    recurrent_held_max_run: Annotated[
        int,
        Meta(
            ge=0,
            description="Maximum consecutive held-frame skips before forcing an upscale (core/held v2 default 24).",
        ),
    ] = 24
    recurrent_lq_degradation: Annotated[
        Literal["none", "dvd"],
        Meta(
            description="How `PairedVideoDataset` gets LR frames for training. `none` (default) reads them from `dataroot_lq`. `dvd` needs only `dataroot_gt` and synthesizes NTSC-DVD LR on the fly from each HR crop: an antialiased downscale by `scale`, mastering softness and halos, optional composite (dot crawl, cross-colour), chroma loss, noise, MPEG-2 4:2:0 at fixed quantisers with an optional H.264 re-encode, and chroma upsampling as the AnimeJaNai player does it. Parameters are drawn per stream and held for its whole length. Recurrent networks get streams from the stateful sampler; other archs get each sample as a short stream around the indexed frame, encoded from a random earlier frame so it can land anywhere in a GOP (with `clip_size: 1` and `temporal_window: 1` a sample is a plain image pair, for single-frame archs). HR frames should already be at `scale` times the LR geometry the model will see (for a 2x NTSC model, the coded 720x480 grid: 1440x960, not aspect-corrected). Held-frame traces come from HR frames area-downscaled by `scale`; a skip is dropped when the synthetic LR frame visibly changed. Rotation and vertical flips are disabled, since the artefacts are axis- and line-order-specific; `use_hflip` still applies."
        ),
    ] = "none"
    recurrent_dvd_clean_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="With `recurrent_lq_degradation: dvd`, share of streams that get only a clean downscale and a light MPEG-2 encode, so the model does not over-process good sources.",
        ),
    ] = 0.1
    recurrent_dvd_composite_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="With `recurrent_lq_degradation: dvd`, share of degraded streams that get an NTSC composite round trip (dot crawl and cross-colour).",
        ),
    ] = 0.25
    recurrent_dvd_line_wobble_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="With `recurrent_lq_degradation: dvd`, share of degraded camera streams (see `recurrent_camera_prob`) whose thin lines wobble: each stroke shifts by its own sub-pixel snap error as the camera moves, while the picture as a whole moves smoothly.",
        ),
    ] = 0.0
    recurrent_dvd_line_wobble_lines_only: Annotated[
        bool,
        Meta(
            description="With `recurrent_dvd_line_wobble_prob`, move only thin high-contrast strokes (lines, small highlights); false moves every detail, soft shading included.",
        ),
    ] = True
    recurrent_camera_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="With `recurrent_lq_degradation: dvd`, share of streams rendered as a synthetic camera move (pan and zoom at sub-pixel steps) over the scene's HR frames, with fresh noise and grain every frame.",
        ),
    ] = 0.0
    recurrent_camera_still_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Share of camera streams that move over a single HR frame, like an anime pan over one cel. Their frame-to-frame motion is exact and supervises RVSR's flow (`flow_sup_weight`).",
        ),
    ] = 0.75
    recurrent_camera_max_speed: Annotated[
        float,
        Meta(
            gt=0,
            description="Fastest camera pan, in LR px per frame. Speeds are drawn skewed towards slow, sub-pixel moves.",
        ),
    ] = 3.0
    recurrent_camera_zoom_prob: Annotated[
        float,
        Meta(ge=0, le=1, description="Share of camera streams that also zoom."),
    ] = 0.4
    recurrent_camera_max_zoom: Annotated[
        float,
        Meta(
            ge=1,
            description="Widest camera zoom, as source px per output px; the output never upsamples the source.",
        ),
    ] = 1.3
    recurrent_layer_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Share of still camera streams (`recurrent_camera_still_prob`) that also get a moving layer: a cel cut from another frame of the scene, outlined like line art, moving on its own path (position, rotation, scale and a smooth bend that changes over time, like hair or cloth) over the camera's frames. Its exact per-pixel flow, with occluded and uncovered pixels left out, supervises RVSR's flow and `CameraTemporalLoss` on character-like motion.",
        ),
    ] = 0.0
    recurrent_layer_static_camera_prob: Annotated[
        float,
        Meta(
            ge=0,
            le=1,
            description="Share of moving-layer streams (`recurrent_layer_prob`) whose camera holds still, so only the layer moves.",
        ),
    ] = 0.4

    dataroot_gt: Annotated[
        str | list[str] | None,
        Meta(
            description="Path to the HR (high res) images in your training dataset. Specify one or multiple folders or uncompressed (Store / level 0) .zip archives (works with default io_backend type 'disk'; if the HR and LR files only pair without their wrapper folders, wrappers in zips are stripped when they name the same content and differ only in their HR/LR role, such as hr/ vs lr/, ds/hr/ vs ds/lr/, train_HR/ vs train_LR/, frames/ vs frames_lr/, HR/ vs LR/x4/, or DIV2K_train_HR/ vs DIV2K_train_LR_bicubic/X4/ (the DIV2K and Flickr2K unknown, mild, difficult and wild tracks too). Other layouts, such as REDS train_sharp/ vs train_sharp_bicubic/X4/ or BasicSR's _sub folders, are not stripped: re-create those archives without the wrapper folder.) Files and folders whose name starts with a dot, such as .DS_Store, are skipped, and so are sidecar files such as Thumbs.db, readme.txt or a caption next to each image."
        ),
    ] = None
    dataroot_lq: Annotated[
        str | list[str] | None,
        Meta(
            description="Path to the LR (low res) images in your training dataset. Specify one or multiple folders or uncompressed (Store / level 0) .zip archives (works with default io_backend type 'disk'; if the HR and LR files only pair without their wrapper folders, wrappers in zips are stripped when they name the same content and differ only in their HR/LR role, such as hr/ vs lr/, ds/hr/ vs ds/lr/, train_HR/ vs train_LR/, frames/ vs frames_lr/, HR/ vs LR/x4/, or DIV2K_train_HR/ vs DIV2K_train_LR_bicubic/X4/ (the DIV2K and Flickr2K unknown, mild, difficult and wild tracks too). Other layouts, such as REDS train_sharp/ vs train_sharp_bicubic/X4/ or BasicSR's _sub folders, are not stripped: re-create those archives without the wrapper folder.) Files and folders whose name starts with a dot, such as .DS_Store, are skipped, and so are sidecar files such as Thumbs.db, readme.txt or a caption next to each image."
        ),
    ] = None
    lq_resize_mode: Annotated[
        Literal["bilinear", "bicubic", "nearest-exact", "lanczos", "area"] | None,
        Meta(
            description="If set, synthesize LQ from GT on the GPU each batch using this resize mode. Intended for GT-only datasets such as `SingleGtDataset`. Skips all other degradations, so it runs faster and is simpler to configure than the full on-the-fly (`high_order_degradation`) pipeline when you only need a plain downsample."
        ),
    ] = None
    meta_info: Annotated[
        str | None,
        Meta(
            description="Path to a text file listing the images to use instead of every image in the dataroot folders. Each line is an image path relative to each folder (`dataroot_gt` for paired datasets, whose LQ names follow `filename_tmpl`), optionally followed by ` (h,w,c)` and a compression level as in the `meta_info.txt` that `create_lmdb.py` writes. Blank lines are skipped."
        ),
    ] = None
    manifest: Annotated[
        str | None,
        Meta(
            description="Path to a manifest file listing the training pairs of `PairedImageDataset`, used instead of `dataroot_gt` and `dataroot_lq`. Each line is `count<TAB>lq_path<TAB>gt_path`, with an optional fourth `group` column; the pair is used `count` times per epoch, so the counts set each category's share without a folder of symlinks. Relative paths are resolved against the manifest's folder, and lines starting with `#` are skipped. Training only, with the default `disk` io_backend. `scripts/data_preparation/symlinks_to_manifest.py` converts an existing symlink dataset."
        ),
    ] = None
    line_sources: Annotated[
        str | None,
        Meta(
            description="Path to a text file with one `lq_path<TAB>hr4x_path<TAB>recipe` per line. Pairs whose LR is listed get thin smooth curves drawn on their 4x HR with a chance of `line_prob`, and a new 2x GT and LR made from it with the degradations their saved LR was made with (`dejpeg`, `dejpeg gg`, `dejpeg128`, `dejpeg128 gg`, `text`, `halftone` or `halftone 108`, IllustrationJaNai's LRs; the halftones need `line_halftone_profile` in the train section, `text` needs `pip install chainner_ext`). Teaches a model to restore the colour of thin lines on degraded LRs too. `PairedImageDataset` at scale 2 only. Needs ImageMagick 7 and `pip install wand`."
        ),
    ] = None
    line_prob: Annotated[
        float,
        Meta(description="Chance for each pair listed in `line_sources` to get lines."),
    ] = 0.5
    line_flat_prob: Annotated[
        float,
        Meta(
            description="Share of the pairs with lines that also get a patch of flat colour behind them, which often covers most of the crop."
        ),
    ] = 0.5
    remake_prob: Annotated[
        float,
        Meta(
            description="Chance for each pair listed in `line_sources` that gets no lines to be made anew from its 4x HR all the same, so its LR has new random settings each time. 1 makes every listed pair on the fly."
        ),
    ] = 0
    filename_tmpl: Annotated[
        str,
        Meta(
            description="Filename template to use for LR images. Commonly used values might be `{}x2` or `{}x4`, which should be used if the HR dataset filename is in the format `filename.png` while the LR dataset filename is in the format `filenamex2.png` or `filenamex4.png`. This is common on some research datasets such as DIV2K or DF2K. With a template other than `{}`, HR files with no matching LR file are skipped with one warning, unless none pair or a wrapper folder is the likely cause, which raises an error. Sidecar files such as Thumbs.db, readme.txt or a caption next to each image are left out on both sides."
        ),
    ] = "{}"

    blur_kernel_size: int = 12
    kernel_list: list[str] = field(
        default_factory=lambda: [
            "iso",
            "aniso",
            "generalized_iso",
            "generalized_aniso",
            "plateau_iso",
            "plateau_aniso",
        ]
    )
    kernel_prob: list[float] = field(
        default_factory=lambda: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
    )
    kernel_range: tuple[int, int] = (5, 17)
    sinc_prob: float = 0
    blur_sigma: tuple[float, float] = (0.2, 2)
    betag_range: tuple[float, float] = (0.5, 4)
    betap_range: tuple[float, float] = (1, 2)

    blur_kernel_size2: int = 12
    kernel_list2: list[str] = field(
        default_factory=lambda: [
            "iso",
            "aniso",
            "generalized_iso",
            "generalized_aniso",
            "plateau_iso",
            "plateau_aniso",
        ]
    )
    kernel_prob2: list[float] = field(
        default_factory=lambda: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
    )
    kernel_range2: tuple[int, int] = (5, 17)
    sinc_prob2: float = 0
    blur_sigma2: tuple[float, float] = (0.2, 1)
    betag_range2: tuple[float, float] = (0.5, 4)
    betap_range2: tuple[float, float] = (1, 2)

    final_sinc_prob: float = 0
    final_kernel_range: tuple[int, int] = (5, 17)


class PathOptions(StrictStruct):
    experiments_root: str | None = None
    models: str | None = None
    resume_models: str | None = None
    training_states: str | None = None
    log: str | None = None
    visualization: str | None = None
    results_root: str | None = None

    pretrain_network_g: Annotated[
        str | None,
        Meta(
            description="Path to the pretrain model for the generator. `pth` and `safetensors` formats are supported."
        ),
    ] = None
    pretrain_network_g_teacher: Annotated[
        str | None,
        Meta(
            description="Path to the pretrain model for the teacher of the generator. `pth` and `safetensors` formats are supported."
        ),
    ] = None
    pretrain_network_g_path: str | None = None
    pretrain_network_ae_path: str | None = None
    param_key_g: str | None = None
    strict_load_g: Annotated[
        bool,
        Meta(
            description="Whether to load the pretrain model for the generator in strict mode. It should be enabled in most cases, unless you want to partially load a pretrain of a different scale or with slightly different hyperparameters."
        ),
    ] = True
    resume_state: str | None = None
    pretrain_network_g_ema: str | None = None

    pretrain_network_d: Annotated[
        str | None,
        Meta(
            description="Path to the pretrain model for the discriminator. `pth` and `safetensors` formats are supported."
        ),
    ] = None
    param_key_d: str | None = None
    strict_load_d: Annotated[
        bool,
        Meta(
            description="Whether to load the pretrain model for the discriminator in strict mode. It should be enabled in most cases."
        ),
    ] = True
    pretrain_network_ae: Annotated[
        str | None,
        Meta(
            description="Path to the pretrain model for the autoencoder. `pth` and `safetensors` formats are supported."
        ),
    ] = None
    pretrain_network_ae_ema: str | None = None
    pretrain_network_ae_decoder: Annotated[
        str | None,
        Meta(
            description="Path to the pretrain model for the decoder of the autoencoder. `pth` and `safetensors` formats are supported."
        ),
    ] = None
    pretrain_network_ae_decoder_ema: str | None = None
    ignore_resume_networks: list[str] | None = None


class OnnxOptions(StrictStruct):
    dynamo: bool = False
    opset: int = 20
    shape: str = "1x3xHxW"
    verify: bool = True
    dtype: Literal["fp32", "fp16", "bf16"] = "fp16"
    bf16_exclude_depthwise: bool = True
    io_dtype: Literal["auto", "fp32", "fp16"] = "auto"
    optimize: bool = True
    wrap_5d_to_4d: bool = True


class EcoOptions(StrictStruct):
    enabled: Annotated[
        bool,
        Meta(
            description="Enable ECO (Empirical Centroid-oriented Optimization) training. Requires a teacher network (network_g_teacher)."
        ),
    ] = False
    end_ratio: Annotated[
        float,
        Meta(
            description="Fraction of total_iter at which the mixup alpha reaches 1 (vanilla training). Before this, alpha ramps linearly from 0 (pure teacher-output targets) to 1."
        ),
    ] = 0.75
    mode: Annotated[
        Literal["full", "hr_only"],
        Meta(
            description="ECO mixup mode. 'full' mixes both the student input (LR) and target (HR) with teacher-derived tensors, preferred for training bicubic from scratch. 'hr_only' keeps the student input as real LR throughout training and only blends the target between teacher output and real HR, closer to scheduled knowledge distillation, preferred for real-SR + GAN where you want teacher signal on fidelity losses but no curriculum on the input distribution."
        ),
    ] = "full"


class TrainOptions(StrictStruct):
    total_iter: Annotated[
        int, Meta(description="The total number of iterations to train.")
    ]
    adaptive_d: Annotated[
        bool,
        Meta(
            description="Whether the discriminator updates adaptively. That is, discriminator updates are paused whenever the generator falls behind the discriminator (whenever smoothed l_g_gan increases). Can mitigate GAN collapse by preventing the discriminator from overpowering the generator."
        ),
    ] = False
    adaptive_d_ema_decay: float = 0.999
    adaptive_d_threshold: float = 1.02
    aux_crop_size: Annotated[
        int,
        Meta(
            ge=0,
            multiple_of=16,
            description="Experimental. When above 0, the feature losses (perceptualloss, resnetperceptualloss, convnextperceptualloss, fdlloss, distsloss, adistsloss, contextualloss, perceptualanimeloss, linedistillerloss) and the GAN loss, for both the generator and the discriminator, see one random aux_crop_size x aux_crop_size window of the HR patches per iteration instead of the whole patches. The window is drawn once per batch, so every sample in it uses the same position. Pixel, SSIM and color losses (including oklabwaveletloss), and aesoploss, still see the whole patch. For light generators, those losses and the discriminator are most of a GAN step, so a smaller window makes the step much cheaper, at the cost of noisier gradients for those terms. Since the window position is uniform, pixels near the patch borders are inside it less often than central ones and get less gradient from those losses. In one test at equal training time (aux_crop_size 128 on a 256 HR patch), image corners came out slightly but measurably worse, and centres slightly better. With adaptive_d, the pauses follow the EMA of l_g_gan computed on the window, which is noisier than on the whole patch. It changes training, so compare quality at equal training time before relying on it. On a patch side no larger than aux_crop_size, the window uses the whole side, so the window can be rectangular. The discriminator must accept the window size: it's checked with one discriminator forward at startup. Must be a multiple of 16, and smaller than the HR patch to have any effect. Only SR models (not the autoencoder model) support it. 0 turns it off.",
        ),
    ] = 0
    reuse_d_fake_forward: Annotated[
        bool,
        Meta(
            description="Whether the discriminator's update reuses the discriminator forward on the generator output from the generator's GAN loss, instead of running it again. Saves one of the three discriminator forwards per iteration: about 6-8% faster on light generators, but peak VRAM rises by about 3-10%, because the discriminator's graph on the generator output is kept through the generator's backward and step. With gan_type rpgan the generator's loss also runs the discriminator on the real image, so both forwards are reused: two of the four discriminator forwards per iteration, and two discriminator graphs are kept. On the SPAN-S GAN template with dunet that was 17% faster with 41% more peak VRAM (2.6 to 3.7 GB). The forwards of rpgan's R1/R2 gradient penalties are separate and not reused. The generator's gradients are the same. The discriminator's differ only because its spectral norm runs one power iteration fewer per iteration, or two fewer with rpgan (and a discriminator with batch norm or dropout sees that many forwards fewer). That difference is small for dunet, but for discriminators using the older spectral norm (patchgandiscriminatorsn, multiscalepatchgandiscriminatorsn, metagan2, metagan3) the first iterations of a run from scratch differ noticeably until the power iteration warms up. Has no effect without a GAN loss and both optimizers."
        ),
    ] = False
    optim_g: Annotated[
        dict[str, Any] | None,
        Meta(description="The optimizer to use for the generator model."),
    ] = None
    ema_decay: Annotated[
        float,
        Meta(
            description="The decay factor to use for EMA (exponential moving average). Set to 0 to disable EMA."
        ),
    ] = 0
    ema_switch_iter: Annotated[
        float,
        Meta(
            description="How often to switch EMA model to online model, in iterations. Set to 0 to disable."
        ),
    ] = 0
    ema_update_after_step: int = 0  # no warmup
    ema_power: float = 10  # no warmup
    grad_clip: Annotated[
        bool,
        Meta(
            description="Whether or not to enable gradient clipping, which can improve stability when using higher learning rates, but can also cause issues if the grad clip max norm is too small."
        ),
    ] = False
    grad_clip_max_norm: Annotated[
        float, Meta(description="Max norm of gradients for gradient clipping.")
    ] = 100.0
    warmup_iter: Annotated[
        int,
        Meta(
            description="Gradually ramp up learning rates until this iteration, to stabilize early training. Use -1 to disable."
        ),
    ] = -1
    restart_scheduler: Annotated[
        bool | None,
        Meta(
            description="Deprecated and ignored; delete it from the config. A resume always continues the scheduler from its saved progress with the settings in the training config (such as milestones, T_max and the optimizer lr), logs the changed settings as warnings, and recomputes the learning rate for the resumed iteration. WarmupStableDecayLR changes are only reported when they change the learning rate at the resumed iteration, and a change to warmup_iter alone is not detected."
        ),
    ] = None
    scheduler: Annotated[
        dict[str, Any] | None,
        Meta(
            description="Options for the optimizer scheduler. If there are multiple optimizers, both will use the same scheduler options."
        ),
    ] = None
    optim_d: Annotated[
        dict[str, Any] | None,
        Meta(description="The optimizer to use for the discriminator model."),
    ] = None
    optim_ae: Annotated[
        dict[str, Any] | None,
        Meta(description="The optimizer to use for the autoencoder model."),
    ] = None

    # new losses format
    losses: Annotated[
        list[dict[str, Any]] | None,
        Meta(description="The list of loss functions to optimize."),
    ] = None

    # old losses format
    pixel_opt: dict[str, Any] | None = None
    mssim_opt: dict[str, Any] | None = None
    ms_ssim_l1_opt: dict[str, Any] | None = None
    perceptual_opt: dict[str, Any] | None = None
    contextual_opt: dict[str, Any] | None = None
    dists_opt: dict[str, Any] | None = None
    hr_inversion_opt: dict[str, Any] | None = None
    dinov2_opt: dict[str, Any] | None = None
    topiq_opt: dict[str, Any] | None = None
    pd_opt: dict[str, Any] | None = None
    fd_opt: dict[str, Any] | None = None
    ldl_opt: dict[str, Any] | None = None
    hsluv_opt: dict[str, Any] | None = None
    gan_opt: dict[str, Any] | None = None
    color_opt: dict[str, Any] | None = None
    luma_opt: dict[str, Any] | None = None
    avg_opt: dict[str, Any] | None = None
    bicubic_opt: dict[str, Any] | None = None

    use_moa: Annotated[
        bool,
        Meta(
            description="Whether to enable mixture of augmentations, which augments the dataset on the fly to create more variety and help the model generalize."
        ),
    ] = False
    moa_augs: Annotated[
        list[str],
        Meta(
            description="The list of augmentations to choose from, only one is selected per iteration."
        ),
    ] = field(default_factory=lambda: ["none", "mixup", "cutmix", "resizemix"])
    moa_probs: Annotated[
        list[float],
        Meta(
            description="The probability each augmentation in moa_augs will be applied. Total should add up to 1."
        ),
    ] = field(default_factory=lambda: [0.4, 0.084, 0.084, 0.084, 0.348])
    moa_debug: Annotated[
        bool,
        Meta(
            description="Save images before and after augment to debug/moa folder inside of the root training directory."
        ),
    ] = False
    moa_debug_limit: Annotated[
        int,
        Meta(
            description="The max number of iterations to save augmentation images for."
        ),
    ] = 100

    line_prob: Annotated[
        float,
        Meta(
            description="Chance for each training image to get thin smooth curves in random colours drawn on its GT, and a new LQ made from that GT with a bicubic downscale. Together with `lq_chroma_prob` it teaches a model to restore the colour of thin lines, which photos rarely show. Needs LQ images that are plain bicubic downscales of the GT, so it suits pretraining, not datasets with other degradations. Applied before all `lq_` options. 0 turns it off."
        ),
    ] = 0
    line_flat_prob: Annotated[
        float,
        Meta(
            description="Chance for an image picked by `line_prob` to also get a patch of flat colour behind the lines."
        ),
    ] = 0.5

    lq_chroma_prob: Annotated[
        float,
        Meta(
            description="Chance for each LQ training image to get half resolution chroma, as 4:2:0 images have, scaled back up with nearest neighbour or bilinear, with the GT unchanged. Teaches a model to restore chroma. Applied after `lq_halftone_prob` and before `lq_noise_prob`. 0 turns it off."
        ),
    ] = 0

    lq_noise_prob: Annotated[
        float,
        Meta(
            description="Chance for each LQ training image to get random colour noise (half of the time followed by JPEG compression), with the GT unchanged. Helps a restoration model remove noise its dataset doesn't contain. 0 turns it off."
        ),
    ] = 0
    lq_noise_sigma: Annotated[
        float,
        Meta(
            description="Upper limit of the strength of the `lq_noise_prob` noise: its luma standard deviation in 8-bit codes. The lower limit is 1."
        ),
    ] = 10
    lq_noise_min_chroma: Annotated[
        float,
        Meta(
            description="Leaves an image clean when its `lq_noise_prob` noise has a chroma to luma ratio under this, as JPEG compression can leave the noise almost grey. Keeps a model from learning to remove fine grey texture. 0 turns it off."
        ),
    ] = 0

    lq_halftone_prob: Annotated[
        float,
        Meta(
            description="Chance for each LQ training image to be replaced with a downscaled CMYK halftone of its GT, made on the fly with random dot spacing, screen angle, resizing and JPEG quality. Gives a dataset of offline halftone LQs patterns that never repeat. Applied before `lq_noise_prob`. 0 turns it off."
        ),
    ] = 0

    line_halftone_profile: Annotated[
        str | None,
        Meta(
            description="Path to `JapanColor2011Coated.icc`, which comes with Photoshop. Needed when the dataset's `line_sources` lists LRs with the recipe `halftone` or `halftone 108`: their new LRs are made on the GPU as Photoshop's Color Halftone makes them."
        ),
    ] = None
    line_halftone_fine_prob: Annotated[
        float,
        Meta(
            description="Share of those halftone LRs whose dots end up 0.7 to 1 LR px apart whatever the image's size, which often leaves a fine regular pattern like a printed scan's. The others are enlarged to a fixed height first, as in the Photoshop script, so small images keep little or no pattern."
        ),
    ] = 0
    line_halftone_grey_prob: Annotated[
        float,
        Meta(
            description="Share of those halftone LRs whose pattern loses a random part of its colour, from none to all. Scanned prints can have a nearly grey pattern, which a model that has only seen colourful ones leaves in. The image's own colours stay."
        ),
    ] = 0

    eco: EcoOptions = field(default_factory=EcoOptions)


class ValOptions(StrictStruct):
    val_enabled: Annotated[
        bool,
        Meta(
            description="Whether to enable validations. If disabled, all validation settings below are ignored."
        ),
    ]
    save_img: Annotated[
        bool,
        Meta(
            description="Whether to save the validation images during validation, in the experiments/<name>/visualization folder."
        ),
    ]
    tile_size: Annotated[
        int,
        Meta(
            description="Tile size of input to use during validation, reduce VRAM usage but slower inference. 0 to disable."
        ),
    ] = 0
    tile_overlap: Annotated[
        int,
        Meta(
            ge=0,
            description="Tile overlap to use during validation, larger is slower but reduces tile seams. Must be 0 or more, and smaller than tile_size when tiling is on.",
        ),
    ] = 0
    val_freq: Annotated[
        int | None, Meta(description="How often to run validations, in iterations.")
    ] = None
    suffix: Annotated[
        str | None, Meta(description="Optional suffix to append to saved filenames.")
    ] = None

    metrics_enabled: Annotated[
        bool, Meta(description="Whether to run metrics calculations during validation.")
    ] = False
    metrics: Annotated[
        dict[str, Any] | None,
        Meta(
            description="Metrics to calculate during validation, keyed by name. Each validation dataset's best value and iteration for each metric are saved in the training state. On resume, a best value is kept only if the metric's options and the dataset's dataroots and image count are unchanged. Options and dataroots are compared as written. Defaults aren't filled in, so writing out a default (such as `test_y_channel: false`) also starts that metric's best over. Paths aren't normalized, so a trailing slash, backslashes for slashes, a different drive-letter case or a reordered dataroot list also starts that dataset's bests over."
        ),
    ] = None
    pbar: bool = True

    def __post_init__(self) -> None:
        # Tiles advance by tile_size - tile_overlap, so the stride must be positive.
        if self.tile_size > 0 and self.tile_overlap >= self.tile_size:
            raise ValueError(
                f"tile_overlap ({self.tile_overlap}) must be smaller than tile_size "
                f"({self.tile_size}). Lower tile_overlap, raise tile_size, or set "
                f"tile_size to 0 to turn tiling off."
            )


class LogOptions(StrictStruct):
    print_freq: Annotated[
        int, Meta(description="How often to print logs to the console, in iterations.")
    ]
    save_checkpoint_freq: Annotated[
        int,
        Meta(
            description="How often to save model checkpoints and training states, in iterations."
        ),
    ]
    use_tb_logger: Annotated[
        bool, Meta(description="Whether or not to enable TensorBoard logging.")
    ]
    save_checkpoint_format: Annotated[
        Literal["safetensors", "pth"],
        Meta(description="Format to save model checkpoints."),
    ] = "safetensors"
    keep_resume_freq: Annotated[
        int | None,
        Meta(
            description="Delete old resume points to save disk space. After each save, the training states and resume weights (`resume_models/`) of earlier updates are deleted unless their update is a multiple of this. The newest resume point and every EMA or generator weight in `models/` are always kept. 0 keeps only the newest resume point. Must be a multiple of `save_checkpoint_freq`. Leave empty to keep every resume point."
        ),
    ] = None
    wandb: WandbOptions | None = None

    def __post_init__(self) -> None:
        k = self.keep_resume_freq
        if k is not None and (k < 0 or (k > 0 and k % self.save_checkpoint_freq != 0)):
            raise ValueError(
                f"keep_resume_freq ({k}) must be 0 or a multiple of "
                f"save_checkpoint_freq ({self.save_checkpoint_freq})."
            )


class ReduxOptions(StrictStruct):
    name: Annotated[
        str,
        Meta(
            description="Name of the experiment. It should be a unique name if you want to run a new experiment. If you enable auto resume, the experiment with this name will be resumed instead of starting a new training run."
        ),
    ]
    scale: Annotated[
        int,
        Meta(
            description="Scale of the model. Most architectures support a scale of 1, 2, 3, 4, or 8. A scale of 1 can be used for restoration models that don't change the resolution of the input image. A scale of 2 means the width and height of the input image are doubled, so a 640x480 input will be upscaled to 1280x960."
        ),
    ]
    num_gpu: Annotated[
        Literal["auto"] | int,
        Meta(
            description="The number of GPUs to use for training, if using multiple GPUs."
        ),
    ]
    path: PathOptions

    input_pixel_format: Annotated[
        PixelFormat, Meta(description="Input pixel format.")
    ] = "rgb"
    output_pixel_format: Annotated[
        PixelFormat, Meta(description="Output pixel format.")
    ] = "rgb"

    network_g: Annotated[
        dict[str, Any] | None, Meta(description="The options for the generator model.")
    ] = None
    network_g_teacher: Annotated[
        dict[str, Any] | None,
        Meta(description="The options for the teacher generator model."),
    ] = None
    network_d: Annotated[
        dict[str, Any] | None,
        Meta(description="The options for the discriminator model."),
    ] = None
    network_ae: Annotated[
        dict[str, Any] | None,
        Meta(description="The options for the autoencoder model."),
    ] = None

    manual_seed: Annotated[
        int | None,
        Meta(
            description="Random seed for training, useful for removing randomness when testing the effect of different settings."
        ),
    ] = None
    deterministic: Annotated[
        bool,
        Meta(
            description="Enables torch.use_deterministic_algorithms. Slows down training, only use when reproducibility is critical."
        ),
    ] = False
    dist: bool | None = None
    launcher: str | None = None
    rank: int | None = None
    world_size: int | None = None
    auto_resume: bool | None = None
    watch: bool = False
    start_iter: int = 0
    is_train: bool | None = None
    root_path: str | None = None
    switch_iter_per_epoch: int = 1

    use_amp: Annotated[
        bool, Meta(description="Speed up training and reduce VRAM usage. NVIDIA only.")
    ] = False
    amp_bf16: Annotated[
        bool,
        Meta(
            description="Use bf16 instead of fp16 for AMP, RTX 3000 series or newer only. Only recommended if fp16 doesn't work."
        ),
    ] = False
    use_channels_last: Annotated[
        bool,
        Meta(
            description="Enable channels last memory format while using AMP. Reduces VRAM and speeds up training for most architectures, but some architectures are slower with channels last."
        ),
    ] = True
    fast_matmul: Annotated[
        bool, Meta(description="Trade precision for performance.")
    ] = False
    use_cuda_graph: Annotated[
        bool | Literal["auto"],
        Meta(
            description="Record the training step (forward, backward and optimizer step) as a CUDA graph after a few warmup iterations, then replay it every iteration. This removes most of the per-kernel launch overhead, which is often the bottleneck for small archs or small batches, and unlike use_compile it only takes seconds on startup and leaves no cache. It uses somewhat more VRAM, and the speedup shrinks as the batch grows, so leave it off when VRAM limits the batch or crop size. With auto, training times eager steps and then replays at startup (on the GPU, without pausing training, comparing medians of 10 steps, until two such windows in a row agree within 3% so the GPU has reached its full clock, or for at most 6 windows, which the log then says) and keeps the graph only if replay is at least 5% faster per update; the choice and both times are logged. The trial runs again on every start or resume, so the choice can differ between runs. Requires a fused optimizer (Adam or AdamW) and fixed training patch sizes. On several GPUs it needs distributed training (torchrun), and the recorded step averages the gradients itself instead of DistributedDataParallel, which stays so when auto keeps eager, so on several GPUs auto can be slower than false. If the step can't be recorded, training continues without it and the reason is logged (with auto under torchrun, a failure on any GPU means every GPU continues without it)."
        ),
    ] = False
    compile_losses: Annotated[
        bool,
        Meta(
            description="Compile the perceptual (perceptualloss, resnetperceptualloss, convnextperceptualloss), HSLuv, FLIP and Oklab wavelet losses with torch.compile even when use_compile is off. This fuses their elementwise work without making their gradients less accurate: on a SPAN GAN template the perceptual loss goes from 43 to 19 ms and HSLuv from 11 to 3 ms. The first run compiles for about 45 seconds and adds about 70 MB to the compile cache. These losses don't change, so later runs with the same batch and patch size reuse it, even after changing the arch."
        ),
    ] = True
    use_compile: Annotated[
        bool,
        Meta(
            description="Enable torch.compile for the generator model and the losses, which takes time on startup to compile the model, but can speed up training after the model is compiled. However, compilation must be redone when starting training each time, as the compiled model is not saved, so for models that take too long to compile it may not worth it."
        ),
    ] = False
    compile_mode: Annotated[
        Literal[
            "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"
        ],
        Meta(
            description="Mode to use with torch.compile. See https://docs.pytorch.org/docs/stable/generated/torch.compile.html for more info."
        ),
    ] = "max-autotune-no-cudagraphs"
    detect_anomaly: Annotated[
        bool,
        Meta(
            description="Whether or not to enable anomaly detection, which can be useful for debugging NaNs that occur during training. Has a significant performance hit and should be disabled when not debugging."
        ),
    ] = False

    high_order_degradation: Annotated[
        bool,
        Meta(
            description="Whether or not to enable OTF (on the fly) degradations, which generates LRs on the fly."
        ),
    ] = False
    high_order_degradations_debug: Annotated[
        bool,
        Meta(
            description="Whether or not to enable debugging for OTF, which saves the OTF generated LR images so they can be inspected to view the effect of different OTF settings."
        ),
    ] = False
    high_order_degradations_debug_limit: Annotated[
        int,
        Meta(
            description="The maximum number of OTF images to save when debugging is enabled."
        ),
    ] = 100
    dataroot_lq_prob: Annotated[
        float,
        Meta(description="Probability of using paired LR data instead of OTF LR data."),
    ] = 0

    lq_usm: Annotated[
        bool, Meta(description="Whether to enable unsharp mask on the LQ image.")
    ] = False
    lq_usm_radius_range: Annotated[
        tuple[int, int],
        Meta(
            description="For the unsharp mask of the LQ image, use a radius randomly selected from this range."
        ),
    ] = (1, 25)

    blur_prob: Annotated[
        float,
        Meta(
            description="Probability of applying the first blur to the LQ, between 0 and 1."
        ),
    ] = 0
    thicklines_prob: Annotated[
        float,
        Meta(
            description="Probability of applying custom ThickLines filter to the LQ, between 0 and 1."
        ),
    ] = 0
    resize_prob: Annotated[
        list[float],
        Meta(
            description="List of 3 probabilities for the first resize which should add up to 1: the probability of upscaling, the probability of downscaling, and the probability of no resize."
        ),
    ] = field(default_factory=lambda: [0.2, 0.7, 0.1])
    resize_mode_list: Annotated[
        list[Literal["bilinear", "bicubic", "nearest-exact", "lanczos", "area"]],
        Meta(description="List of possible resize modes to use for the first resize."),
    ] = field(
        default_factory=lambda: ["bilinear", "bicubic", "nearest-exact", "lanczos"]
    )
    resize_mode_prob: Annotated[
        list[float],
        Meta(
            description="List of probabilities for the first resize of selecting the corresponding resize mode in `resize_mode_list`."
        ),
    ] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    resize_range: Annotated[
        tuple[float, float],
        Meta(
            description="The resize range for the first resize, in the format `[min_resize, max_resize]`."
        ),
    ] = (0.4, 1.5)
    gaussian_noise_prob: Annotated[
        float,
        Meta(
            description="The probability of applying the first gaussian noise to the LQ, between 0 and 1."
        ),
    ] = 0
    noise_range: tuple[float, float] = (0, 0)
    poisson_scale_range: tuple[float, float] = (0, 0)
    gray_noise_prob: float = 0
    jpeg_prob: Annotated[
        float,
        Meta(
            description="The probability of applying the first JPEG degradation to the LQ, between 0 and 1."
        ),
    ] = 1
    jpeg_range: Annotated[
        tuple[float, float],
        Meta(
            description="The range of JPEG quality to apply for the first JPEG degradation, in the format `[min_quality, max_quality]`."
        ),
    ] = (75, 95)

    blur_prob2: Annotated[
        float,
        Meta(
            description="Probability of applying the second blur to the LQ, between 0 and 1."
        ),
    ] = 0
    resize_prob2: Annotated[
        list[float],
        Meta(
            description="List of 3 probabilities for the second resize which should add up to 1: the probability of upscaling, the probability of downscaling, and the probability of no resize."
        ),
    ] = field(default_factory=lambda: [0.3, 0.4, 0.3])
    resize_mode_list2: Annotated[
        list[Literal["bilinear", "bicubic", "nearest-exact", "lanczos", "area"]],
        Meta(description="List of possible resize modes to use for the second resize."),
    ] = field(
        default_factory=lambda: ["bilinear", "bicubic", "nearest-exact", "lanczos"]
    )
    resize_mode_prob2: Annotated[
        list[float],
        Meta(
            description="List of probabilities for the second resize of selecting the corresponding resize mode in `resize_mode_list2`."
        ),
    ] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    resize_range2: Annotated[
        tuple[float, float],
        Meta(
            description="The resize range for the second resize, in the format `[min_resize, max_resize]`."
        ),
    ] = (0.6, 1.2)
    gaussian_noise_prob2: Annotated[
        float,
        Meta(
            description="The probability of applying the second gaussian noise to the LQ, between 0 and 1."
        ),
    ] = 0
    noise_range2: tuple[float, float] = (0, 0)
    poisson_scale_range2: tuple[float, float] = (0, 0)
    gray_noise_prob2: float = 0
    jpeg_prob2: Annotated[
        float,
        Meta(
            description="The probability of applying the second JPEG degradation to the LQ, between 0 and 1."
        ),
    ] = 1
    jpeg_range2: Annotated[
        list[float],
        Meta(
            description="The range of JPEG quality to apply for the second JPEG degradation, in the format `[min_quality, max_quality]`."
        ),
    ] = field(default_factory=lambda: [75, 95])

    resize_mode_list3: Annotated[
        list[Literal["bilinear", "bicubic", "nearest-exact", "lanczos", "area"]],
        Meta(description="List of possible resize modes to use for the final resize."),
    ] = field(
        default_factory=lambda: ["bilinear", "bicubic", "nearest-exact", "lanczos"]
    )
    resize_mode_prob3: Annotated[
        list[float],
        Meta(
            description="List of probabilities for the final resize of selecting the corresponding resize mode in `resize_mode_list3`."
        ),
    ] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    queue_size: Annotated[
        int,
        Meta(
            description="Queue size for OTF processing, must be a multiple of `batch_size_per_gpu`."
        ),
    ] = 128
    datasets: dict[str, DatasetOptions] = {}
    train: TrainOptions | None = None
    val: ValOptions | None = None
    logger: LogOptions | None = None
    dist_params: dict[str, Any] | None = field(
        default_factory=lambda: {"backend": "nccl", "port": 29500}
    )
    onnx: OnnxOptions | None = None

    find_unused_parameters: bool = False
    contents: str | None = None


# ReduxOptions fields that the code fills in from the command line (--auto_resume,
# --watch, --start-iter, --launcher) and the run; yaml_load rejects them in a config,
# and the schema leaves them out.
INTERNAL_FIELDS = frozenset(
    {
        "auto_resume",
        "watch",
        "start_iter",
        "launcher",
        "dist",
        "rank",
        "world_size",
        "is_train",
        "root_path",
        "switch_iter_per_epoch",
        "contents",
    }
)
