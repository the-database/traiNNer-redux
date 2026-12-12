# Dataset preparation

A super resolution model learns from pairs of images: a high resolution image (HR, called `gt` in configs) and a low resolution version of it (LR, called `lq`). The model learns to turn the LR image into the HR image. This page explains how to lay out such a dataset so training reads it as you meant.

If you train with on-the-fly degradations (a config made with `--otf`), training makes the LR images itself and you only need HR images. See "HR-only datasets" below.

## Folder layout

Keep the HR and LR images in two folders, with the same file names:

```text
datasets/train/mydata/
├── hr/
│   ├── 0001.png
│   ├── 0002.png
│   └── city/
│       └── 0003.png
└── lr/
    ├── 0001.png
    ├── 0002.png
    └── city/
        └── 0003.png
```

Each HR image must be exactly `scale` times as wide and as high as its LR image: for a 4x model, a 512x512 HR image pairs with a 128x128 LR image. Subfolders are allowed, as long as both sides use the same ones.

If you only have HR images, make the LR folder from them:

```shell
python scripts/data_preparation/make_lr.py --input datasets/train/mydata/hr --output datasets/train/mydata/lr --scale 4
```

It reads `.v` files too and saves the LR images as PNG. The HR sizes must be multiples of the scale: for other sizes the LR image is rounded down and training rejects the pair, so `make_lr.py` warns about such images at the end.

If the images are much larger than the training crop, cut them into tiles so they load faster. With `--lr` and `--lr-output`, HR and LR are cut at matching positions and the tile folders still pair:

```shell
python scripts/data_preparation/tile_dataset.py --input datasets/train/mydata/hr --output datasets/train/mydata/hr_tiles --lr datasets/train/mydata/lr --lr-output datasets/train/mydata/lr_tiles --scale 4 --size 512
```

In the training config, point `dataroot_gt` at the HR folder and `dataroot_lq` at the LR folder. Both also take a list of folders; the first HR folder pairs with the first LR folder, and so on.

## How HR and LR files are paired

Training lists every file below each folder, including subfolders, and pairs them by their path without the extension:

- `hr/city/0003.png` pairs with `lr/city/0003.png`, and also with `lr/city/0003.jpg`, since the extension is ignored. HR and LR files don't need the same format.
- Letter case counts: `hr/A.png` doesn't pair with `lr/a.png`, on Windows too.
- With the default `filename_tmpl: "{}"`, every HR file needs an LR file and every LR file needs an HR file. Training stops with an error listing the first few files without a partner.
- With a template, such as `filename_tmpl: "{}x4"` for DIV2K, where the LR file of `0001.png` is `0001x4.png`, each HR file looks for the LR file the template names. The template applies to the file name, not the subfolder. HR files without a match are skipped with one warning (training stops if none match), and LR files that no HR file names aren't used.
- Files and folders whose name starts with a dot, such as `.DS_Store`, macOS `._0001.png` files and `.thumbs/`, are skipped, in folders and zip archives alike. The scripts in `scripts/data_preparation` skip them too.
- Sidecar files are left out on both sides: `Thumbs.db`, `desktop.ini`, files named `license`, `readme` or `copying`, and files ending in `.txt`, `.md`, `.json`, `.csv`, `.yml`, `.yaml`, `.xml`, `.ini`, `.db` or `.log`.
- Two images in one folder that share a name apart from the extension, such as `0001.png` and `0001.jpg`, clash: training warns and pairs only one of them, so rename or remove the other.

## Supported image formats

Training reads images with libvips, by their content rather than their extension. PNG, JPEG, WebP, TIFF and libvips' own `.v` files work everywhere; formats such as AVIF, JPEG XL and BMP depend on the libvips build. Images are converted to RGB as they are read:

- 8-bit and 16-bit images both work.
- Grayscale images are converted to RGB.
- The alpha channel of an image is dropped. Transparent areas become whatever color is stored under them, which is often black.
- Images with an embedded ICC color profile are converted to sRGB.

Use lossless formats (PNG, or `.v`, see below) for HR images. JPEG artifacts in HR images teach the model to make JPEG artifacts.

## Zip archives, `.v` files and manifests

For large datasets, `dataroot_gt` and `dataroot_lq` can also point at uncompressed zip archives (see the [config reference](config_reference.md)), and libvips `.v` files and manifests make loading faster or give some images a larger share of each epoch; see [Training guidelines](training_guidelines.md).

## LMDB

An LMDB packs a folder of images into one database file, which can help on file systems that are slow with many small files. Install the `lmdb` package with `pip install -e .[lmdb]`, then pack the HR and LR folders:

```shell
python scripts/data_preparation/create_lmdb.py --input datasets/train/mydata/hr --output datasets/train/mydata/hr.lmdb
python scripts/data_preparation/create_lmdb.py --input datasets/train/mydata/lr --output datasets/train/mydata/lr.lmdb
```

The image files are stored unchanged. Each image's key is its path below the folder without the extension, such as `city/0003`, so subfolders are kept and HR and LR pair by key, the way folders pair. Names can be in any language: keys are stored as UTF-8. `filename_tmpl` doesn't apply: both LMDBs need the same keys. `.v` files can't be packed; pack the original images instead.

Point `dataroot_gt` and `dataroot_lq` at the `.lmdb` folders and set the dataset's `io_backend`:

```yaml
dataroot_gt: [datasets/train/mydata/hr.lmdb]
dataroot_lq: [datasets/train/mydata/lr.lmdb]
io_backend:
  type: lmdb
```

## `meta_info` files

A dataset can list its images in a text file with the `meta_info` option instead of scanning its folders, but scanning folders needs no list, so most datasets don't need it.

## HR-only datasets

Configs made with `--otf` (on-the-fly degradations, `high_order_degradation: true`) and the `SingleGtDataset` type read only HR images and make the LR images during training. Set `dataroot_gt` and leave out `dataroot_lq`.

Images smaller than the HR patch (`gt_size`, or `lq_size` times the scale) are padded with black to fit, so part of each crop is black. The on-the-fly dataset crops the patch size plus 32 pixels before it degrades the crop, and pads images smaller than that, so its HR images should be at least the patch size plus 32 pixels in width and height.

## Validation datasets

Validation datasets use the same pairing rules, but aren't cropped: the whole LR image goes through the model. If an HR image is a few pixels larger than `scale` times its LR image, validation crops the HR image to fit, so validation sets whose HR images aren't a multiple of the scale still work there.
