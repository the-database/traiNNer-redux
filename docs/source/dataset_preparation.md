# Dataset preparation

A super resolution model learns from pairs of images: a high resolution image (HR, called `gt` in configs) and a low resolution version of it (LR, called `lq`). The model learns to turn the LR image into the HR image. This page explains how to lay out such a dataset, make LR images from HR images, cut large images into tiles, and check the result before training.

If you train with on-the-fly degradations (a config made with `--otf`), training makes the LR images itself and you only need HR images. See "HR-only datasets" below.

## Running the scripts

The scripts are in `scripts/data_preparation/`. Run them from the `traiNNer-redux` folder with the virtual environment active:

- Linux: `source venv/bin/activate`
- Windows (PowerShell or cmd): `venv\Scripts\activate`

The commands on this page are the same on Linux and Windows. Forward slashes work in paths on both, and every command fits on one line, so it works in any shell. Each script lists all of its options with `--help`, for example `python scripts/data_preparation/make_lr.py --help`.

The scripts read and write images in several processes at once. `--workers N` sets how many; the default is the number of CPU cores the process may use, at most 61 on Windows.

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

In the training config, point `dataroot_gt` at the HR folder and `dataroot_lq` at the LR folder. Both also take a list of folders; the first HR folder pairs with the first LR folder, and so on.

## How HR and LR files are paired

Training lists every file below each folder, including subfolders, and pairs them by their path without the extension:

- `hr/city/0003.png` pairs with `lr/city/0003.png`, and also with `lr/city/0003.jpg`, since the extension is ignored. HR and LR files don't need the same format.
- Letter case counts: `hr/A.png` doesn't pair with `lr/a.png`, on Windows too.
- With the default `filename_tmpl: "{}"`, every HR file needs an LR file and every LR file needs an HR file. Training stops with an error listing the first few files without a partner.
- With a template, such as `filename_tmpl: "{}x4"` for DIV2K, where the LR file of `0001.png` is `0001x4.png`, each HR file looks for the LR file the template names. The template applies to the file name, not the subfolder. HR files without a match are skipped with one warning (training stops if none match), and LR files that no HR file names aren't used.
- Sidecar files are left out on both sides: `Thumbs.db`, `desktop.ini`, files named `license`, `readme` or `copying`, and files ending in `.txt`, `.md`, `.json`, `.csv`, `.yml`, `.yaml`, `.xml`, `.ini`, `.db` or `.log`.
- When two files in one folder share a name apart from the extension, such as `0001.png` and `0001.jpg`, only one is used: an image wins over a non-image, and otherwise the name that sorts last (`0001.png`). Rename or remove the other one.
- A file whose name starts with a dot, such as `.DS_Store` from macOS or `._0001.png`, makes training stop at startup with `NotADirectoryError`: the folder scan tries to open it as a folder. Delete these files. `check_dataset.py` lists them.

## Supported image formats

Training reads images with libvips, by their content rather than their extension. PNG, JPEG, WebP, TIFF and libvips' own `.v` files work everywhere; formats such as AVIF, JPEG XL and BMP depend on the libvips build. Images are converted to RGB as they are read:

- 8-bit and 16-bit images both work.
- Grayscale images are converted to RGB.
- The alpha channel of an image is dropped. Transparent areas become whatever color is stored under them, which is often black.
- Images with an embedded ICC color profile are converted to sRGB.

Use lossless formats (PNG, or `.v`, see below) for HR images. JPEG artifacts in HR images teach the model to make JPEG artifacts.

## Making LR images

`make_lr.py` downscales every image in a folder:

```bash
python scripts/data_preparation/make_lr.py --input datasets/train/mydata/hr --output datasets/train/mydata/lr --scale 4
```

The output keeps the subfolders and file names, so the two folders pair. Images are read the way training reads them, and the LR images keep the channels and bit depth of the HR images. Each LR image is `width // scale` by `height // scale`. When an HR image's size isn't a multiple of the scale, the LR image is still made, but training rejects that pair; the summary lists those images so you can crop them.

The default filter, `catrom`, is a bicubic (Catmull-Rom) filter that averages over all HR pixels. `--filter` also takes `mitchell` (softer), `lanczos` (sharper), `linear`, `box` (the average of each block of `scale` x `scale` pixels) and `nearest`.

Two options add degradations after the downscale, so the model also learns to remove them:

- `--chroma-subsample`: 4:2:0 chroma subsampling, which halves the color resolution the way video and most JPEGs do.
- `--jpeg-quality Q`: JPEG compression at quality Q (1-100). LR files keep their format, so a `.png` LR file stores the compressed pixels without further loss.

```bash
python scripts/data_preparation/make_lr.py --input datasets/train/mydata/hr --output datasets/train/mydata/lr_degraded --scale 4 --chroma-subsample --jpeg-quality 80
```

Each LR image is saved in the format of its HR image: `.jpg` files at quality 95 (or `--jpeg-quality`), `.webp` files losslessly. Add `--png` to save every LR image as PNG instead. Existing LR images are skipped, so an interrupted run resumes where it stopped; `--overwrite` makes them again, and `--dry-run` only lists what would be written.

The two older scripts this replaces map to it as follows:

| Old script | Command now |
|---|---|
| `create_lrs_bicubic_downscale.py` | `make_lr.py --input HR --output LR --scale N` |
| `create_lrs_bicubic_chroma_subsample_downscale.py` | `make_lr.py --input HR --output LR --scale N --chroma-subsample` |

## Checking a dataset

`check_dataset.py` finds the problems that would stop training, or make it train on something other than you meant, before you start:

```bash
python scripts/data_preparation/check_dataset.py --hr datasets/train/mydata/hr --lr datasets/train/mydata/lr --scale 4 --lq-size 64
```

It lists and pairs the folders with the rules above and decodes every image completely, so a truncated download is found too. It reports, grouped by kind with the first 10 files of each (`--verbose` lists all, `--report FILE` writes the full list to a file):

- HR files without an LR file, and LR files without an HR file. With `--filename-tmpl`, the same template rule as training.
- Files with the same name apart from the extension, and names that differ only in letter case. Windows and macOS keep only one of such a pair when you copy the folder there.
- Hidden files and broken links, which stop the trainer's folder scan.
- Files that can't be read as images.
- Pairs where the HR image isn't exactly `scale` times the LR image.
- LR images smaller than the training patch (`--lq-size` in LR pixels, or `--gt-size` in HR pixels, the same as `lq_size` and `gt_size` in a config).
- Pairs where one image is grayscale and the other is color.

As notes, which don't count as problems, it also lists images with an alpha channel and grayscale images.

It exits with status 0 when it found no problems, 1 when it found some, and 2 when the command line or config can't be used, so you can use it in a script.

To check the training dataset of a config, with the config's folders, `scale`, `filename_tmpl` and `lq_size` or `gt_size`:

```bash
python scripts/data_preparation/check_dataset.py -opt options/train/SPAN/4x_mydata.yml
```

It reads the `datasets: train:` section of paired image datasets and of HR-only image datasets. It doesn't read zip archives (check the folders before you zip them), `meta_info` files or lmdb datasets. A manifest is checked with `--manifest FILE.tsv --scale N`, or through `-opt`.

## Cutting large images into tiles

Training crops a small patch from each image it loads, for example 256x256 HR pixels, but it decodes the whole image to do it. With large images, such as 2040x1356 photos, most of the time goes into decoding pixels that are thrown away, and the GPU waits for data. Cutting the images into tiles once makes every load small. Tiles of 512x512 HR pixels, two to four times the training patch, keep enough room for random crops. A tile must be at least the HR patch size.

`tile_dataset.py` cuts a folder into tiles. For a paired dataset, give the LR folder as well, so HR and LR are cut at matching positions:

```bash
python scripts/data_preparation/tile_dataset.py --input datasets/train/mydata/hr --output datasets/train/mydata/hr_tiles --lr datasets/train/mydata/lr --lr-output datasets/train/mydata/lr_tiles --scale 4 --size 256
```

- `--size` and `--step` are in HR pixels; LR tiles are `size / scale` pixels, so both must be multiples of the scale. By default `--step` equals `--size`, so tiles don't overlap; a smaller step makes overlapping tiles.
- At the right and bottom edges, a leftover strip narrower than a tile gets one more tile, placed flush with the edge and overlapping its neighbor, so the whole image is used. `--min-size N` drops leftover strips narrower than N pixels instead.
- Images smaller than one tile are skipped and listed.
- Tiles are named `0001_s001.png`, `0001_s002.png`, and so on, row by row, in the same subfolder as their image. LR tiles get their HR image's name, so even when the input LR files need `--filename-tmpl {}x4`, the tile folders pair with the default `filename_tmpl`.
- Tiles are always PNG, which is lossless, and keep the channels and bit depth. A JPEG input isn't compressed a second time.
- `--skip-flat T` drops tiles whose brightness barely varies, such as empty sky: tiles where the standard deviation of luma (0.299 R + 0.587 G + 0.114 B) is below T, in 8-bit levels from 0 to 255. Try a value around 2 and look at what is dropped. In paired mode the HR tile decides, and its LR tile is dropped with it. It's off by default.

Existing tiles are skipped unless you pass `--overwrite`, and `--dry-run` counts the tiles without writing them. Then point `dataroot_gt` and `dataroot_lq` at the tile folders.

## Zip archives, `.v` files and manifests

These change how training reads a dataset that is already prepared:

- **Zip archives.** `dataroot_gt` and `dataroot_lq` can point at uncompressed zip files (Store, compression level 0) instead of folders, which keeps a dataset of millions of small files in two files. Compressed zips are rejected. When the files in the archive sit in a folder named after their role, such as `hr_tiles/` and `lr_tiles/`, training strips that folder before pairing. With 7-Zip (`7z`, which on Windows is in the 7-Zip install folder), run this in the folder that holds `hr_tiles`, and the same for the LR folder:

  ```bash
  7z a -tzip -mx0 hr.zip hr_tiles
  ```

- **libvips `.v` files** load much faster than PNG, at the cost of disk space. Convert the HR and LR folders separately; see [Training guidelines](training_guidelines.md) for the measurements and trade-offs:

  ```bash
  python scripts/data_preparation/convert_to_vips.py datasets/train/mydata/hr_tiles datasets/train/mydata/hr_tiles_v
  ```

  `.v` files can't be read from inside a zip.

- **Manifests** list each training pair once with a repeat count, to give some kinds of images a larger share of each epoch. `scripts/data_preparation/symlinks_to_manifest.py` converts folders of symlinks into a manifest. The format and options are described in [Training guidelines](training_guidelines.md), under "Weighting categories with a manifest".

## `meta_info` files

A dataset can list its images in a text file with `meta_info: path/to/file.txt` instead of scanning the folders. Each line names one image; only the text before the first space is used, so a line such as `0001.png (512,512,3)` reads as `0001.png`.

- For a paired image dataset, the name is the HR file's path below `dataroot_gt`. The LR file is `filename_tmpl` applied to the HR file name without its folder, with the HR file's extension, directly in `dataroot_lq`: the line `city/0003.png` reads `dataroot_gt/city/0003.png` and `dataroot_lq/0003.png`. File names aren't checked when the list is read, so a wrong name fails when training loads it.
- For an HR-only dataset, each name is read below every `dataroot_gt` folder.

`scripts/data_preparation/generate_meta_info_multidirectory_lr.py` writes lines of the form `lr_path, hr_path`, which the current paired loader doesn't read as two paths, so don't use its output with `meta_info`. Scanning folders needs no list, so most datasets don't need `meta_info` at all.

## HR-only datasets

Configs made with `--otf` (on-the-fly degradations, `high_order_degradation: true`) and the `SingleGtDataset` type read only HR images and make the LR images during training. Set `dataroot_gt` and leave out `dataroot_lq`.

These datasets read every file in the folder, without leaving out sidecar files, so remove text files and other non-images from the HR folders. Images smaller than the HR patch (`gt_size`, or `lq_size` times the scale) are padded with black to fit, so part of each crop is black. The on-the-fly dataset pads images up to the patch size plus 32 pixels, so leave some margin there. Check such a dataset with only `--hr`:

```bash
python scripts/data_preparation/check_dataset.py --hr datasets/train/mydata/hr --gt-size 256
```

## Validation datasets

Validation datasets use the same pairing rules, but aren't cropped: the whole LR image goes through the model. If an HR image is a few pixels larger than `scale` times its LR image, validation crops the HR image to fit, so validation sets made with `make_lr.py` from HR images that aren't a multiple of the scale still work there.
