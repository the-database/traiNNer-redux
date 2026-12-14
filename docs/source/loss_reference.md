# Loss reference
This page lists all available parameters for each loss function in traiNNer-redux. While the default configs use recommended default values and shouldn't need to be modified by most users, advanced users may wish to inspect or modify loss function params to suit their specific use case.
## adistsloss


```yaml
type: adistsloss
window_size: 21
resize_input: false
loss_weight: 1.0
```
## aesoploss


```yaml
type: aesoploss
criterion: charbonnier
loss_weight: 1.0
```
## averageloss


```yaml
type: averageloss
criterion: l1
loss_weight: 1.0
```
## bcewithlogitsdiceloss


```yaml
type: bcewithlogitsdiceloss
weight_bce: 1.0
weight_dice: 1.0
eps: 1e-06
loss_weight: 1.0
```
## bicubicloss


```yaml
type: bicubicloss
criterion: l1
loss_weight: 1.0
```
## cameratemporalloss


```yaml
type: cameratemporalloss
border: 8
eps: 1e-06
max_lag: 1
loss_weight: 1.0
```
## charbonnierloss


```yaml
type: charbonnierloss
reduction: mean
eps: 1e-12
loss_weight: 1.0
```
## colorloss


```yaml
type: colorloss
criterion: l1
loss_weight: 1.0
```
## contextualloss


```yaml
type: contextualloss
layer_weights: ~
crop_quarter: false
max_1d_size: 100
distance_type: cosine
b: 1.0
band_width: 0.5
use_vgg: true
net: vgg19
calc_type: regular
z_norm: false
loss_weight: 1.0
```
## convnextperceptualloss


```yaml
type: convnextperceptualloss
backbone: convnext_tiny
layer_weights: ~
dense_stem: true
dists_weight: 1.0
cosine_weight: 1.0
feature_weight: 0.0
wavelet_weight: 2.0
verbose_logging: false
loss_weight: 1.0
```
## cosimloss


```yaml
type: cosimloss
cosim_lambda: 5
loss_weight: 1.0
```
## distsloss


```yaml
type: distsloss
as_loss: true
load_weights: true
use_input_norm: true
clip_min: 0
loss_weight: 1.0
```
## fdlloss


```yaml
type: fdlloss
backbone: convnext_tiny
layer_weights: ~
num_proj: 256
patch_size: 1
phase_weight: 1.0
spatial_weight: 0.0
seed: 42
verbose_logging: false
loss_weight: 1.0
```
## ffloss


```yaml
type: ffloss
alpha: 1.0
patch_factor: 1
ave_spectrum: true
log_matrix: false
batch_matrix: false
loss_weight: 1.0
```
## fftloss


```yaml
type: fftloss
reduction: mean
loss_weight: 1.0
```
## fliploss


```yaml
type: fliploss
pixels_per_degree: 67.02064327658226
loss_weight: 1.0
```
## ganloss


```yaml
type: ganloss
gan_type: vanilla
real_label_val: 1.0
fake_label_val: 0.0
drift_weight: 0.001
r1_weight: ~
r2_weight: ~
reg_interval: 16
loss_weight: 1.0
```
## gradientvarianceloss


```yaml
type: gradientvarianceloss
patch_size: 16
criterion: charbonnier
loss_weight: 1.0
```
## hsluvloss


```yaml
type: hsluvloss
hue_weight: 0.3333333333333333
saturation_weight: 0.3333333333333333
lightness_weight: 0.3333333333333333
criterion: l1
downscale_factor: 1
blur_strength: 0
loss_weight: 1.0
```
## l1loss


```yaml
type: l1loss
reduction: mean
loss_weight: 1.0
```
## ldlloss


```yaml
type: ldlloss
criterion: l1
loss_weight: 1.0
```
## linedistillerloss


```yaml
type: linedistillerloss
criterion: l1
debug: false
loss_weight: 1.0
```
## lumaloss


```yaml
type: lumaloss
criterion: l1
loss_weight: 1.0
```
## mseloss


```yaml
type: mseloss
reduction: mean
loss_weight: 1.0
```
## mssimloss


```yaml
type: mssimloss
channels: 3
downsample: false
test_y_channel: true
is_prod: true
color_space: yiq
include_luminance: false
loss_weight: 1.0
```
## msssiml1loss


```yaml
type: msssiml1loss
gaussian_sigmas: ~
data_range: 1.0
k: [0.01, 0.03]
alpha: 0.1
cuda_dev: 0
loss_weight: 1.0
```
## multiscaleganloss


```yaml
type: multiscaleganloss
gan_type: vanilla
real_label_val: 1.0
fake_label_val: 0.0
drift_weight: 0.001
r1_weight: ~
r2_weight: ~
reg_interval: 16
loss_weight: 1.0
```
## nccloss


```yaml
type: nccloss
loss_weight: 1.0
```
## oklabwaveletloss


```yaml
type: oklabwaveletloss
levels: 3
pixel_weight: 0.5
base_weight: 8.0
detail_weight: 3.5
chroma_weight: 2.0
halo_weight: 0.5
halo_kernel_size: 3
halo_margin: 0.005
eps: 1e-12
verbose_logging: false
loss_weight: 1.0
```
## psnrloss


```yaml
type: psnrloss
reduction: mean
to_y: false
loss_weight: 1.0
```
## perceptualanimeloss


```yaml
type: perceptualanimeloss
layer_weights: ~
criterion: l1
verbose_logging: false
loss_weight: 1.0
```
## perceptualloss


```yaml
type: perceptualloss
layer_weights: ~
w_lambda: 0.01
alpha: ~
criterion: charbonnier
num_proj_fd: 256
phase_weight_fd: 1.0
stride_fd: 1
clip_min: 0
antialiased: false
verbose_logging: false
loss_weight: 1.0
```
## resnetperceptualloss


```yaml
type: resnetperceptualloss
backbone: resnet50
antialiased: true
dense_stem: false
layer_weights: ~
feature_weight: 0.0
dists_weight: 1.0
structure_blur: 0
wavelet_weight: 0.0
verbose_logging: false
loss_weight: 1.0
```
## ssimloss


```yaml
type: ssimloss
channels: 3
downsample: false
test_y_channel: true
color_space: yiq
crop_border: 0.0
loss_weight: 1.0
```
## sobeledgeloss


```yaml
type: sobeledgeloss
loss_weight: 1.0
```
## spatiotemporalloss


```yaml
type: spatiotemporalloss
velocity_weight: 1.0
accel_weight: 1.0
fft_weight: 0.25
hf_energy_weight: 0.5
hf_kernel_size: 7
eps: 1e-12
verbose_logging: false
loss_weight: 1.0
```
## structuretextureloss


```yaml
type: structuretextureloss
pixel_weight: 1.0
perceptual_weight: 1.0
layer_weights: ~
structure_k: 10.0
structure_t: 0.1
texture_k: 10.0
texture_t: 0.1
test_y_channel: true
color_space: yiq
include_luminance: false
loss_weight: 1.0
```
