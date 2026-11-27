# FloodNet ViT-UNet trained on 512×512 tiles

23 November 2026

## 1. Scope

`floodnet-segmentation-tiles512.ipynb` trains the paper's hybrid CNN + ViT U-Net on 512×512 tiles cut from the photos at almost their native resolution. The original notebook, `floodnet-segmentation.ipynb`, squashes each whole 4000×3000 photo to 512×512 instead. The goal is to find out whether the extra resolution improves segmentation. The classes expected to gain most are *Vehicle* and *Pool*: at 512×512 a typical vehicle covers about 12×12 pixels, against about 80×80 at full resolution.

This is a new model, trained from the ImageNet-pretrained backbone, as in the original. It is not an evaluation of the paper checkpoint on tiles.

**The architecture is not modified.** Sections 2 to 6 describe what changes around it and why.

| Item | Status |
| --- | --- |
| `floodnet-segmentation-tiles512.ipynb` | New |
| `data/cache_tiles512_4096x3072/` | New tile cache, written by the notebook |
| `models/vit_unet_tiles512_4096x3072/` | New output folder of the run |
| `floodnet-segmentation.ipynb` and all other notebooks | Unchanged |
| `pyproject.toml`, `uv.lock` | Unchanged (the new notebook does not rewrite them) |

## 2. Architecture: unchanged

The model cells (`AttentionGate`, `ASPP`, `TransformerBlock`, `DecoderBlock`, `HybridEncoder`, `ViT_UNet`) are copied verbatim from the original notebook. The input is still 512×512, so the network, its parameter count, its memory use per batch and its checkpoint format are identical. A checkpoint of either notebook loads into the other.

The loss (`AdvancedLoss`: Dice + Lovász-Softmax on the main output, CE + Dice on the two auxiliary outputs), the optimiser (AdamW, lr 3e-5, weight decay 1e-4), the scheduler (`CosineAnnealingWarmRestarts`, T₀ = 10, T_mult = 2, stepped per epoch), AMP, gradient clipping, batch size 4, the augmentation pipelines, TTA and `SegMetrics` are also unchanged. `SegMetrics` has English variable names, nothing else.

The decoder/skip misalignment described in `docs/vit_unet_variable_input_size.md` is part of this code too (it behaves as `ALIGN_SKIPS = False`). Results of this notebook are therefore comparable with the paper model in that respect.

## 3. Data: from photo to tiles

### 3.1 Choosing the geometry

FloodNet has two photo sizes: 4000×3000 (4:3) and 4592×3072 (about 3:2). Neither splits exactly into 512×512 tiles. Three options were compared, all without overlapping tiles:

| Option | Tiles per photo | Pixels lost | Notes |
| --- | --- | --- | --- |
| A. Grid with the photo's centre as a tile corner, whole tiles only | 24 (4000×3000), 48 (4592×3072) | 47.6 % and 10.8 %; 41.0 % of all pixels | Trains and evaluates only the centre of most photos |
| B. Centred grid with as many whole tiles as fit | 35 and 48 | 23.5 % and 10.8 %; 21.3 % of all pixels | Minimum loss possible without resampling or padding |
| C. Scale ×1.024 (4000×3000 → 4096×3072, aspect ratio kept) | 48 | 0 for the 4:3 photos | Chosen |

Option C was chosen. For the 4592×3072 photos, the decision was to crop them to 4096×3072, which gives one base size for the whole dataset.

### 3.2 The base image

Every photo becomes a 4096×3072 base image with one rule. The photo is scaled by the same factor on both axes, just enough to cover 4096×3072, and the excess is cropped symmetrically:

| Original | Images used | Scale | Crop | Pixels of the original lost |
| --- | ---: | --- | --- | ---: |
| 4000×3000 | 1,895 | 1.024 | none | 0 |
| 4592×3072 | 352 | 1.0 (no resampling) | 248 px left and right | 10.8 % of those photos, 1.9 % of all pixels |

The base image splits into 8×6 = 48 tiles. The centre of the base image is the corner shared by the four central tiles, and the tiles do not overlap.

The image is enlarged with `INTER_CUBIC`. The mask is enlarged with `INTER_NEAREST`, because a smoothing interpolation would create class indices that do not exist. A ×1.024 enlargement duplicates about one row and one column in 42; it is smaller than the scale augmentation already used in training (×0.9 to ×1.1).

| Partition | Images | Tiles |
| --- | ---: | ---: |
| train | 1,387 | 66,576 |
| val | 434 | 20,832 |
| test | 426 | 20,448 |

### 3.3 Tile cache

Decoding a 12-megapixel JPEG for each tile would make the CPU the bottleneck, so the tiles are written once as lossless PNG to `data/cache_tiles512_4096x3072/`:

- `image/<stem>_r<row>_c<col>.png` and `mask/<stem>_r<row>_c<col>.png`.
- `images.csv`: one row per photo, with its partition, mask source (official or revised), the classes of the original mask, its size, the scale and crop applied, and the region of the original photo covered by the base image.
- `tiles.csv`: one row per tile, with its position and the pixel count of each class (`px_0` to `px_9`). The EDA, the oversampling and the class weights read this table instead of opening 66,576 masks.

The cache takes about 40 GB and roughly one hour to build, with six threads. The two index files are written last, so their presence means the cache is complete. An interrupted build reuses the tiles already written, and each tile is written to a temporary file and renamed, so a cut-off run never leaves a half-written PNG.

### 3.4 Masks and split: unchanged

The mask policy and the split are the same as in the original:

- The revised Kaggle mask replaces the official one when it exists.
- Single-class official masks are excluded. The decision is taken on the whole original mask, so the split is again 1,387 / 434 / 426 images.
- Tiles with a single class are kept. A tile that is all grass is a correct annotation; the exclusion applies to failed annotations of whole photos.

## 4. Training

### 4.1 What changes

| Item | Original | Tiles notebook | Reason |
| --- | --- | --- | --- |
| Training sample | Whole photo squashed to 512×512 | 512×512 tile | The point of the experiment |
| Oversampling | `target_ratio = 0.5` counting **images** per class; list of ~3,500 entries | Same function and ratio counting **tiles** per class; list of ~245,000 entries | Same rule, new unit |
| Epoch | One pass over the list: ~3,500 samples, 875 iterations | **3,500 entries drawn at random** from the list (no repeats within an epoch, a new draw each epoch): 875 iterations | A full pass would take ~45 h for 30 epochs |
| Epochs and scheduler | 30, cosine with restarts | Identical | Same number of optimisation steps (~105,000 samples) and the same learning-rate curve |
| Class weights | `1/log(1.02 + n)`, n = training images with the class | Same formula, n = training tiles with the class | Same rule, new unit. The logarithm keeps the ratios between weights almost unchanged |
| Validation each epoch | 434 photos with TTA | Fixed 25 % of the validation photos (108 photos, 5,184 tiles), drawn with a seed, without TTA | All 20,832 tiles with TTA would add ~40 min per epoch |
| Checkpoints | Best val Dice, best val mIoU, best val loss | Same, on the validation subset | |
| Random draws | Unseeded | Oversampling, validation subset and epoch sampler use `SEED = 42` | Reproducible data selection. Augmentation and weight init are left as in the original |
| Initial best Dice/IoU | 0.0 | −∞ | The first epoch always saves both checkpoints, even in the degenerate case of a validation IoU of exactly 0 |

`val_loss_fn` still receives softmax probabilities, as in the original, where it received the TTA-averaged probabilities. Without TTA, `predict()` returns the softmax of a single pass.

### 4.2 Consequences of the training budget

With 30 epochs of 3,500 samples drawn from ~245,000 entries, the model sees about a third of the training tiles as originals, plus repeated copies of the tiles that contain rare classes. Repeated copies, which get the strong augmentation, are about 73 % of the samples, against about 60 % in the original.

`TILES_PER_EPOCH` controls this. A value of 7,000 doubles the data seen and the training time, while the scheduler stays the same (it counts epochs).

Estimated time on the RTX 4060 Laptop:

| Step | Time |
| --- | --- |
| Tile cache (once) | ~1 h |
| Training, 30 epochs (~4 min train + ~4 min validation each) | 3.5 to 4.5 h |
| Test with TTA (81,792 forward passes) | 1 to 1.2 h |

The history stores the minutes of each epoch; check the first one before leaving the run unattended.

## 5. Evaluation

### 5.1 Three levels from one pass

The checkpoint with the best validation mIoU is evaluated on the full test set (426 photos, 20,448 tiles) with TTA. The evaluation goes photo by photo, and from the same predicted probabilities it computes three kinds of confusion matrix:

1. **Per tile**: each tile against its mask.
2. **Per image at 4096×3072**: the sum of the 48 tile matrices of the photo. Tiles do not overlap, so this sum is exactly the matrix of the stitched prediction against the stitched mask. The notebook checks this equality for every image.
3. **Per image at original resolution**: the stitched probabilities are resized (bilinear) to the region of the original photo that the base image covers, the class is taken with `argmax`, and the result is compared with the original mask, untouched. For a 4000×3000 photo that region is the whole photo. For a 4592×3072 photo it is the central 4096×3072, with no resampling; the cropped strips are not evaluated.

All matrices are saved in `_test_confusions.npz`. If that file exists, the notebook loads it instead of predicting again, so the metrics can be recomputed in seconds.

Each photo needs about 2 GB of GPU memory on top of the model. If the evaluation runs out of memory right after training, restart the kernel and run the notebook with `TRAIN = False`: the evaluation then runs without the optimizer state.

### 5.2 Metrics

The metrics are IoU, Dice and pixel accuracy, with the `SegMetrics` conventions: a class with no pixels in either the reference or the prediction gives `NaN` and is left out of the mean. mIoU and Dice are also given without *Background*.

Each level has two aggregations:

- **Global**: one confusion matrix for the whole test set. This is the usual figure and the one reported by the original notebook. The global figures of the tile level and of the 4096×3072 image level are identical by construction, and the notebook checks it.
- **Per item**: the metric of each tile or photo, then its mean, median and standard deviation. A per-class value is the mean over the items in which the class appears in the reference or the prediction.

The test confusion matrix (row-normalised) is plotted at original resolution. Both matrices, tile level and original resolution, are saved as pixel counts.

### 5.3 Evaluations of the original that are not repeated

| Original | Tiles notebook | Reason |
| --- | --- | --- |
| Test with the weights of the last epoch | Not done | About one more hour with TTA. The reported result is the best-IoU checkpoint, as in the original |
| Validation confusion matrix | Replaced by the test confusion matrix | Requested; it comes from the same pass as the metrics, at no extra cost |
| Section 6.5: crossing with `floodnet_resultados.xlsx` | Removed | It writes a sheet into the results workbook, which this notebook must not modify |

## 6. Outputs and the no-overwrite rule

Everything a run produces goes to `models/<EXPERIMENT>/`, and every file name starts with `<EXPERIMENT>_`. `EXPERIMENT` is `vit_unet_tiles512_4096x3072`, plus `_<RUN_TAG>` when `RUN_TAG` is set.

| File | Written by |
| --- | --- |
| `_best_iou.pth`, `_best_dice.pth`, `_best_loss.pth` | Training |
| `_history.csv` (losses, metrics, per-class IoU and Dice, learning rate and minutes per epoch) | Training |
| `_val_subset_images.csv` | Training |
| `_training_curves.png` | Section 6.1 |
| `_test_confusions.npz` | Section 6.4 |
| `_test_summary.csv`, `_test_per_class.csv`, `_test_per_tile.csv`, `_test_per_image.csv` | Section 6.8 |
| `_test_confusion_tiles.csv`, `_test_confusion_original_res.csv`, `_test_confusion_original_res.png` | Sections 6.7 and 6.8 |
| `_test_per_class.png`, `_test_miou_distribution.png`, `_test_examples.png` | Sections 6.5, 6.6 and 6.9 |

The rules that prevent overwriting:

- Training refuses to start if any of its files already exists in the run folder. To train again, set a new `RUN_TAG`; to evaluate an existing run, set `TRAIN = False`.
- Results and figures are written only if the file does not exist yet; otherwise the notebook says so and leaves the file alone.
- The tile cache is shared by any run with the same geometry. Existing tiles are reused, never rewritten.

## 7. Other differences with the original notebook

- **Section 0** runs `uv sync --locked` instead of rewriting `pyproject.toml`. The original rewrites that file, which would overwrite the current version in the repository.
- **Code in English**: identifiers, comments and messages. The original mixes Spanish and English.
- **File reading** uses `imread_unicode` everywhere, which is safe with non-ASCII paths on Windows.
- **Section 1.3** shows the tile grid over one photo of each size.

Two quirks of the original are kept on purpose, so that the only difference between the two runs is the tiling:

- `A.Affine` fills the corners it uncovers with 0 in the mask, which is *Background*.
- `val_loss_fn` passes probabilities, not logits, to `CrossEntropyLoss`. It only affects the value of the validation loss used for early stopping and for `_best_loss.pth`.

## 8. Verification

The notebook was run end to end on CPU on a sample of 10 photos: train, validation and test, both photo sizes, one revised mask and three single-class official masks. The backbone had random weights (no network access), with 2 epochs of 8 tiles and batch size 1. The run checked:

- The tiles are exact crops of the base image: crop only for 4592×3072 photos, cubic ×1.024 for 4000×3000, nearest-neighbour for masks. The revised mask replaces the official one.
- The three single-class official masks are excluded and get no tiles.
- `stitch()` rebuilds the 4096×3072 base image from its 48 tiles exactly.
- For every test photo, the sum of its tile matrices equals the matrix of the stitched prediction.
- The global metrics of the tile level and the 4096×3072 image level match, and `metrics_from_conf` gives the same IoU, Dice and accuracy as `SegMetrics`, globally and per item.
- The path back to original resolution loses almost nothing: perfect tile predictions, stitched and resized to 4000×3000, reproduce the original mask with 99.986 % pixel accuracy (the 0.014 % are class boundaries); for the cropped 4592×3072 photos the match is exact.
- The pixel counts are right: 12,000,000 per 4000×3000 photo at original resolution and 12,582,912 per base image.
- A second run with `TRAIN = True` stops without touching the existing files. A run with `TRAIN = False` reuses the saved confusion matrices and does not overwrite any result.

The CPU sample checks the mechanics only. Training times and VRAM must be confirmed with the first epoch on the GPU.
