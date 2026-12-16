# AI-Generated Image Detection on CIFAKE

## 1. Summary

Two deep-learning detectors were trained to separate real CIFAR-10 photographs from
Stable-Diffusion-generated images, and then compared:

| | Model 1: ResNet-18 | Model 2: custom CNN |
|---|---|---|
| Design | torchvision ResNet-18, stem adapted to 32×32 | VGG-style CNN designed for 32×32 (3 stages × 2 conv blocks) |
| Initialisation | ImageNet weights, fine-tuned | random, trained from scratch |
| Parameters | 11.2M | 1.15M |
| Test accuracy | **98.6%** | 97.7% |
| Test F1 | **0.986** | 0.977 |
| Test ROC-AUC | **0.999** | 0.997 |

The fine-tuned ResNet-18 is the better detector on clean images. The difference is small but
statistically significant (McNemar p ≈ 10⁻¹⁹). The custom CNN gets within one point of it with
10× fewer parameters, no pretraining and less total training time.

Both models fail in the **same way** under image edits:

| Corruption | Effect on both models | Example (ResNet / CNN) |
|---|---|---|
| JPEG compression | Tolerated down to quality 60 | F1 0.977 / 0.960 at quality 60 |
| Gaussian noise | Small amounts are fine; larger amounts degrade it steadily | F1 0.930 / 0.955 at σ = 8/255 |
| Gaussian blur | Breaks the detector | σ = 0.6 px cuts fake recall to 36% / 31% |

Both detectors rely on fine-scale texture left by the image generator, not on what the image
shows. Two very different networks reach the same weakness, so it comes from the data, not
from either architecture. This sets clear limits on using either detector with images from
other sources (Section 7).

## 2. Team contributions

| Member | Model | Work |
|---|---|---|
| Angel Rivera | Model 1: fine-tuned ResNet-18 | architecture adaptation, fine-tuning, evaluation |
| Arwen Saldana | Model 2: custom CNN | architecture design, training from scratch, evaluation |
| both | — | data pipeline, corruption study, model comparison, report |

## 3. Data

[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
contains 120,000 RGB images, each 32×32 pixels:

| | REAL (CIFAR-10 photographs) | FAKE (Stable Diffusion v1.4) |
|---|---|---|
| train | 50,000 | 50,000 |
| test | 10,000 | 10,000 |

- **Validation split:** 10% of the training split, stratified by class (9k/1k per class). Both
  models use the identical split.
- **Test split:** used only for the final evaluation.
- **Labels:** `REAL = 0` and `FAKE = 1`, so "positive" means AI-generated in every metric below.

**Shortcut check.** Every file in both classes is a JPEG. A detector could, in principle, learn the
file encoding instead of the image content. When the archive was inspected:

- REAL and FAKE files use **identical JPEG quantisation tables** (standard quality ≈ 75).
- They have essentially the same mean file size (955 vs 957 bytes).

So there is no metadata or compression-level shortcut. It also means every training image already
carries quality-75 JPEG artefacts. That is why re-compressing at quality ≥ 75 changes almost
nothing (Section 5).

## 4. Method

### 4.1 Shared pipeline

To make the comparison fair, both models are trained and evaluated with the same code
([src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py)). They share the data split,
input normalisation, augmentation, loss, optimiser type, learning-rate schedule shape,
checkpoint rule and test procedure. Only the architecture, epochs and peak learning rate differ.

### 4.2 Model 1: fine-tuned ResNet-18

A torchvision ResNet-18 (11.2M parameters) initialised with ImageNet weights, with two changes:

1. **Stem adapted to 32×32 input.** The standard ImageNet stem shrinks the input 4× before the
   first residual block. The first convolution keeps its pretrained 7×7 weights, but its stride
   is set to 1 and the max-pool is removed. This keeps the fine pixel-level detail that signals a
   generated image.
2. **New classifier head.** The 1000-way ImageNet classifier is replaced by a single-logit
   output.

### 4.3 Model 2: custom CNN trained from scratch

A VGG-style network designed for this task (1.15M parameters, [src/models.py](src/models.py)):

```
32×32×3 → [conv3×3 64 → conv3×3 64]   → max-pool → 16×16
        → [conv3×3 128 → conv3×3 128] → max-pool → 8×8
        → [conv3×3 256 → conv3×3 256] → max-pool → 4×4×256
        → global average pool → dropout 0.3 → linear → 1 logit
(every conv is followed by BatchNorm and ReLU)
```

Design choices:

- **Two convolutions at full 32×32 resolution before any downsampling.** The network can then
  pick up pixel-level texture, the cue that separates generated images, and not only object shape.
- **Only 3×3 kernels.** Two stacked 3×3 convolutions see a 5×5 window with fewer parameters and an
  extra non-linearity.
- **BatchNorm after every convolution, plus He initialisation.** This makes training from random
  weights stable at a fairly high learning rate.
- **Global average pooling instead of a large fully connected layer.** The classifier head has only
  257 weights, which limits overfitting.

Both models output one logit, trained with binary cross-entropy. P(FAKE) = sigmoid(logit).

### 4.4 Training

| Setting | ResNet-18 | Custom CNN |
|---|---|---|
| Initialisation | ImageNet | random (He) |
| Optimiser | AdamW, weight decay 5e-4, batch 128 | same |
| Learning-rate schedule | OneCycle, 20% warm-up, **peak 5e-4** | OneCycle, 20% warm-up, **peak 2e-3** |
| Epochs | 5 | 15 |
| Time per epoch (Apple M1 GPU) | ≈ 5.5 min | ≈ 1.5 min |
| Total training time | 27.8 min | 22.6 min |
| Augmentation | horizontal flip and ±2 px shift only | same |
| Checkpoint selection | highest validation ROC-AUC (epoch 5, 0.9992) | same (epoch 14, 0.9977) |

The from-scratch model gets a higher learning rate and three times as many epochs. It has no
pretrained features to protect and has to learn everything from CIFAKE. The augmentation is
deliberately geometric only. Neither model sees blur, noise or extra compression during
training, so the robustness test measures how they handle unseen edits.

![training curves](outputs/comparison/training_compare.png)

- **Convergence.** Pretraining gives the ResNet a large head start: its validation AUC is 0.990
  after one epoch, a level the CNN only reaches at epoch 7. The CNN's validation loss
  also spikes at epoch 3 (accuracy 0.79). This coincides with the peak of the OneCycle learning
  rate and recovers as the rate anneals.
- **Overfitting.** Neither model overfits meaningfully. Final train/validation loss is
  0.020 / 0.036 for the ResNet and 0.046 / 0.062 for the CNN.

Per-model curves: [ResNet-18](outputs/resnet18/training_curves.png),
[custom CNN](outputs/cnn/training_curves.png).

### 4.5 Corruptions (test time only)

Each corruption is applied to all 20,000 test images at six severities:

| Corruption | Severities | "Moderate" setting used in plots |
|---|---|---|
| JPEG re-compression | quality 95, 80, 60, 40, 20, 10 | quality 60 |
| Gaussian blur | σ = 0.4, 0.6, 0.8, 1.0, 1.5, 2.0 px | σ = 1.0 |
| Gaussian noise | σ = 2, 4, 8, 12, 16, 24 (out of 255) | σ = 8 |

![corruption examples](outputs/resnet18/corruption_examples.png)

## 5. Results

The decision threshold is P(FAKE) ≥ 0.5 throughout. "Recall FAKE" is the true-positive rate
(fakes caught); "Recall REAL" is the true-negative rate (real photos correctly passed).

### 5.1 Clean test set

| Model | Accuracy | Precision | Recall FAKE | Recall REAL | **F1** | **ROC-AUC** | FP | FN |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| ResNet-18 | **0.9858** | **0.9830** | **0.9886** | **0.9829** | **0.9858** | **0.9990** | 171 | 114 |
| Custom CNN | 0.9768 | 0.9717 | 0.9822 | 0.9714 | 0.9769 | 0.9975 | 286 | 178 |

(FP = real photos flagged as fake; FN = fakes missed; out of 10,000 of each.)

![confusion matrices](outputs/comparison/confusion_compare.png)

Both models make few, roughly balanced errors. The ResNet makes about 40% fewer errors of each
kind.

### 5.2 Corrupted test sets

| Corruption | Level | F1 ResNet | F1 CNN | AUC ResNet | AUC CNN | Recall FAKE ResNet | Recall FAKE CNN |
|:--|:--|--:|--:|--:|--:|--:|--:|
| **clean** | — | **0.986** | 0.977 | **0.999** | 0.998 | 0.989 | 0.982 |
| JPEG | 95 | **0.986** | 0.976 | **0.999** | 0.997 | 0.987 | 0.979 |
| JPEG | 80 | **0.983** | 0.973 | **0.999** | 0.997 | 0.977 | 0.963 |
| JPEG | 60 | **0.977** | 0.960 | **0.998** | 0.995 | 0.988 | 0.984 |
| JPEG | 40 | **0.912** | 0.885 | **0.992** | 0.985 | 0.843 | 0.802 |
| JPEG | 20 | **0.853** | 0.846 | **0.977** | 0.967 | 0.752 | 0.749 |
| JPEG | 10 | 0.824 | 0.824 | **0.930** | 0.912 | 0.752 | 0.811 |
| blur | 0.4 | **0.980** | 0.968 | **0.999** | 0.997 | 0.969 | 0.950 |
| blur | 0.6 | **0.533** | 0.475 | **0.957** | 0.937 | 0.364 | 0.312 |
| blur | 0.8 | 0.386 | 0.385 | 0.832 | **0.848** | 0.244 | 0.240 |
| blur | 1.0 | **0.566** | 0.522 | 0.772 | **0.828** | 0.444 | 0.364 |
| blur | 1.5 | 0.718 | 0.721 | 0.765 | **0.800** | 0.917 | 0.720 |
| blur | 2.0 | 0.703 | 0.719 | 0.768 | **0.779** | 0.987 | 0.879 |
| noise | 2 | **0.985** | 0.977 | **0.999** | 0.997 | 0.985 | 0.979 |
| noise | 4 | **0.978** | 0.974 | **0.998** | 0.997 | 0.968 | 0.971 |
| noise | 8 | 0.930 | **0.955** | 0.995 | 0.995 | 0.875 | 0.931 |
| noise | 12 | 0.862 | **0.913** | 0.988 | 0.987 | 0.762 | 0.857 |
| noise | 16 | 0.778 | **0.850** | 0.974 | 0.972 | 0.642 | 0.758 |
| noise | 24 | 0.615 | **0.720** | 0.915 | 0.916 | 0.456 | 0.587 |

Full per-model tables with precision, recall on REAL and raw counts:
[outputs/resnet18/metrics.csv](outputs/resnet18/metrics.csv),
[outputs/cnn/metrics.csv](outputs/cnn/metrics.csv),
[outputs/comparison/comparison.md](outputs/comparison/comparison.md).

![robustness comparison](outputs/comparison/robustness_compare.png)

The bottom row shows the share of images each model calls FAKE (the true share is 0.5). Below
the dashed line means the corruption is pushing fakes toward REAL.

![ROC comparison](outputs/comparison/roc_compare.png)

Per-model figures (confusion matrices under each moderate corruption, single-model ROC and
severity plots) are in [outputs/resnet18/](outputs/resnet18/) and [outputs/cnn/](outputs/cnn/).

## 6. Analysis

### 6.1 What the detectors rely on

For **both** models, most corruptions push fakes toward a REAL prediction. Fake recall falls
while real recall stays at about 0.95–0.99, and the share predicted FAKE drops below 0.5. The
detectors have learned a fragile "evidence of generation" signal, and removing or hiding that
signal makes an image look real.

To check this, the high-frequency energy of each image was measured as the variance of the
Laplacian of the greyscale image. The table shows medians over the test set:

| | REAL | FAKE |
|---|--:|--:|
| clean | 1,975 | 3,232 |
| blur σ = 0.6 | 628 | 897 |
| blur σ = 1.5 | 50 | 59 |
| noise σ = 8 | 2,356 | 3,596 |
| JPEG quality 20 | 1,415 | 2,207 |

Stable Diffusion images at 32×32 carry about 1.6× more fine-scale detail than the CIFAR
photographs.

- **Blur.** Light blur (σ = 0.6) removes this detail and leaves fakes smoother than a typical
  clean real photo. 64% (ResNet) and 69% (CNN) of fakes are then labelled REAL, although the
  image looks almost unchanged to a person (see the "flipped" examples below).
- **Noise.** Noise *increases* high-frequency energy, yet still makes fakes look real. So the cue
  is not "more detail = fake". It is the specific structure of the generator's texture, and
  random noise masks it.

That a pretrained 11M-parameter ResNet and a 1M-parameter CNN built from scratch collapse at the
same blur level (σ = 0.6) is strong evidence that this is a property of the CIFAKE data. It is
not a quirk of one architecture or of ImageNet pretraining: any detector trained only on
clean CIFAKE will tend to learn this shortcut.

![flipped predictions](outputs/resnet18/corruption_flips.png)

(Flipped predictions for the CNN: [outputs/cnn/corruption_flips.png](outputs/cnn/corruption_flips.png).)

### 6.2 Non-monotonic behaviour under blur

Blur does not degrade either model steadily:

- At **σ ≤ 1.0**, fakes are called REAL.
- At **σ ≥ 1.5**, the pattern reverses. For the ResNet, real recall collapses to 0.18 at σ = 2
  and 90% of all images are called FAKE. The CNN shows the same reversal, but more mildly
  (real recall 0.43, 72% called FAKE).

Images this smooth look like nothing in the training data, and the models' output for them is
essentially arbitrary. F1 partially "recovers" at σ = 1.5–2.0 only because the models predict
FAKE for most images, not because detection works again. ROC-AUC (0.77–0.80) is the more honest
measure here.

### 6.3 Ranking vs threshold

For JPEG and noise, ROC-AUC stays high (≥ 0.97 for JPEG quality ≥ 20 and noise σ ≤ 16, for both
models) even when F1 drops. The models still **rank** fakes above reals; corruption mainly shifts
every score toward REAL, so the fixed 0.5 threshold becomes wrong. Choosing the best threshold
for the ResNet on the corrupted moderate-severity sets shows how much is recoverable:

| Setting | Accuracy at threshold 0.5 | Accuracy at best threshold | Best threshold |
|---|--:|--:|--:|
| clean | 0.9858 | 0.9862 | 0.62 |
| JPEG quality 60 | 0.9768 | 0.9786 | 0.67 |
| noise σ = 8 | 0.9343 | 0.9664 | 0.03 |
| blur σ = 1.0 | 0.6595 | 0.6949 | 0.05 |

These "best threshold" numbers are optimistic, because each threshold is picked on the same test
data it is scored on. They show the upper limit of what re-calibration could recover. For noise,
re-calibrating for a known image pipeline would recover most of the loss. For blur it would not:
the information is actually destroyed (AUC 0.77).

The model comparison independently supports this. Under noise, the CNN has much better F1
than the ResNet (0.720 vs 0.615 at σ = 24) but **the same AUC** (0.916 vs 0.915). Its scores
simply shift less toward REAL. Its ability to tell the classes apart is no better.

### 6.4 Correct and incorrect predictions

![examples ResNet](outputs/resnet18/examples.png)

![examples CNN](outputs/cnn/examples.png)

Each row shows a random sample from that outcome, not a hand-picked one. The two models'
errors look alike:

- **Correct predictions** are usually extremely confident (P(fake) ≈ 0.00 or 1.00).
- **False positives** (real → fake) are often clean, well-lit, high-contrast photos with smooth
  backgrounds and sharp object edges (cars, planes against sky), the "studio" look typical of
  diffusion models.
- **False negatives** (fake → real) are often cluttered, low-contrast or naturally textured
  scenes (foliage, water, dim interiors), the kind of busy texture common in CIFAR-10.

### 6.5 Model comparison

**Accuracy.** The ResNet is better on the clean test set, and the difference is real.

| Outcome on the 20,000 clean test images | Images |
|---|--:|
| both correct | 19,425 |
| only ResNet correct | 290 (174 REAL, 116 FAKE) |
| only CNN correct | 111 (59 REAL, 52 FAKE) |
| both wrong | 174 (112 REAL, 62 FAKE) |

A McNemar exact test on the 401 images where exactly one model is right gives p = 1.5 × 10⁻¹⁹.
The two models' P(fake) scores are highly correlated (r = 0.978), and 174 images fool both.
These shared errors are mostly real photos with the "studio" look, which is an ambiguity in the
data rather than a model weakness.

![disagreements](outputs/comparison/disagreements.png)

**Cost.** The CNN has 10× fewer parameters and each epoch is about 3.7× faster (it downsamples
after two convolutions, while the adapted ResNet runs its first stage at full resolution). It
reaches 97.7% accuracy with no pretrained weights, and for a 32×32 texture task most of what
ImageNet pretraining adds is faster convergence plus the last ≈ 1 point of accuracy.

**Robustness.** Neither model is robust, and they fail in the same ways (Section 6.1). The
differences are second-order:

| Corruption | Better model | How large |
|---|---|---|
| JPEG | ResNet, at nearly every level | 0.01–0.03 F1; tie at quality 10 |
| Noise | CNN by F1 from σ = 8 onward | F1 0.955 vs 0.930 at σ = 8; 0.720 vs 0.615 at σ = 24 |
| Noise | Tie by AUC | Same AUC (Section 6.3), so the gain is calibration, not discrimination |
| Blur, σ ≥ 0.8 | CNN by AUC | 0.828 vs 0.772 at σ = 1.0 |
| Blur, σ ≥ 1.5 | CNN | Over-predicts FAKE less |

One possible reading of the blur result is that the ImageNet-pretrained model has learned
sharper, more specific texture detectors, which suit clean data better but generalise less once
that texture is gone. This is a hypothesis; the experiments here do not test it directly.

**Ensemble.** Averaging the two models' probabilities does not beat the ResNet on clean data
(F1 0.9849 vs 0.9858) and falls between the two models under JPEG and blur. It is only
marginally better than both under noise σ = 8 (AUC 0.9967 vs 0.9952 / 0.9946). With such
correlated predictions, combining them adds little.

**Verdict.** For clean CIFAKE images, the fine-tuned ResNet-18 is the better choice. The custom
CNN is a strong, much cheaper alternative. It is slightly more tolerant of noise and heavy blur
at the default threshold, but that comes from score calibration, not better detection. The
robustness study's main lesson applies to both models equally: the problem is what clean
CIFAKE teaches, not which network learns it.

## 7. Limits of applying these detectors to other image sources

The 97.7–98.6% clean accuracy is a result **about CIFAKE**, not about AI-image detection in
general. Everything below applies to both models.

1. **One generator, one resolution, one content domain.** Every fake is Stable Diffusion v1.4
   output reduced to 32×32 and limited to the 10 CIFAR classes. The models learned the texture of
   *that* pipeline. Images from other generators (SDXL, Midjourney, DALL·E 3, Flux, GANs), at
   native resolution, or of other subjects (faces, text, artwork, screenshots) will have
   different artefacts. There is no reason to expect this accuracy to carry over without testing
   on them.
2. **The input has to be shrunk to 32×32.** A modern photo would need to be downscaled about 100×
   to fit these models. That resampling acts like blur, which Section 6.1 shows erases the cue
   both detectors depend on.
3. **Real images from other cameras.** The "real" class is low-resolution CIFAR-10 photos taken
   before 2009. Modern phones apply computational processing (multi-frame denoising, sharpening,
   HDR) that produces exactly the clean, smooth look these models associate with FAKE. Their
   false positives on clean data already lean that way.
4. **Everyday image pipelines break them.** Social media re-compression and resizing, screenshots,
   or a slight blur (σ = 0.6, nearly invisible) turn most fakes into "real" predictions. Anyone
   could use this to dodge either detector with no special skill, so neither should be used for
   anything adversarial (moderation, forensics) as it stands.
5. **Base rates.** The test set is 50% fake; real-world image streams are mostly real. Take a
   stream where 1% of images are fake. Using the clean-data error rates, only about **37%**
   (ResNet: 1.7% false positives, 98.9% recall) or **26%** (CNN: 2.9% false positives, 98.2%
   recall) of images flagged FAKE would actually be fake, even before any distribution shift.
6. **Overconfidence.** Wrong predictions are often made with high confidence (P(fake) = 0.92–1.00
   on several false positives of both models). Raw scores should not be read as calibrated
   probabilities on new data.

**What would help:**
- Train with random JPEG, blur, noise and resizing as augmentation.
- Train on images from several generators and cameras, at native resolution.
- Calibrate the threshold for each deployment pipeline.
- Let the model abstain when its input is far from the training distribution.
- Always report results on held-out generators, not just held-out images.

## 8. Reproducing

See [README.md](README.md). In short:

```bash
.venv/bin/python src/train.py --model resnet18   # ~28 min on an Apple M1
.venv/bin/python src/train.py --model cnn        # ~23 min
.venv/bin/python src/evaluate.py --model resnet18
.venv/bin/python src/evaluate.py --model cnn     # ~2 min each; tables and figures in outputs/<model>/
.venv/bin/python src/compare.py                  # side-by-side tables and figures in outputs/comparison/
```

The seeds are fixed (data split, shuffling, augmentation, noise). Runs on a different GPU or
library version may still differ slightly.
