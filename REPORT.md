# AI-Generated Image Detection on CIFAKE

## 1. Summary

A ResNet-18 fine-tuned from ImageNet weights separates real CIFAR-10 photographs from
Stable-Diffusion-generated images with **98.6% accuracy, F1 = 0.986 and ROC-AUC = 0.999** on the
20,000-image CIFAKE test set.

How well it holds up depends heavily on the type of corruption:

| Corruption | Effect | Example |
|---|---|---|
| JPEG compression | Tolerated down to quality 60 | F1 0.977 at quality 60 |
| Gaussian noise | Small amounts are fine; larger amounts degrade it steadily | F1 0.930 at σ = 8/255 |
| Gaussian blur | Breaks the detector | σ = 0.6 px, barely visible, cuts fake recall from 98.9% to 36.4% |

The detector relies on fine-scale texture left by the image generator, not on what the image
shows. This sets clear limits on using it with images from other sources (Section 6).

## 2. Data

[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
contains 120,000 RGB images, each 32×32 pixels:

| | REAL (CIFAR-10 photographs) | FAKE (Stable Diffusion v1.4) |
|---|---|---|
| train | 50,000 | 50,000 |
| test | 10,000 | 10,000 |

- **Validation split:** 10% of the training split, stratified by class (9k/1k per class).
- **Test split:** used only for the final evaluation.
- **Labels:** `REAL = 0` and `FAKE = 1`, so "positive" means AI-generated in every metric below.

**Shortcut check.** Every file in both classes is a JPEG. A detector could, in principle, learn the
file encoding instead of the image content. When the archive was inspected:

- REAL and FAKE files use **identical JPEG quantisation tables** (standard quality ≈ 75).
- They have essentially the same mean file size (955 vs 957 bytes).

So there is no metadata or compression-level shortcut. It also means every training image already
carries quality-75 JPEG artefacts. That is why re-compressing at quality ≥ 75 changes almost
nothing (Section 4).

## 3. Method

### Model

The model is a torchvision ResNet-18 (11.2M parameters) initialised with ImageNet weights, with
two changes:

1. **Stem adapted to 32×32 input.** The standard ImageNet stem shrinks the input 4× before the
   first residual block. The first convolution keeps its pretrained 7×7 weights, but its stride
   is set to 1 and the max-pool is removed. This keeps the fine pixel-level detail that signals a
   generated image.
2. **New classifier head.** The 1000-way ImageNet classifier is replaced by a single-logit
   output, trained with binary cross-entropy. P(FAKE) = sigmoid(logit).

### Training

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 5e-4, batch size 128 |
| Learning-rate schedule | OneCycle, peak 5e-4, 20% warm-up |
| Epochs | 5 (about 5.5 min each on an Apple M1 GPU) |
| Normalisation | ImageNet mean/std |
| Augmentation | Horizontal flip and ±2 px shift only |
| Checkpoint selection | Highest validation ROC-AUC (epoch 5, val AUC 0.9992) |

The augmentation is deliberately geometric only. The model never sees blur, noise or extra
compression during training, so the robustness test measures how it handles unseen edits.

![training curves](outputs/resnet18/training_curves.png)

Train and validation loss track each other closely (final values 0.020 / 0.036), so the model
is not meaningfully overfitting.

### Corruptions (test time only)

Each corruption is applied to all 20,000 test images at six severities:

| Corruption | Severities | "Moderate" setting used in plots |
|---|---|---|
| JPEG re-compression | quality 95, 80, 60, 40, 20, 10 | quality 60 |
| Gaussian blur | σ = 0.4, 0.6, 0.8, 1.0, 1.5, 2.0 px | σ = 1.0 |
| Gaussian noise | σ = 2, 4, 8, 12, 16, 24 (out of 255) | σ = 8 |

![corruption examples](outputs/resnet18/corruption_examples.png)

## 4. Results

The decision threshold is P(FAKE) ≥ 0.5 throughout. "Recall FAKE" is the true-positive rate
(fakes caught); "Recall REAL" is the true-negative rate (real photos correctly passed).

| Corruption | Level | Accuracy | Precision | Recall FAKE | Recall REAL | **F1** | **ROC-AUC** |
|:--|:--|--:|--:|--:|--:|--:|--:|
| **clean** | — | **0.9858** | 0.9830 | 0.9886 | 0.9829 | **0.9858** | **0.9990** |
| JPEG | 95 | 0.9856 | 0.9838 | 0.9874 | 0.9837 | 0.9856 | 0.9989 |
| JPEG | 80 | 0.9829 | 0.9889 | 0.9769 | 0.9890 | 0.9828 | 0.9988 |
| JPEG | 60 | 0.9768 | 0.9669 | 0.9875 | 0.9662 | 0.9771 | 0.9980 |
| JPEG | 40 | 0.9181 | 0.9918 | 0.8432 | 0.9930 | 0.9115 | 0.9917 |
| JPEG | 20 | 0.8701 | 0.9848 | 0.7518 | 0.9884 | 0.8527 | 0.9772 |
| JPEG | 10 | 0.8394 | 0.9115 | 0.7518 | 0.9270 | 0.8240 | 0.9298 |
| blur | 0.4 | 0.9804 | 0.9912 | 0.9693 | 0.9914 | 0.9801 | 0.9988 |
| blur | 0.6 | 0.6813 | 0.9951 | 0.3643 | 0.9982 | 0.5333 | 0.9565 |
| blur | 0.8 | 0.6120 | 0.9243 | 0.2441 | 0.9800 | 0.3862 | 0.8321 |
| blur | 1.0 | 0.6595 | 0.7802 | 0.4441 | 0.8749 | 0.5660 | 0.7722 |
| blur | 1.5 | 0.6391 | 0.5894 | 0.9171 | 0.3610 | 0.7176 | 0.7652 |
| blur | 2.0 | 0.5826 | 0.5457 | 0.9868 | 0.1784 | 0.7027 | 0.7676 |
| noise | 2 | 0.9853 | 0.9857 | 0.9849 | 0.9857 | 0.9853 | 0.9989 |
| noise | 4 | 0.9785 | 0.9892 | 0.9675 | 0.9894 | 0.9782 | 0.9984 |
| noise | 8 | 0.9343 | 0.9926 | 0.8750 | 0.9935 | 0.9301 | 0.9952 |
| noise | 12 | 0.8781 | 0.9930 | 0.7616 | 0.9946 | 0.8620 | 0.9881 |
| noise | 16 | 0.8171 | 0.9875 | 0.6423 | 0.9919 | 0.7784 | 0.9742 |
| noise | 24 | 0.7142 | 0.9427 | 0.4561 | 0.9723 | 0.6148 | 0.9152 |

(Full table with raw counts: [outputs/resnet18/metrics.csv](outputs/resnet18/metrics.csv).)

### Confusion matrices and ROC

![confusion matrices](outputs/resnet18/confusion_corrupted.png)

On clean data, errors are rare and balanced: 171 real photos flagged as fake and 114 fakes
missed, out of 20,000 images.

![ROC curves](outputs/resnet18/roc.png)

### Performance vs severity

![robustness](outputs/resnet18/robustness.png)

## 5. Analysis

### 5.1 What the detector relies on

Most corruptions push fakes toward a REAL prediction. Fake recall falls while real recall stays
at about 0.97–0.99 (bottom row of the severity plot). The detector has learned a fragile
"evidence of generation" signal, and removing or hiding that signal makes an image look real.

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
  clean real photo, so 64% of fakes are labelled REAL. The image looks almost unchanged to a
  person (see the "flipped" examples below).
- **Noise.** Noise *increases* high-frequency energy, yet still makes fakes look real. So the cue
  is not "more detail = fake". It is the specific structure of the generator's texture, and
  random noise masks it.

![flipped predictions](outputs/resnet18/corruption_flips.png)

### 5.2 Non-monotonic behaviour under blur

Blur does not degrade the model steadily:

- At **σ ≤ 1.0**, fakes are called REAL.
- At **σ ≥ 1.5**, the pattern reverses: real recall collapses to 0.18 at σ = 2, and nearly
  every image is called FAKE.

Images this smooth look like nothing in the training data, and the model's output for them is
essentially arbitrary. F1 partially "recovers" at σ = 1.5–2.0 only because the model predicts
FAKE for nearly everything, not because detection works again. ROC-AUC (about 0.77) is the more
honest measure here.

### 5.3 Ranking vs threshold

For JPEG and noise, ROC-AUC stays high (≥ 0.97 for JPEG quality ≥ 20 and noise σ ≤ 16) even when
F1 drops. The model still **ranks** fakes above reals; corruption mainly shifts every score toward
REAL, so the fixed 0.5 threshold becomes wrong. Choosing the best threshold on the corrupted
moderate-severity sets shows how much is recoverable:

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

### 5.4 Correct and incorrect predictions

![examples](outputs/resnet18/examples.png)

Each row shows a random sample from that outcome, not a hand-picked one.

- **Correct predictions** are usually extremely confident (P(fake) ≈ 0.00 or 1.00).
- **False positives** (real → fake) are often clean, well-lit, high-contrast photos with smooth
  backgrounds and sharp object edges, the "studio" look typical of diffusion models.
- **False negatives** (fake → real) are often cluttered, low-contrast or naturally textured
  scenes (foliage, water, dim interiors), the kind of busy texture common in CIFAR-10. Many sit
  near the threshold (0.26–0.50).

## 6. Limits of applying this detector to other image sources

The 98.6% clean accuracy is a result **about CIFAKE**, not about AI-image detection in general.

1. **One generator, one resolution, one content domain.** Every fake is Stable Diffusion v1.4
   output reduced to 32×32 and limited to the 10 CIFAR classes. The model learned the texture of
   *that* pipeline. Images from other generators (SDXL, Midjourney, DALL·E 3, Flux, GANs), at
   native resolution, or of other subjects (faces, text, artwork, screenshots) will have
   different artefacts. There is no reason to expect this accuracy to carry over without testing
   on them.
2. **The input has to be shrunk to 32×32.** A modern photo would need to be downscaled about 100×
   to fit this model. That resampling acts like blur, which Section 5.1 shows erases the cue the
   detector depends on.
3. **Real images from other cameras.** The "real" class is low-resolution CIFAR-10 photos taken
   before 2009. Modern phones apply computational processing (multi-frame denoising, sharpening,
   HDR) that produces exactly the clean, smooth look this model associates with FAKE. Its false
   positives on clean data already lean that way.
4. **Everyday image pipelines break it.** Social media re-compression and resizing, screenshots,
   or a slight blur (σ = 0.6, nearly invisible) turn most fakes into "real" predictions. Anyone
   could use this to dodge the detector with no special skill, so it should not be used for
   anything adversarial (moderation, forensics) as it stands.
5. **Base rates.** The test set is 50% fake; real-world image streams are mostly real. Take the
   clean-data error rates (1.7% false positives, 98.9% recall) and a stream where 1% of images are
   fake. Only about **37% of images flagged FAKE would actually be fake**, even before any
   distribution shift.
6. **Overconfidence.** Wrong predictions are often made with high confidence (P(fake) = 0.93–1.00
   on several false positives). Raw scores should not be read as calibrated probabilities on new
   data.

**What would help:**
- Train with random JPEG, blur, noise and resizing as augmentation.
- Train on images from several generators and cameras, at native resolution.
- Calibrate the threshold for each deployment pipeline.
- Let the model abstain when its input is far from the training distribution.
- Always report results on held-out generators, not just held-out images.

## 7. Reproducing

See [README.md](README.md). In short:

```bash
.venv/bin/python src/train.py      # ~28 min on an Apple M1
.venv/bin/python src/evaluate.py   # ~2 min; writes all tables and figures to outputs/resnet18/
```

The seeds are fixed (data split, shuffling, augmentation, noise). Runs on a different GPU or
library version may still differ slightly.
