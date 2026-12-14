# Helminth egg project — every step explained simply

Project #8, DIP final project (DAUST). Read this before the oral defense.
Every number here comes from the code in this repo. File names are given so you can open the code.

---

## 1. The project in 5 lines

- **Images:** photos of stool smears (Kato-Katz) under a microscope. Some contain worm eggs.
- **Goal:** find each egg, draw its outline, and count the eggs.
- **Question:** can a classical method (no neural network) that knows "eggs are ellipses of a known size" do as well as a deep detector (YOLO)?
- **Two methods, same data, same scoring:** my classical pipeline vs YOLOv8n.
- **Short answer:** see section 8. The shape prior makes the classical method much better than a tuned naive one (F1 0.15 -> 0.39), but YOLO is still clearly better (F1 0.82).

---

## 2. The data

**What it does:** gives us images and boxes around eggs.

- Source: Kaggle "Helminth Image Dataset" (Oliver Higgins, University of Glasgow PhD). Slides from Brazil, Ethiopia, Tanzania and Uganda. The labels were checked by parasitologists of the Uganda Ministry of Health.
- Full dataset (counted in my Kaggle notebook): 11,174 images, 11,092 label files, 13,789 egg boxes.
- I used a **subset of 427 images**: about 55 images per species name, plus 40 images with no egg (to test false alarms). File: `data/raw/`.
- Each label is a **box** (xmin, ymin, xmax, ymax) + species name, in Pascal VOC XML.
- **Cleaning:** the same species is written in different ways ("hookworm" / "Hookworm", "Hymenolepis Nana" / "hymenolepsis nana"...). `scripts/prepare.py` merges them into 6 species.
- **Split (fixed seed = 0, always the same):** train 298 images / 438 eggs, validation 64 / 82, test 65 / 105.
  - train = learn things. validation = choose thresholds. test = final numbers only, touched once.
- **Surprises found by looking at the images:** most are yellow smears, but some are grey, one is a pink round microscope field, and at least one is a **Shutterstock stock photo** with a watermark. Egg size changes a lot: hookworm boxes are about 20% of the image width, trichuris about 6%.

**Why we care:** a method can only be as good as its data. Mixed microscopes and web images make the task harder for a classical method with fixed rules.

---

## 3. The classical pipeline (final method C2), step by step

Code: `src/pipeline.py` (main), `src/flatfield.py`, `src/ellipses.py`, `src/regions.py`, `src/descriptors.py`.
C2 = C1 (steps 1-9 below) + two extra candidate sources: adaptive Canny (in step 3) and watershed regions (step 3b).
All knobs are in `PARAMS` at the top of `src/pipeline.py`.

### Step 1 — Resize to 1024 px wide

- **What it does:** every image becomes 1024 pixels wide.
- **Why:** the images come from different cameras (1024 px up to 4056 px). Same working size = same parameters work everywhere, and it is faster.
- At the end we multiply back by the scale, so the results are in the original pixels.

### Step 2 — Flat-field correction (even out the light)

- **What it does:** the lamp is brighter in the centre. We remove this slow change of light.
- **Formula:** `corrected(p) = image(p) / background(p) * mean(background)`
  - background = the image blurred very strongly (Gaussian, sigma = 8% of the width). The blur erases the small eggs and keeps only the slow light pattern.
- **Example (one pixel):**
  - image = 120, background here = 150 (bright centre), mean background = 130
  - corrected = 120 / 150 * 130
  - = 0.8 * 130
  - = 104
  - At the dark edge: image = 90, background = 100 -> 90 / 100 * 130 = 117. Same egg, now similar brightness everywhere.
- **Knob:** `sigma_frac` (0.08). Too small -> the blur keeps the eggs and erases them. Too big -> the light pattern is not removed.
- **Limit:** on round microscope fields with a black border, the black corners make the background estimate wrong near the border.

### Step 3 — Canny edges

- **What it does:** finds thin lines where brightness changes fast. The egg shell is such a line.
- **How (from class):** blur -> gradient (Sobel) -> keep only the local maximum across the edge (non-maximum suppression) -> two thresholds (hysteresis): strong edges (> high) are kept, weak edges (> low) are kept only if they touch a strong edge.
- **We run it 4 times** and keep all results: (low 30, high 80, blur 1.5), (15, 40, 1.5) for faint eggs, (30, 80, 3.0) for grainy images, and one **adaptive** setting (C2): high = the 90th percentile of this image's own gradient strength, low = 0.4 * high. A faint image then gets lower thresholds by itself. More settings = more eggs found; the scorer removes the wrong ones later.
- **Knob:** `edge_settings`.

### Step 3b — Extra candidates from regions + WATERSHED (C2)

Code: `src/regions.py`.
- **What it does:** a second way to propose ellipses, not from edges but from blobs.
  1. contrast = |grey - local background| (local background = median filter 51 px). So eggs that are darker OR lighter than around both show up.
  2. Otsu threshold -> blobs, closing (join gaps), fill holes, opening (remove specks).
  3. **Watershed** on the distance transform: each pixel = distance to the background; the centre of each blob is a peak; water rises from each peak; where two lakes meet we build a dam = the cut between two touching eggs.
  4. Each piece -> least-squares ellipse -> the **same** size prior (step 5) and the **same** vote (step 6) as the edge candidates.
- **Why:** some eggs have a broken outline but a clear blob. In method A, watershed was the whole method and failed; here it only **proposes** ellipses, and the vote + scorer decide.
- **Knob:** `regions` (True / False).

### Step 4 — Fit an ellipse to every edge chain

- **What it does:** each connected piece of edge ("chain") gets the ellipse that fits it best.
- **How:** `cv2.fitEllipse` = least-squares ellipse fit (Fitzgibbon, 1999): it finds the ellipse that makes the sum of squared distances from the points to the ellipse as small as possible.
- **Why it matters:** a broken shell (only an arc) still gives a good ellipse. My first try needed closed outlines, and lost most eggs because shells have gaps.
- Chains shorter than 25% of the smallest egg's border are ignored (`min_arc` = 0.25): too short to fit anything.

### Step 5 — The SIZE + SHAPE PRIOR

- **What it does:** throws away ellipses with the wrong size or shape, before any expensive work.
- **Size:** the long axis must be between `axis_min` and `axis_max` of the image width.
  - Learned from the **training boxes only** (`scripts/learn_prior.py`): 2nd percentile = 0.032, median = 0.092, 98th percentile = 0.393.
  - Why percentiles and not min / max: one strange box should not decide the rule.
  - Example: image 1024 px wide -> long axis must be between 0.032 * 1024 = 33 px and 0.393 * 1024 = 402 px.
- **Shape:** long / short axis <= 2.6 (`ratio_max`). Training boxes: median ratio 1.35, 98th percentile 2.43.
- **Knobs to change live:** `axis_min`, `axis_max`, `ratio_max`.

### Step 6 — The vote (Hough idea): does this ellipse really have an edge all around?

- **What it does:** walks around the fitted ellipse (90 points). At each point it asks two questions:
  1. Is there a strong edge here? (gradient magnitude >= `grad_min` = 4)
  2. Does the edge point **straight out** from the ellipse, like a spoke of a wheel?
- **Formula for question 2:** `cos(angle) = |g . n| / |g|`
  - g = gradient vector (gx, gy) from Sobel, n = unit normal of the ellipse at that point
  - YES if cos >= `align` = 0.9 (the angle is less than about 25 degrees)
- **support = number of YES / number of points**
- **Example:**
  - At one point: g = (3, 4), so |g| = 5. The normal is n = (0.6, 0.8).
  - g . n = 3 * 0.6 + 4 * 0.8 = 1.8 + 3.2 = 5.0
  - cos = 5.0 / 5 = 1.0 -> YES (perfectly aligned).
  - If 80 of the 90 points say YES: support = 80 / 90 = 0.89.
- **Why direction matters:** in grainy texture there are edges everywhere, so without the direction test every random ellipse got "support" (my test: 65 false ellipses per image). Texture edges point in random directions, so they fail the cos test.
- **Link with class:** this is the Hough transform idea — edge pixels **vote** for a shape. Instead of a full Hough accumulator over all ellipse parameters (5 parameters, very slow), we get the ellipse from the chain fit and then count the votes for it.
- Candidates with support < `support_min` (0.55) are dropped.

### Step 7 — Remove duplicates (NMS)

- **What it does:** when two candidates cover the same egg, keep the better one.
- Two boxes overlap too much if IoU > 0.5 (between candidates) or > 0.3 (final eggs). IoU is explained in section 6.

### Step 8 — 9 descriptors for each candidate

Code: `src/descriptors.py`. The ellipse cuts 3 zones:
- **inside** = the ellipse shrunk to 70% (egg content)
- **rim** = between 70% and 100% (the shell)
- **ring** = between 100% and 140% (the background around the egg)

| Descriptor | Plain meaning |
|---|---|
| support | the vote of step 6 |
| strength | how strong those edges are (divided by the image's median edge) |
| log_size | log(long axis / image width) |
| ratio | long axis / short axis (1 = circle) |
| in_vs_out | inside brightness - ring brightness |
| in_texture | how much the inside varies (standard deviation) |
| in_vs_img | inside brightness - median brightness of the image |
| rim_vs_in | rim brightness - inside brightness |
| sat_vs_out | inside colour saturation - ring saturation (eggs are often more yellow / brown) |

All brightness differences are divided by the image's standard deviation, so dark and bright images give comparable numbers.

**Why we care:** my error pictures showed the false eggs are mostly **air bubbles** (bright inside), **fat drops**, and **dark solid dirt**. These descriptors can tell them apart from eggs.

### Step 9 — The scorer (logistic regression)

- **What it does:** turns the 9 numbers into one score between 0 and 1 = "how egg-like".
- **Formula:**
  - each descriptor is standardised: `x' = (x - mean) / std` (mean and std from training candidates)
  - `z = bias + w1 * x1' + w2 * x2' + ... + w9 * x9'`
  - `score = 1 / (1 + e^(-z))`
- **Training** (`scripts/train_scorer.py`): run steps 1-8 on the training images -> 4,367 candidates in C1 (6,352 in C2). A candidate is "egg" (1) if it overlaps a real egg box with IoU >= 0.5 -> 254 are eggs in C1 (270 in C2). `class_weight="balanced"` because there are about 20 times more non-eggs.
- **Learned weights of C1** (bias = -1.84). C2's weights are almost the same (support +1.28, log_size +1.13, sat_vs_out +0.73, ratio -0.73...), which shows the scorer is stable:

| Descriptor | Weight | Reading |
|---|---|---|
| support | +1.29 | most important: good vote = egg |
| log_size | +1.13 | bigger candidates are more often eggs (small round things are often dirt) |
| in_vs_out | +0.78 | inside a bit brighter than around = egg (dark solid dirt is the opposite) |
| ratio | -0.77 | very long ellipses are less often eggs |
| sat_vs_out | +0.74 | more colour inside = egg |
| strength | -0.49 | extremely strong edges = often dark dirt or bubbles |
| in_texture | +0.39 | egg content has some texture |
| rim_vs_in | -0.16 | small effect |
| in_vs_img | -0.10 | small effect |

- **Worked example, real candidate (image 1622.jpg, the big egg):**
  - Each part = weight * standardised value. The biggest parts:
  - support 0.92 -> +2.55
  - log_size -1.63 -> +4.06
  - strength 7.9 -> -0.49
  - sat_vs_out 0.21 -> +0.34
  - ratio 1.49 -> +0.62
  - small others: -0.46, +0.04, -0.04, -0.04
  - z = -1.84 + 2.55 + 4.06 - 0.49 + 0.34 + 0.62 - 0.46 + 0.04 - 0.04 - 0.04 = 4.74 (code: 4.75, rounding)
  - score = 1 / (1 + e^(-4.75)) = 1 / (1 + 0.0087) = 0.99 -> EGG
  - A rejected candidate in the same image: support 0.57, ratio 2.57 -> z = -5.73 -> score = 0.003 -> not an egg.
- **Threshold:** keep score >= 0.85 in C2 (0.8 in C1). Chosen on the **validation** images (the threshold with the best F1). Not on the test images.
- **Knob:** `score_min`. Lower -> more eggs found, more false alarms. Higher -> fewer false alarms, more missed eggs.
- **Is this still classical?** Yes: the features are hand-made image measurements, and logistic regression is a linear model with 10 numbers I can show and explain. There is no neural network and no learned image filter.

### Output = segmentation for free

The final egg = its fitted ellipse. So the classical method gives a **mask** (the filled ellipse), not just a box. YOLO gives only a box.

---

## 4. The naive classical baseline (method A) and why it fails

Code: `src/baseline_watershed.py`. Steps: flat-field -> contrast image -> Otsu threshold -> morphology -> watershed -> ellipse fit -> rules (size, ratio, solidity, ellipse fit). No vote, no scorer.

**Version 1 (untuned):** contrast = darkness (255 - grey). Test F1 = 0.02, about 35 "eggs" per image, only 1 in 100 real.
**Version 2 (tuned, the one in the results):** same tuning budget as C (section 8b): 48 settings on 120 training images, then the score threshold (0.8) on validation. The best setting uses contrast = |grey - local background| instead of darkness, closing radius 7, a stricter ellipse-fit rule (0.88) and fewer watershed cuts. Test F1 = 0.15, count error 1.25.

- **Otsu** picks the threshold that best separates two groups of pixel values (it maximises the variance *between* the two groups). In these images, the darkest things are **dirt**, not eggs. Eggs are often the same colour as the background, with only a thin shell. So Otsu selected dirt, or half the image when the contrast was low.
- **Watershed** (distance transform + water rising from the peaks, dams where the lakes meet) cut every big dirt blob into many small round pieces. Each piece looked like a small ellipse -> about **32 false eggs per image**.
- After tuning, the false alarms drop a lot, but A still finds only 13% of the eggs: a blob only works when the egg is clearly darker or lighter than everything around it.
- **Lesson:** for these eggs, the useful signal is the **shape of the outline**, not the darkness. That is why method C uses edges + ellipse votes.

---

## 5. YOLO (the deep baseline)

Code: `scripts/train_yolo.py`.

- **What it does:** one neural network looks at the whole image **once** and outputs boxes + a confidence for each box.
- **YOLOv8n** = the "nano" (smallest) version, 3 million parameters.
- **Transfer learning:** it starts from weights trained on COCO (everyday photos), so it already knows edges and shapes. Then it is fine-tuned on our 298 training images.
- **Settings:** 1 class ("egg", all species together, to be fair with the classical method), image size 640, batch 8, up to 30 epochs (1 epoch = the network sees every training image once), trained on a CPU (no GPU), seed 0.
- **Confidence threshold:** 0.4, chosen on the validation images (best F1), like the classical scorer (`scripts/yolo_threshold.py`).
- **No mask:** for the Dice score, I use the ellipse inside YOLO's box.

---

## 6. How we score (with examples)

Code: `src/metrics.py`. The same code scores both methods.

### IoU (Intersection over Union)
- **Formula:** IoU = area of overlap / area of union
- **Example:** box A = (0, 0, 10, 10), box B = (5, 0, 15, 10)
  - overlap = 5 * 10 = 50
  - union = 100 + 100 - 50 = 150
  - IoU = 50 / 150 = 0.33
- A detection is correct (TP) if IoU >= 0.5 with a real egg that is not already taken.

### Precision, recall, F1
- TP = correct detections, FP = false alarms, FN = missed eggs
- precision = TP / (TP + FP)  -> "of what I found, how much is right?"
- recall = TP / (TP + FN)  -> "of the real eggs, how many did I find?"
- F1 = 2 * P * R / (P + R)
- **Example (method C1 on the test images):** TP = 35, FP = 41, FN = 70
  - precision = 35 / (35 + 41) = 35 / 76 = 0.46
  - recall = 35 / (35 + 70) = 35 / 105 = 0.33
  - F1 = 2 * 0.46 * 0.33 / (0.46 + 0.33) = 0.304 / 0.79 = 0.38 (the code uses the exact values 35/76 and 35/105 and gets 0.387)

### mAP@0.5 (average precision)
- Sort all detections by score. Go down the list, compute precision and recall after each one. AP = area under the precision-recall curve.
- It does not need a threshold: it checks if the **ranking** is good (real eggs get higher scores than false alarms).
- We have 1 class, so mAP = AP.

### Count error
- For each image: |number found - number of real eggs|. Then the average over all test images.
- Example: 3 real eggs, 2 found -> error 1.

### Dice (for the masks)
- **Formula:** Dice = 2 * |A and B| / (|A| + |B|)
- **Example:** true mask 100 pixels, my mask 80 pixels, overlap 70 pixels
  - Dice = 2 * 70 / (100 + 80) = 140 / 180 = 0.78

---

## 7. My own data

- The dataset gives only boxes. Dice needs the real outline.
- I trace the outline of test eggs myself with `scripts/annotate_masks.py` (click around each egg). Saved in `data/masks.json`.
- `scripts/dice.py` compares: classical ellipse vs my outline, YOLO ellipse-in-box vs my outline, and YOLO full box vs my outline.
- **Status:** not done yet — I still have to trace the eggs. The Dice numbers will be added here after.

---

## 8. Results (test images, never used for tuning)

| Method | Precision | Recall | F1 | mAP@0.5 | Count error (eggs/image) | Seconds/image |
|---|---|---|---|---|---|---|
| A: threshold + watershed (tuned) | 0.17 | 0.13 | 0.15 | 0.08 | 1.25 | 0.23 |
| B: edge ellipses + vote + size prior | 0.24 | 0.35 | 0.29 | 0.18 | 1.77 | 0.18 |
| C1: B + descriptors + scorer | 0.46 | 0.33 | 0.39 | 0.22 | 1.00 | 0.18 |
| C2 (final): C1 + adaptive edges + watershed regions | 0.46 | 0.34 | 0.39 | 0.22 | 0.97 | 1.18 |
| C2 without size prior | 0.43 | 0.34 | 0.38 | 0.22 | 1.02 | 2.34 |
| YOLOv8n (deep) | 0.88 | 0.77 | 0.82 | 0.87 | 0.51 | 0.47 |

Test set: 65 images, 105 eggs. A detection counts if IoU >= 0.5.

(Seconds per image are rough: measured on a shared 2-core CPU.)

How to read it:
- **A tuned -> B (edges + ellipse vote + size prior):** F1 0.15 -> 0.29, recall 0.13 -> 0.35. Finding eggs by their **outline shape** instead of by blobs is what works.
- **B -> C1 (descriptors + scorer):** precision 0.24 -> 0.46 (about 2 of 3 false alarms removed), recall stays about the same. F1 0.29 -> 0.39.
- **C1 -> C2 (adaptive edges + watershed regions):** on validation F1 went 0.38 -> 0.42, but on test only 0.387 -> 0.393 (one more egg found). With only 82 validation eggs, a +0.04 gain is mostly noise. Honest conclusion: the two fixes help very little.
- **C2 without the size prior:** F1 0.38 vs 0.39, and about 2 times slower. The scorer already uses `log_size`, so it partly learns the size rule by itself. The size prior mostly buys **speed** and a little precision.
- **YOLO vs C2:** YOLO is clearly better: F1 0.82 vs 0.39, mAP 0.87 vs 0.22, count error 0.51 vs 0.97.
- **The big limit of the classical method is recall (0.34):** on the training images only 62% of the eggs even become a candidate. An egg that is never a candidate can never be found.

**Answer to my question:** No. With a shape prior, classical segmentation is much better than a tuned naive classical method (F1 0.15 -> 0.39), but it is not competitive with a small deep detector on this dataset (0.82). It can still win on some images: on 5170.jpg it found 4 of 5 small dark-rimmed eggs, YOLO found 2.

### 8b. Is the comparison fair? (tuning budget)

| Method | What was tuned | On which images |
|---|---|---|
| A | 48 settings (contrast type, threshold offset, closing, watershed distance, ellipse-fit rule) + score threshold | 120 train + validation |
| B | support threshold and edge settings (about 15 settings) | 80 train |
| C1 | B + scorer weights (logistic regression) + score threshold | all 298 train + validation |
| C2 | C1 + 4 fixes tried one by one, kept the 2 that improved validation F1 (rule fixed before seeing the numbers) | all 298 train + validation |
| YOLO | default settings, 30 epochs, confidence threshold | 298 train + validation |

- Same images, same split, same scoring code, same IoU rule for every method. Every threshold chosen on validation, never on test.
- **Honesty note:** the test images were run twice: once after C1 (old results in `results/v1/`), once after the fair-tuning round. Nothing was chosen by looking at the test numbers.
- **What is still not perfectly fair:** YOLO learns from the pixels directly; the classical methods learn only a few numbers. YOLO was trained on a CPU for only 30 epochs with default settings: with a GPU and more data it would probably be even better.

### 8c. Fixes I tried for C (validation, 82 eggs)

| Version | Candidate recall (train) | Val precision | Val recall | Val F1 |
|---|---|---|---|---|
| C1 (as before) | 0.58 | 0.39 | 0.37 | 0.380 |
| + a: adaptive Canny | 0.59 | 0.40 | 0.39 | 0.395 |
| + b: small-egg scale (2x image) | 0.61 | 0.39 | 0.34 | 0.366 |
| + c: texture numbers in scorer | 0.58 | 0.40 | 0.35 | 0.377 |
| + d: watershed region candidates | 0.61 | 0.42 | 0.39 | 0.403 |
| **C2 = + a + d (kept)** | 0.62 | 0.42 | 0.41 | **0.420** |
| all four | 0.64 | 0.44 | 0.38 | 0.408 |

- (b) finds more small eggs as candidates, but also many more small false ones, so F1 goes down.
- (c) the two texture numbers (edge pixels inside, gradient inside) add nothing the scorer did not already know from `in_texture`.

### 8d. Round 3: the same three upgrades for every method

After the fair tuning, I gave every method the same three upgrades. Every choice was made on validation; the test set was read once.

| Upgrade | What I did | Result |
|---|---|---|
| Bigger input (classical) | work at 1536 and 2048 px instead of 1024; blurs and kernels grow with the image | A: val F1 0.13 -> 0.18 at 1536, but test 0.15 -> 0.15 (no change). C2: val 0.42 -> 0.33 at 1536 (edges break into small pieces: candidate recall 0.62 -> 0.54), so C2 stays at 1024 |
| Bigger input (YOLO) | run the 640 model at 960, 1280, 2x2 tiles; then retrain at 1024 | only resizing hurts (val 0.83 -> 0.74 -> 0.68, tiles 0.76). Retrained at 1024: best on val (0.86) |
| More training (YOLO) | 150 epochs on a free Colab GPU (T4), flips up-down, rotation +-15 degrees | test F1 0.82 -> 0.85 at 640 px |
| Fusion | YOLO boxes + C2 eggs that YOLO missed (or weighted box fusion) | val 0.86 -> 0.78, test 0.80 -> 0.75: every added egg on test was a false alarm |

Test results, round 3 (full table in `results/round3_table.md`):

- YOLO 150 epochs GPU, 640 px: P 0.81, R 0.89, **F1 0.85**, mAP 0.88, count error 0.40
- YOLO 150 epochs GPU, 1024 px (chosen on validation): P 0.86, R 0.74, **F1 0.80**, mAP 0.85, count error 0.55
- A at 1536 px: F1 0.15. C2 unchanged: F1 0.39.

**Surprise:** validation chose the 1024 model, but on test the 640 model is better. The 1024 model is unsure about small eggs: recall on eggs under 40 px is 0.47 (640 model: 0.88). Its threshold (0.5) was chosen on only 64 validation images.

**Dice (stand-in).** The labels are boxes, so the "true" egg region is the ellipse inside the true box. Dice = 2 x overlap / (area A + area B).

| Method | Found | Dice on found eggs | Dice, missed = 0 |
|---|---|---|---|
| C2 (rotated ellipse) | 36/105 | 0.84 | 0.29 |
| YOLO 640 (ellipse in box) | 93/105 | 0.85 | 0.75 |
| YOLO 1024 (ellipse in box) | 78/105 | 0.87 | 0.65 |

So when C2 finds an egg, its outline is as good as YOLO's. The problem is finding the egg.

How the GPU detections came back: the Colab browser download did not reach my PC, so Colab printed the detections as text (confidence >= 0.05, whole pixels), and they were copied with a checksum. They are in `results/cache/`.

## 9. Failure cases (pictures in `results/failures/`)

Red box = real egg, green = correct detection, magenta = false alarm. (Pictures made with C1; C2 makes the same kinds of errors.)

1. **Very small eggs** (`C_7082.jpg`, `C_6985.jpg`, `C_6837.jpg`): some eggs are only about 20-30 px long, at the bottom of the size prior. Their edge chains are too short to fit a good ellipse (`min_arc`), so they never become candidates. -> Missed eggs.
2. **Round dirt that IS an ellipse of egg size** (`C_2359.jpg`, `C_7082.jpg`, `C_393.jpg`): grey round particles with a clean oval outline. They pass the vote and the size prior, and the scorer is not always sure. This is the **main limit of a shape prior**: it cannot separate two objects that have the same shape. YOLO also uses texture and context inside the box, so it makes fewer of these errors.
3. **Different microscope / low contrast** (`C_9722.jpg`): grey, low-contrast image. The shells are too faint for Canny with my thresholds. Fixed thresholds do not fit every microscope.
4. **No egg at all** (`C_393.jpg`): an image with no egg still gets 3 false alarms from round debris.
5. **Both methods fail** (`Y_2178.jpg`): large pale eggs on a dark orange, textured background, with low contrast at the shell. And `Y_317.jpg`: two labelled eggs I can hardly see myself -> some labels may be doubtful.

What could fix them: adaptive Canny thresholds per image (e.g. from the median gradient), a second scale for small eggs (work at 2048 px), a texture descriptor (e.g. LBP / Haralick) in the scorer, and cleaning the dataset (remove stock photos, check faint labels).

---

## 10. Live demo (oral defense)

```
python scripts/demo.py data/raw/1622.jpg                       # normal run, 6-panel picture
python scripts/demo.py NEW_IMAGE.jpg --yolo                     # any new image, classical + YOLO
python scripts/demo.py NEW_IMAGE.jpg --set support_min=0.75     # stricter vote -> fewer candidates
python scripts/demo.py NEW_IMAGE.jpg --set score_min=0.5        # looser scorer -> more eggs, more false alarms
python scripts/demo.py NEW_IMAGE.jpg --set axis_min=0.1         # size prior: only big eggs
python scripts/demo.py NEW_IMAGE.jpg --set use_scorer=false score_min=0.8   # no scorer: score = support only
python scripts/demo.py NEW_IMAGE.jpg --set regions=false       # switch off the watershed candidates
```

The picture is saved in `results/demo/<name>_steps.jpg`:
1 original, 2 flat-field, 3 Canny edges, 4 all ellipse candidates (green = high support, red = low), 5 candidates kept by the scorer with their score, 6 final eggs (+ YOLO in blue).

**What to say when you change a knob:** name the step, say what the knob does, predict what will change, then run it.
