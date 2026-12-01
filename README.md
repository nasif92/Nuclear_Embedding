# Set Transformer vs MLP for nucleus classification: what we did, how the models learn, what we found

Sections 1-12 are Ki67 only; sections 13-14 extend to ER and PR and to Nuc2Vec pretraining; section 17 (2026-11-30) re-evaluates the MLP and fusion on **all classified detections** of the reference slides and looks into why centring helps so much; section 18 (2026-12-01) tests LEMON on its own (linear probe and full-dimension MLP), compares fusion on annotated regions and all detections with the same models, and records the literature check and the planned Y-shaped fusion network. Two classes (Tumor / Non Tumor). Training slides: 28 Ki67 slides. Reference (test) slides: 6 held-out slides (CIS24-000938, FHS24-019049, MIS24-007597, PLS24-009859, RDS24-012921, RVS24-009627). Experiments run 2026-11-23 to 2026-12-01.

**Read this first (correction, 2026-11-30).** The "labelled-binary" numbers for **Ki67 and ER** in sections 2, 7, 12, 13 and 16 were computed on a ~3-5k-nuclei-per-slide subset (the `annotations_and_detections-labeled-binary` folders), not on all detections. They are superseded by section 17 and must not be compared with it. The PR `lab` column in section 13 was already on the full `detections-binary` folder (its values, 88.12 and 89.25, equal the section 17 numbers). No set-transformer model has been scored on all detections yet.

---

## 1. The question

The baseline classifies each nucleus **alone**: one row of QuPath features in, one class out (an MLP). The idea taken from the CoNIC notebook was a **Set Transformer**: give the model a *group* of nuclei at once so that each nucleus can "look at" the others before deciding. A pathologist does something like this: a nucleus is judged partly by what surrounds it.

Three things could make a set model better than the MLP, and they are different claims:

1. **Neighbourhood context**: nearby nuclei carry information (tumour nuclei sit among tumour nuclei).
2. **Slide calibration**: comparing a nucleus with other nuclei *from the same slide* cancels out slide-wide shifts (stain intensity, scanner colour, staining batch).
3. **A shortcut**: something about how the groups are built tells the model the answer without it learning anything useful for deployment.

Most of the work below was about telling these apart.

---

## 2. Data: where the labels and features come from

**Detections and features.** QuPath detected every nucleus in each slide and exported a detection GeoJSON (`*-feat-no_cells.geojson.gz`) with about 108 measurements per nucleus (`all_derived` feature set): shape, size, haematoxylin/DAB optical densities, texture, and QuPath's own neighbourhood smoothing features.

**Labels.** A pathologist drew annotation polygons (Tumor / Non Tumor regions). A nucleus gets a label if its **centroid falls inside** an annotation polygon (point-in-polygon). Nuclei outside every polygon have no label. This means:

- labels are **region labels**, not per-nucleus labels: everything inside a tumour polygon is called Tumor;
- annotated regions of different classes rarely touch. In CV about 22% of held-out nuclei were within 20 µm of an annotated nucleus of the other class (assuming 0.25 µm/px), and in one fold only 0.1%.

**Joining features to labels and embeddings.** Each nucleus is identified by `subtype|wsi_name|det_index`, where `det_index` is its position in the original detection file. Features come from that row; LEMON embeddings are looked up with the same key.

**Test sets on the reference slides.**

| test set | what it is | caveat |
|---|---|---|
| Annotated reference | nuclei inside the pathologist's polygons on the 6 reference slides | region labels; the main test |
| All classified detections (section 17) | **every** detection of the 6 reference slides (Ki67 3,004,058; ER 2,817,438; PR 2,704,476), labelled Tumor / Non Tumor by an existing classifier (`detections-binary`; Ghost and BadTissue dropped) | not pathologist labels, so it measures agreement with that classifier; a different class mix from the annotated regions |
| Labelled-binary, 3k subset (sections 7, 12, 13, 16; **Ki67 and ER only**) | ~3-5k nuclei per slide from the `annotations_and_detections-labeled-binary` folders | **superseded**: a ~5% subset, not full slides; not comparable with all detections |

**Feature scaling.** Every feature is z-scored with the **training** mean and standard deviation, then clipped to ±20. Missing values are filled with the training median. The reference slides never contribute to any statistic.

**Outlier slides.** FHS24-019049 and PLS24-009859 behave very differently from the rest, so every table reports results with and without them.

---

## 3. The baseline MLP (`train.py`)

### Architecture

```
108 features → [Linear → BatchNorm → ReLU → Dropout 0.5] × 5 (96, 48, 24, 12, 6 units) → Linear → 2 logits
```

Each nucleus is processed independently. Nothing about its neighbours enters the model except what QuPath already put in the features.

### How it learns

- **Loss:** cross-entropy between the 2 logits and the true class. For one nucleus with predicted probability *p* for its true class, loss = −log *p*. Confident and right → near 0; confident and wrong → large.
- **Class imbalance:** handled by **weighted sampling**. Each training nucleus is drawn with probability ∝ 1 / (count of its class)^0.5, so the rarer class is seen more often, but not fully balanced (power 0.5 is a compromise between "as in the data" (0) and "fully balanced" (1)).
- **Optimiser:** Adam, learning rate 1e-4, weight decay 1e-3, batch 10,000 nuclei, 200 epochs, cosine learning-rate decay to zero, gradient clipping at norm 5.
- **Model selection:** none. The **final epoch** is kept, so the reference slides never influence training. This is the rule for every model here.

---

## 4. The Set Transformer

### 4.1 Core idea: attention over a set

A **set** is a group of nuclei with no order. Each nucleus is first turned into a 64-number vector (its *embedding*). Then **self-attention** lets every nucleus update its vector using a weighted mix of all the others' vectors:

1. Each nucleus produces a *query* ("what am I looking for?"), a *key* ("what do I contain?") and a *value* ("what do I pass on?"), each a linear projection of its embedding.
2. Nucleus *i* scores every nucleus *j* by how well *i*'s query matches *j*'s key (dot product, scaled, softmaxed). These scores are the **attention weights**; they sum to 1.
3. Nucleus *i*'s update is the attention-weighted sum of the values.

With **4 heads**, this happens 4 times in parallel with different projections, so the model can attend for different reasons (e.g. "similar stain" and "similar size").

Two properties matter:

- **Permutation equivariance.** Shuffling the nuclei in a set shuffles the outputs the same way. There is no position input: the model does not know where nuclei are, only *which nuclei are in the same set*.
- **Padding mask.** Sets have up to N nuclei; short sets are padded. The mask stops attention to padding and the loss ignores padded slots.

### 4.2 Architecture (port of the notebook's `NucleusSetTransformer`)

```
features (d) → Linear(d→64) → GELU                         # per-nucleus embedding
→ SetBlock × 2:                                            # pre-norm transformer block
     x = x + MultiheadAttention(LayerNorm(x))              # 4 heads, dropout 0.1
     x = x + FeedForward(LayerNorm(x))                     # 64 → 128 → GELU → 64
→ LayerNorm → Linear(64→2)                                 # a prediction for EVERY nucleus in the set
```

About 74k parameters. The "+ x" terms are **residual connections**: each block adds a correction to the nucleus's own representation instead of replacing it, so a nucleus can always fall back on its own features.

### 4.3 How the sets are formed

Two versions were tried.

**(a) Per-nucleus sets (`train_set.py`, first attempt).** For each nucleus, the set is that nucleus plus its K nearest annotated neighbours; only the centre nucleus's prediction is used. This did **not** beat the MLP, nor its own controls (K = 0, shuffled neighbours), so it was dropped. The user also pointed out that it wasn't really the notebook's model.

**(b) Partition sets (`train_partition.py`, the notebook's design).** Each slide's annotated nuclei are split into **non-overlapping, spatially compact groups** of at most N nuclei:

- `kd_groups`: recursively cut the point cloud at the median along its wider axis until every piece has ≤ N nuclei. Only centroids are used, never labels.
- Every epoch the coordinates are **randomly rotated** before cutting, so group borders move and the model sees each nucleus with different neighbours.
- The whole group goes through the model at once and **every** nucleus in it gets a prediction and a loss.
- At test time, predictions can be averaged over several rotated partitions (`--tta`; not used in the reported runs, i.e. 1 partition).

### 4.4 How it learns

- **Loss:** cross-entropy over **every real nucleus in every set**, padding ignored (`ignore_index = -100`).
- **Class imbalance:** handled by **class weights in the loss** (weight ∝ 1/count^0.5, normalised to mean 1), not by weighted sampling as in the MLP. Same strength of correction, different mechanism. This is a small difference between the two pipelines to remember when comparing them.
- **Batches:** `--batch_sets` groups per step, chosen as 3072 / N so every model sees about 3,072 nuclei per step regardless of set size (otherwise size 1 would take far more, far smaller steps).
- **Optimiser:** AdamW, learning rate 3e-4, weight decay 1e-3, 5-epoch linear warm-up then cosine decay, 100 epochs, gradient clipping at 5. Final epoch kept.

### 4.5 Controls (same script, one thing changed)

| control | what changes | what it isolates |
|---|---|---|
| `--set_size 1` | every nucleus alone | the transformer layers/optimiser without any context |
| `--shuffle_sets` | groups are random nuclei from the **same slide**, not neighbours | spatial neighbourhood vs "other nuclei from this slide" |
| MLP | different model entirely | the reference everyone must beat |

All configurations were run with **3 seeds** (42, 43, 44). Comparisons are **paired**: same seed against same seed, then averaged, which removes some run-to-run noise. "Slides better" counts on how many of the 6 reference slides the config beat the reference on average.

### 4.6 Context from all detections (`train_context.py`)

Annotated nuclei sit inside polygons, so annotated-only sets are unrealistically clean. At deployment, a set would contain **every** detection in an area. So a second script loads all detections within 100 µm of annotated nuclei, builds sets from all of them, and computes the loss **only on annotated nuclei** (unlabelled ones provide context only, label −100). QuPath features only: context detections have no LEMON embeddings.

---

## 5. The "annotation layout leak" (why annotated-only sets are suspicious)

Annotations are drawn as regions, so a spatial group of annotated nuclei is almost always **all one class**. A set model can then learn "decide for the whole group", e.g. pool evidence from 48 nuclei and give them all the majority answer. That is a strong signal **only because the groups were cut from label-homogeneous regions**. Also, the edge of an annotated region is where context ends, which itself carries information. Neither exists in a real slide, where a group may straddle tumour and stroma and unannotated nuclei fill the gaps.

So: a gain with annotated-only sets that disappears with all-detection context is probably this shortcut. This is a hypothesis, not proven: one diagnostic (mixed vs pure groups, section 7) did not behave as the shortcut would predict.

---

## 6. Tuning the set size with cross-validation

To pick N without touching the reference slides, the 28 training slides were split into **5 folds by slide** (fixed shuffle). For each fold: train on 4/5 of the slides, score the held-out 1/5. The summary averages per-slide accuracy over all 28 held-out slides (seed 42, annotated-only partition model).

| set size | CV slide-mean | fold sd | near other class | far from other class |
|---|---|---|---|---|
| 1 | 85.14 | 6.24 | 71.0 | 86.3 |
| 8 | 87.48 | 6.09 | 67.6 | 88.0 |
| 16 | 88.49 | 5.95 | 71.2 | 88.8 |
| **32** | **90.35** | 4.72 | 72.7 | 89.6 |
| 48 | 90.12 | 5.98 | 74.6 | 89.7 |
| 96 | 89.78 | 5.86 | 77.8 | 90.2 |

- "Near other class" = within 20 µm of an annotated nucleus of the other class (about 22% of held-out nuclei on average). That is the tumour-next-to-stroma case. It is much harder (68–78%) than the interior (86–90%).
- Context helps up to ~32, then flattens. 32, 48, 96 are a tie given fold sd of 5–6 points. **32 was chosen in advance** as the cheapest.
- Training-slide CV scores (~90%) are far above reference-slide scores (~80–86%). That gap between training slides and reference slides is bigger than any model difference in this document.

---

## 7. Results on the reference slides

Annotated reference, slide-mean accuracy %, mean ± sd over 3 seeds.

| config | what it is | all slides | w/o FHS+PLS | paired vs MLP | slides better |
|---|---|---|---|---|---|
| mlp | baseline | 83.06 ± 0.37 | 87.33 | n/a | n/a |
| set_ctx0 / set_ctx32 | per-nucleus sets, K = 0 / 32 | 82.64 / 83.14 | 84.95 / 85.34 | −0.42 / +0.08 | 2/6 |
| part_set1 | partition, size 1 (no context) | 80.89 ± 0.75 | 83.92 | −2.17 | 1/6 |
| **part_set32** | partition, size 32 (CV choice) | **83.03 ± 0.56** | 85.35 | **−0.03** | 2/6 |
| part_set48 | partition, size 48 | 84.38 ± 0.56 | 86.92 | +1.32 | 4/6 |
| part_shuffle48 | random same-slide groups of 48 | **86.39 ± 1.33** | 87.92 | **+3.33** | 5/6 |
| ctx_set1 | all-detection context, size 1 | 81.52 ± 0.42 | 84.23 | −1.54 | 1/6 |
| ctx_set48 | all-detection context, size 48 | 81.31 ± 0.78 | 83.27 | −1.75 | 1/6 |
| ctx_shuffle48 | all-detection, random groups | 83.91 ± 1.06 | 85.04 | +0.85 | 3/6 |
| mlp_sncenter | MLP + per-slide centring | 85.73 ± 0.04 | 86.70 | +2.67 | 4/6 |
| mlp_snz | MLP + per-slide z-score | 85.79 ± 0.13 | 87.50 | +2.74 | 3/6 |
| fus_mlp | MLP, QuPath + LEMON (PCA 64) | 84.15 ± 0.26 | 87.29 | +1.09 | 5/6 |
| pfus_set1 | partition size 1, fusion | 82.28 ± 0.27 | 84.37 | −0.78 | 2/6 |
| pfus_set32 | partition size 32, fusion | 83.93 ± 1.07 | 85.53 | +0.87 | 5/6 |
| pfus_shuf48 | random groups 48, fusion | 84.47 ± 0.31 | 85.92 | +1.42 | 4/6 |

Labelled-binary, **3k subset, Ki67** (superseded, see section 17; where available): MLP 87.26, part_set32 87.19, part_set48 88.83, part_shuffle48 89.54, mlp_sncenter 84.03, mlp_snz 85.12. Fusion runs have no labelled-binary score (no LEMON embeddings for those nuclei).

### What each comparison says

1. **Context vs no context (same network).** part_set32 beats part_set1 by +2.1 on 5/6 slides. Inside the set model, seeing other nuclei clearly helps.
2. **The set model vs the MLP.** The CV-chosen size 32 only **ties** the MLP (−0.03), and is ~2 points worse without the outlier slides. The set network's size-1 version is 2 points *below* the MLP, so the context gain is mostly making up for a weaker per-nucleus model.
3. **CV did not predict the reference ranking.** CV said 32 ≈ 48; on the reference slides 48 is 1.35 ahead. Choosing 48 now would be choosing on the test set, so 32 stands.
4. **Random groups beat spatial groups.** part_shuffle48 (86.4) > part_set48 (84.4) > MLP (83.1). If neighbourhood context were the source, spatial groups should win. They don't. Mixed-label spatial groups also scored *higher* than pure ones in CV (92 vs 88), which doesn't fit the layout-leak story either, so that story is not settled for annotated-only sets.
5. **All-detection context removes the spatial gain.** ctx_set48 ≈ ctx_set1 (81.3 vs 81.5). With realistic context, spatial sets add nothing.
6. **Slide normalisation explains most of the random-group gain.** An MLP whose features are centred on each slide's own mean gets +2.7 of the +3.3 points that random same-slide groups give. The remaining −0.6 gap swings from +1.0 to −1.9 across seeds, so it may be noise.
7. **But naive slide normalisation is fragile.** On labelled-binary (3k subset) it *hurts* (87.3 → 84.0), with RDS falling 95.6 → 65.9. The slide statistics were computed from whichever nuclei were being scored, and the labelled-binary nuclei have a different class mix, so the "slide mean" moves and the correction is wrong. The set model does not suffer this (89.5 on labelled-binary): attention compares nuclei to each other instead of subtracting a fixed mean.
8. **The slide-normalisation gain is concentrated.** PLS 81 → 98, MIS 88 → 94, CIS 91 → 94; RDS and RVS get worse. Without FHS and PLS it is roughly level with the MLP.
9. **LEMON (fusion).** LEMON gives the MLP about +1.1 (5/6 slides, but level without the outlier slides). It does **not** stack with set context: pfus_shuf48 is 1.9 below part_shuffle48. RDS gets worse under fusion in the set models (66.8–71 vs ~75).

---

## 8. Why random same-slide groups help: the calibration explanation

Every slide is stained and scanned a little differently. A darker slide shifts *all* its nuclei's optical-density features in the same direction. The MLP z-scores with training statistics, so a reference slide that is darker than any training slide looks unfamiliar.

A set of nuclei **from the same slide** lets attention compute things like "this nucleus is darker and larger than the others in my set". That relative judgement is the same whether the whole slide is dark or light. In effect, the set model learns **slide-relative features**. Per-slide centring does the same thing by hand, which is why it recovers most of the gain.

This is the key distinction for the thesis: "set context from neighbouring nuclei helps" is **not** supported by these results; "features expressed relative to their own slide help" **is** supported on the annotated reference slides.

---

## 9. Mistakes and corrections along the way

- The labelled-binary test was first described as containing every detection. It doesn't (~3k nuclei per slide), so it can't be used as a leak check. **Corrected 2026-11-30:** for Ki67 and ER the folder used was a ~5% subset; for PR it was already the full `detections-binary` folder. All three stains now use the full folders (section 17).
- Early slide-level differences (PLS, RDS) were attributed to context; the K = 0 control showed the same shifts came from architecture/optimiser.
- The first size-1 control was not batch-matched (64 vs 3,072 nuclei per step); fixed with `--batch_sets 3072/N`.
- A monitoring run held out 5 training slides and was briefly compared with full-data runs; a full-data rerun replaced it.
- The "near %" column was claimed added before it was; then 0.22 was misread as 0.22% instead of 22%.
- Run commands contained `--tta` without a value and `COMMON="..."` as a literal placeholder; both made runs fail instantly (no results affected).
- Fusion first crashed because labelled-binary nuclei have no LEMON embeddings; fusion runs use `--no_labelled`.
- `summarize.py` crashed with a division by zero for configs missing labelled-binary results; fixed.
- 2026-11-30: ER all-detection scoring briefly had 7 slides because a duplicate `...-cls.svs` detection file for CIS24-000938 was loaded; it is now excluded in `load_reference_labelled`.
- 2026-11-30: a statement that centring "does not change" the set model was wrong. Centring changes it on Ki67 (`shuf48` 85.74 → `shuf48_norm` 87.82), though by less than for the MLP (section 13).
- 2026-12-01: in discussion, the LEMON-only linear probe was first compared with `lem_mlp` as if both used the same input; `lem_mlp` most likely used PCA-64 (section 15.1), so the like-for-like MLP on the full 768 dimensions was run (section 18). A table also briefly mixed the PCA-64 `fus_mlp` numbers (section 13) with two-scale fusion numbers; section 18.5 gives the two-scale numbers for all three stains.

---

## 10. Where this leaves the project

| claim | status |
|---|---|
| Spatial neighbourhood context beats the MLP | **Not supported.** CV-chosen size ties the MLP; all-detection context gives no gain. |
| Same-slide sets help | Supported on annotated reference (+3.3, 5/6 slides) |
| That help is mostly slide calibration | Supported: per-slide centring recovers +2.7 |
| Naive per-slide normalisation is deployable | **No.** It depends on which nuclei are scored; it breaks labelled-binary |
| LEMON improves the MLP | Small (+1.1), driven by the outlier slides |
| LEMON improves the set model | No |

Caveats: 6 reference slides, 3 seeds, Ki67 only. Region labels, not per-nucleus labels. Training-slide CV and reference slides disagree by ~5–10 points, so there is a distribution gap between them that none of these models closes.

### Open next steps

1. **Whole-slide normalisation statistics** (`--slide_norm_stats all`): compute each slide's mean/sd from *all* its detections, not the scored nuclei. Independent of annotations and class mix, and available at deployment. If an MLP with this matches part_shuffle48 on both test sets, it is the simplest deployable model.
2. If whole-slide normalisation fails, the same-slide set model (part_shuffle48) is the robust option, since it held up on labelled-binary.
3. LEMON for labelled-binary and context detections would need a new manifest and extraction run; only worth it if fusion is kept. (Done for all labelled detections on 2026-11-30, section 17.)
4. ER and PR: now being tested, see section 13.

---

## 11. Files

| file | purpose |
|---|---|
| `train.py` | MLP; `--input qupath/lemon/fusion`, `--slide_norm none/center/z`, `--slide_norm_stats scored/all`, `--save_pred` (labelled predictions as CSV) |
| `set_transformers/train_set.py` | per-nucleus K-neighbour sets (first attempt) |
| `set_transformers/train_partition.py` | notebook-style partition Set Transformer; CV, fusion, controls |
| `set_transformers/train_context.py` | all-detection context, loss on annotated nuclei only |
| `set_transformers/summarize.py` | reference-slide tables and paired deltas from `runs/logs` |
| `set_transformers/tune_summary.py` | CV tables from `runs/tune` |
| `set_transformers/run_compare.sh` | resumable runner: every config x stain x (5 CV folds + reference seeds) |
| `set_transformers/compare_all.py` | CV + reference tables per stain, paired deltas vs `mlp`, ALL STAINS table (`--per_slide`) |
| `slide_stats.py` | whole-slide per-feature mean/sd from the full detection GeoJSON (cached) |
| `export_geojson.py` | writes classified copies of a detection GeoJSON from a prediction CSV (uncentred / centred / match-mismatch layers) for viewing in QuPath |
| LEMON linear probe (section 18) | run as an inline `python3` script (scikit-learn logistic regression), not saved as a file; logs `runs/lr_lemon_<stain>.log` |
| `nuc2vec/` | contrastive nucleus pretraining, see section 14 |

---

## 12. Update (2026-11-26): whole-slide normalisation

`train.py --slide_norm center|z --slide_norm_stats all` takes each slide's per-feature mean (and sd) from **every detection in the slide's QuPath export**, not from the scored nuclei. No labels used; the same statistics apply to both test sets. MLP, QuPath features, 3 seeds.

| config | annotated, all | annotated w/o FHS+PLS | labelled-binary (3k subset), all | labelled w/o FHS+PLS |
|---|---|---|---|---|
| mlp | 83.06 | 87.33 | 87.26 | 92.37 |
| part_shuffle48 | 86.39 | 87.92 | 89.54 | 92.46 |
| mlp_sncenter (scored-nuclei stats) | 85.73 | 86.70 | 84.03 | 84.78 |
| **mlp_snallcenter (whole-slide mean)** | **87.29 ± 0.26** | **88.60** | **91.25 ± 0.37** | **94.77** |
| mlp_snallz (whole-slide mean and sd) | 85.01 | 86.54 | 81.47 | 81.46 |

*The labelled-binary columns are the ~3k-nuclei subset. On all detections (section 17) the same MLP scores 76.42 uncentred and 83.48 centred.*

- Whole-slide **centring** is the best model so far on both test sets: +4.2 over the MLP on the annotated reference (better on 4/6 slides), +0.9 over part_shuffle48, and +4.0 over the MLP on labelled-binary (3k subset).
- The labelled-binary failure of scored-nuclei normalisation is fixed (RDS 65.9 → 96.0), which supports the explanation that the earlier statistics came from unrepresentative subsets.
- Dividing by the whole-slide sd hurts badly (RDS labelled-binary 43.9). The whole-slide spread is probably inflated by non-nucleus or atypical detections on some slides; the mean shift is the useful part.
- RVS is slightly worse with centring on both test sets (annotated 90.9 → 87.7, labelled 93.0 → 91.9).
- Caveat: `center` vs `z` was chosen after seeing Ki67 reference results, so this needs confirmation on data not used for that choice (ER and PR, or training-slide CV).

Current best candidate: **QuPath-feature MLP with whole-slide feature centring.** It needs no set model and no LEMON.

---

## 13. Update (2026-11-26): all models on CV and reference, per stain

Every model is scored two ways per stain: **5-fold slide-level CV on the training slides** (seed 42; ER 30 slides, Ki67 and PR 28) and the **6 annotated reference slides** (3 seeds, 42-44). `lab` is the labelled-binary reference set (not available for fusion runs). **Correction 2026-11-30:** for Ki67 and ER the `lab` columns below are the ~3-5k subset and are superseded by section 17; for PR they are already the full detections (88.12 / 89.25). "better" counts slides where the config beat `mlp` (CV: held-out training slides; ref: the 6 reference slides). `_norm` = whole-slide centring (`--slide_norm center --slide_norm_stats all`); `fus_` = QuPath + LEMON PCA fusion. Runner: `run_compare.sh`; summary: `compare_all.py --per_slide`.

Reading guide: differences below about 0.5-1 point on the reference slides are within seed sd (0.1-1.2) and slide-to-slide variation with only 6 slides, so the "better" counts are more informative than the means. Ki67 `set1` has only 2 of 3 reference seeds: the redo was stopped, so that row is a 2-seed mean.

### ER

| config | architecture | centring | LEMON | CV | CV vs mlp | CV better | ref | ref vs mlp | ref better | lab (3k subset) | lab vs mlp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | MLP | no | no | 90.56 | +0.00 | - | 95.84 | +0.00 | - | 84.72 | +0.00 |
| mlp_norm | MLP | yes | no | 94.14 | +3.58 | 17/30 | 95.59 | -0.25 | 3/6 | 81.82 | -2.90 |
| set1 | set size 1 | no | no | 87.21 | -3.35 | 8/30 | 94.10 | -1.74 | 1/6 | 83.53 | -1.19 |
| set32 | set 32, spatial | no | no | 91.00 | +0.44 | 25/30 | 92.12 | -3.72 | 1/6 | 88.45 | +3.73 |
| shuf48 | 48 random same-slide | no | no | 92.12 | +1.56 | 19/30 | 94.64 | -1.20 | 1/6 | 83.21 | -1.51 |
| set1_norm | set size 1 | yes | no | 93.64 | +3.08 | 17/30 | 95.48 | -0.36 | 2/6 | 79.92 | -4.80 |
| set32_norm | set 32, spatial | yes | no | 95.20 | +4.64 | 25/30 | 94.47 | -1.37 | 2/6 | 80.91 | -3.81 |
| shuf48_norm | 48 random same-slide | yes | no | 93.73 | +3.17 | 20/30 | 96.54 | +0.70 | 5/6 | 83.56 | -1.16 |
| fus_mlp | MLP | no | yes | 90.92 | +0.36 | 14/30 | 95.56 | -0.28 | 3/6 | - | - |
| fus_mlp_norm | MLP | yes | yes | 94.18 | +3.62 | 17/30 | 95.42 | -0.42 | 2/6 | - | - |
| fus_set32 | set 32, spatial | no | yes | 90.61 | +0.05 | 25/30 | 91.84 | -4.00 | 0/6 | - | - |
| fus_set32_norm | set 32, spatial | yes | yes | 93.94 | +3.38 | 23/30 | 94.03 | -1.81 | 1/6 | - | - |

**ER: effect of each ingredient, change in reference accuracy (CV change in brackets)**

| architecture | vs MLP | + centring (vs same arch.) | + LEMON (vs same arch.) | + centring and LEMON (vs same arch. without either) |
|---|---|---|---|---|
| mlp | - | -0.25 (+3.58) | -0.28 (+0.36) | -0.42 (+3.62) |
| set1 | -1.74 (-3.35) | +1.38 (+6.43) | not run | not run |
| set32 | -3.72 (+0.44) | +2.35 (+4.20) | -0.28 (-0.39) | +1.91 (+2.94) |
| shuf48 | -1.20 (+1.56) | +1.90 (+1.61) | not run | not run |

**ER findings.**
- Architecture (no centring): nothing beats the MLP on the reference slides (`shuf48` -1.2, `set1` -1.7, `set32` -3.7). In CV `set32` is +0.4 and `shuf48` +1.6, but `set32` is better on only 1/6 reference slides.
- Centring: large CV gain for every architecture (MLP +3.6, set1 +6.4, set32 +4.2, shuf48 +1.6). On the reference slides it is flat for the MLP (-0.25), and it lifts `shuf48` from -1.2 to +0.7 vs the MLP (5/6 slides): `shuf48_norm` is the only model above the MLP.
- Fusion: no help. MLP -0.3 on reference (+0.4 CV); `set32` -0.3 and `set32_norm` -0.4. LEMON is not useful for ER here.
- Labelled-binary (3k subset, superseded): centring hurts (`mlp_norm` -2.9; `set32_norm` is 7.5 below `set32`). `set32` alone has a large seed sd (4.4). On all detections (6 slides) the MLP goes 90.28 → 89.40 with centring (-0.9, section 17).
- Ceiling: the MLP is already at 95.8 on the reference slides.

### Ki67

| config | architecture | centring | LEMON | CV | CV vs mlp | CV better | ref | ref vs mlp | ref better | lab (3k subset) | lab vs mlp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | MLP | no | no | 84.65 | +0.00 | - | 83.06 | +0.00 | - | 87.26 | +0.00 |
| mlp_norm | MLP | yes | no | 85.07 | +0.42 | 16/28 | 87.29 | +4.23 | 4/6 | 91.25 | +3.99 |
| set1 | set size 1 | no | no | 85.14 | +0.49 | 10/28 | 81.92 | -1.14 | 1/6 | 86.92 | -0.34 |
| set32 | set 32, spatial | no | no | 90.35 | +5.70 | 25/28 | 83.03 | -0.03 | 2/6 | 87.19 | -0.07 |
| shuf48 | 48 random same-slide | no | no | 87.93 | +3.28 | 18/28 | 85.74 | +2.68 | 5/6 | 89.22 | +1.96 |
| set1_norm | set size 1 | yes | no | 83.58 | -1.07 | 18/28 | 87.01 | +3.95 | 4/6 | 91.13 | +3.87 |
| set32_norm | set 32, spatial | yes | no | 88.31 | +3.66 | 22/28 | 86.74 | +3.68 | 3/6 | 89.91 | +2.65 |
| shuf48_norm | 48 random same-slide | yes | no | 87.97 | +3.32 | 19/28 | 87.82 | +4.76 | 5/6 | 91.12 | +3.86 |
| fus_mlp | MLP | no | yes | 86.64 | +1.99 | 21/28 | 84.15 | +1.09 | 5/6 | - | - |
| fus_mlp_norm | MLP | yes | yes | 88.33 | +3.68 | 18/28 | 87.84 | +4.78 | 4/6 | - | - |
| fus_set32 | set 32, spatial | no | yes | 91.73 | +7.08 | 25/28 | 83.93 | +0.87 | 5/6 | - | - |
| fus_set32_norm | set 32, spatial | yes | yes | 91.00 | +6.35 | 22/28 | 87.28 | +4.22 | 5/6 | - | - |

**Ki67: effect of each ingredient, change in reference accuracy (CV change in brackets)**

| architecture | vs MLP | + centring (vs same arch.) | + LEMON (vs same arch.) | + centring and LEMON (vs same arch. without either) |
|---|---|---|---|---|
| mlp | - | +4.23 (+0.42) | +1.09 (+1.99) | +4.78 (+3.68) |
| set1 | -1.14 (+0.49) | +5.09 (-1.56) | not run | not run |
| set32 | -0.03 (+5.70) | +3.71 (-2.04) | +0.90 (+1.38) | +4.25 (+0.65) |
| shuf48 | +2.68 (+3.28) | +2.08 (+0.04) | not run | not run |

**Ki67 findings.**
- Architecture (no centring): `shuf48` is the only gain on the reference slides (+2.7, 5/6). `set32` ties the MLP (-0.03) although it is +5.7 in CV, and `set1` is below (-1.3). The CV gain of `set32` does not transfer.
- Centring: the largest effect in any stain. MLP +4.2 (4/6), set1 +5.1, set32 +3.7, shuf48 +2.1. After centring the architectures sit within 86.7-87.8, so most of the set-model gain was slide calibration (section 8).
- Fusion: +1.1 for the MLP and +0.9 for `set32` without centring; with centring it adds only about +0.5 (`fus_mlp_norm` +0.55 over `mlp_norm`, `fus_set32_norm` +0.54 over `set32_norm`), so LEMON largely overlaps with what centring provides.
- Labelled-binary (3k subset, superseded): centring helps (+4.0 for the MLP). On all detections the gain is +7.1 (section 17).
- Provisional: `set1` reference has 2 of 3 seeds.

### PR

| config | architecture | centring | LEMON | CV | CV vs mlp | CV better | ref | ref vs mlp | ref better | lab (all detections) | lab vs mlp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | MLP | no | no | 84.69 | +0.00 | - | 92.90 | +0.00 | - | 88.12 | +0.00 |
| mlp_norm | MLP | yes | no | 90.62 | +5.93 | 19/28 | 92.95 | +0.05 | 4/6 | 89.25 | +1.13 |
| set1 | set size 1 | no | no | 86.04 | +1.35 | 12/28 | 90.57 | -2.33 | 2/6 | 85.72 | -2.40 |
| set32 | set 32, spatial | no | no | 90.77 | +6.08 | 23/28 | 92.02 | -0.88 | 4/6 | 83.58 | -4.54 |
| shuf48 | 48 random same-slide | no | no | 85.62 | +0.93 | 16/28 | 93.55 | +0.65 | 3/6 | 87.65 | -0.47 |
| set1_norm | set size 1 | yes | no | 90.17 | +5.48 | 16/28 | 89.09 | -3.81 | 3/6 | 87.11 | -1.01 |
| set32_norm | set 32, spatial | yes | no | 93.44 | +8.75 | 22/28 | 90.46 | -2.44 | 4/6 | 86.07 | -2.05 |
| shuf48_norm | 48 random same-slide | yes | no | 89.23 | +4.54 | 17/28 | 93.27 | +0.37 | 4/6 | 88.37 | +0.25 |
| fus_mlp | MLP | no | yes | 87.07 | +2.38 | 18/28 | 93.43 | +0.53 | 3/6 | - | - |
| fus_mlp_norm | MLP | yes | yes | 91.63 | +6.94 | 19/28 | 93.96 | +1.06 | 5/6 | - | - |
| fus_set32 | set 32, spatial | no | yes | 92.92 | +8.23 | 22/28 | 94.39 | +1.49 | 5/6 | - | - |
| fus_set32_norm | set 32, spatial | yes | yes | 94.91 | +10.22 | 25/28 | 95.09 | +2.19 | 5/6 | - | - |

**PR: effect of each ingredient, change in reference accuracy (CV change in brackets)**

| architecture | vs MLP | + centring (vs same arch.) | + LEMON (vs same arch.) | + centring and LEMON (vs same arch. without either) |
|---|---|---|---|---|
| mlp | - | +0.05 (+5.93) | +0.53 (+2.38) | +1.06 (+6.94) |
| set1 | -2.33 (+1.35) | -1.48 (+4.13) | not run | not run |
| set32 | -0.88 (+6.08) | -1.56 (+2.67) | +2.37 (+2.15) | +3.07 (+4.14) |
| shuf48 | +0.65 (+0.93) | -0.28 (+3.61) | not run | not run |

**PR findings.**
- Architecture (no centring): `shuf48` +0.65 (3/6), `set32` -0.9, `set1` -2.3. Nothing is clearly better than the MLP.
- Centring: CV gain for the MLP (+5.9), set1 (+4.1), set32 (+2.7) and shuf48 (+3.6), but on the reference slides it is flat for the MLP (+0.05) and negative for `set1` (-1.5) and `set32` (-1.6). It does not help on the reference slides here.
- Fusion: the only stain where LEMON clearly helps. MLP +0.5 (+1.0 with centring), `set32` +2.4 (5/6 slides). `fus_set32_norm` is best at 95.09 (+2.2 vs MLP, 5/6) and also best in CV (94.91).
- Labelled-binary (all detections for PR): everything is within about 2.5 points of the MLP except `set32` (-4.5).

### Across stains

- **Centring:** helps in CV for every architecture on ER and PR; on Ki67 it helps the MLP only slightly (+0.4), is neutral for `shuf48`, and hurts `set1` (-1.6) and `set32` (-2.0) in CV. On the reference slides it helps clearly only on Ki67. Treat it as stain-dependent and keep the non-centred model as the comparison.
- **Set architecture:** `set32` is the best CV architecture on Ki67 and PR but never clearly beats the MLP on the reference slides. `shuf48` is the only architecture above the MLP on the reference slides in Ki67 (+2.7), and in ER and PR after centring or fusion it is level with or slightly above.
- **Fusion:** useful on PR (strongest with `set32`), small on Ki67 and gone once centring is on, absent on ER.
- **Labelled-binary** partly reflects an existing classifier's own calls, so the annotated reference is primary.


---

## 14. Nuc2Vec-style contrastive pretraining (first round, 2026-11-27)

**Motivation.** Abhineet Singh suggested pretraining nucleus embeddings contrastively (Nuc2Vec, Feng et al., MIDL 2021) instead of relying on LEMON, then using them with the MLP or set model.

**What the paper does.** MoCo-v2-style contrastive learning on H&E nuclei with alignment + uniformity losses (Wang & Isola); ResNet34 -> 512 -> 128-d; 128x128 patches at 40x; augmentations including background replacement; evaluation is qualitative (nearest neighbours vs 27 handcrafted features, Ward + HDBSCAN cluster montages, cluster composition entropy, kNN assignment).

**Our adaptation (`LEMON/nuc2vec/`).**

| aspect | choice |
|---|---|
| data | IHC patches, 176 px stored at 0.25 um/px, model sees the central 128 px |
| sampling | detections within 100 um of annotated nuclei in **training** slides, up to 3,500 per slide, labels unused; reference slides are never used |
| balance | not class-balanced (random draw; labels unused). Revisit after clustering if Non Tumor clusters are tiny |
| encoder | ImageNet-init ResNet34 -> 512 -> 128-d, L2-normalised |
| loss | alignment + uniformity, uniformity within the mini-batch (no momentum queue) |
| augmentation | GPU: background paste from another patch of the same slide, rotation/flip/zoom, colour jitter, blur. Colour jitter (brightness, contrast, saturation, hue) was cut from the paper's 0.4/0.4/0.4/0.1 to 0.3/0.3/0.3/0.03 after the first augmentation grid showed hue shifts turning brown DAB olive/red (in IHC the brown vs blue contrast is the signal) |
| background replacement | `--bg_mode box` (default, paper-like): keep a square of side 1.15 x QuPath max diameter. `--bg_mode mask`: keep the nucleus polygon from the detection GeoJSON (`masks.py`), grown 2 px with a 1 px soft edge. Run both and compare |
| variants | pooled encoder over all stains (`n2v_*`) and per-stain encoders (`n2vs_*`) |
| diagnostics | top-1 retrieval of the positive pair in training logs; `probe.py` slide-identity linear probe |

**Pipeline.** `prepare_pretrain.py` (caches patches) -> `pretrain.py` (check `aug_check.png` first) -> `embed.py` (embeds every nucleus in the LEMON manifest) -> `cluster.py` (paper Figs 3-4: dendrogram, HDBSCAN montages, lowest-slide-entropy clusters, `clusters.csv`; labels used for evaluation only) and `neighbours.py` (paper Fig 2 plus same-label@k and same-slide@k) -> `run_compare.sh` with `n2v_*`, `n2vs_*`, `lem_*` configs (MLP, shuf48, fusion, fusion + whole-slide normalisation).

**Pretraining runs.**
- **Box** (`runs/pooled`, pooled over Ki67, ER, PR, 30 epochs, batch 256, about 1,930 nuclei/s): top-1 retrieval 0.686 after epoch 1, 0.93 by epoch 5, 0.972 at the end (chance 0.004); alignment 0.49 -> 0.10; uniformity about -3.93. Top-1 only shows instance discrimination inside a batch and can be solved with slide cues, so it says little about usefulness.
- **Mask** (`runs/pooled_mask`, `--bg_mode mask --mask_dilate 2`): same settings. Its augmentation grid showed the polygons lining up with the nuclei; very faint nuclei leave almost empty views.
- Embeddings: box encoder for all stains (`embeddings/nuc2vec_all_embeddings.npz`, 514,801 x 128) and Ki67 (`nuc2vec_Ki67_embeddings.npz`); mask encoder for Ki67 only (`nuc2vec_pooled_Ki67_mask.npz`, 200,768 x 128).

### 14.1 Label-free diagnostics (Ki67)

| test | QuPath (`all_derived`, z-scored) | LEMON | Nuc2Vec box | Nuc2Vec mask | reference |
|---|---|---|---|---|---|
| slide-identity linear probe (lower = less slide signal) | - | 0.258 | 0.166 | 0.162 | chance 0.036 |
| same-label@k, any slide | 0.889 | 0.777 | 0.763 | 0.746 | - |
| same-label@k, neighbours from other slides only | 0.827 | 0.752 | 0.737 | 0.725 | base rate 0.509 |
| Ward 11-branch label purity | - | - | 0.663 | 0.599 | majority baseline 0.558 |

- Nuc2Vec carries less slide identity than LEMON, but its neighbours agree on the label less often than QuPath's or LEMON's, including across slides. Box is ahead of mask on every test.
- Clustering (paper Figs 3-4): HDBSCAN leaves most nuclei unclustered (box: 3 clusters, 91.5% noise, purity 0.676, NMI 0.127; mask: 2 clusters, Ward NMI 0.033). On the pooled encoder the Ward branches split mainly by stain type (Ki67 vs ER/PR), not by Tumor vs Non Tumor.
- Nearest-neighbour montage (`figs/nn_Ki67.png`): QuPath neighbours match the query nucleus in darkness, size and isolation; LEMON and both Nuc2Vec encoders match the surrounding tissue (crowding, stroma) and less often the nucleus's stain colour or size. The mask encoder's neighbours for an isolated nucleus were mostly dense lymphocyte-like fields.
- Likely cause: the augmentations make the encoder invariant to exactly the cues QuPath uses. Random zoom down to 0.5 (up to 2x magnification) removes nucleus size, and brightness/contrast jitter of 30% weakens stain intensity. Background replacement only happens in training, so at embedding time the encoder still sees the real neighbourhood.

### 14.2 Downstream classification (box encoder, pooled, `n2v_*` configs)

Run with `run_compare.sh`, `EXTRA="--no_labelled"` (labelled-binary nuclei have no Nuc2Vec embedding, which made the first batch fail). Reference = 6 annotated slides, 3 seeds; CV = 5-fold on training slides. Format: **reference (CV)**.

| config | inputs | ER | Ki67 | PR |
|---|---|---|---|---|
| `lem_mlp` | LEMON only | 88.55 (89.77) | 82.25 (83.65) | 91.06 (86.71) |
| `n2v_mlp` | Nuc2Vec only | 88.58 (89.67) | 79.08 (81.15) | 87.35 (84.18) |
| `mlp` | QuPath | 95.84 (90.56) | 83.06 (84.65) | 92.90 (84.69) |
| `fus_mlp` | QuPath + LEMON | 95.56 (90.92) | 84.15 (86.64) | 93.43 (87.07) |
| `n2v_fus_mlp` | QuPath + Nuc2Vec | 94.96 (91.22) | 83.52 (85.81) | 93.10 (87.13) |
| `mlp_norm` | QuPath, centred | 95.59 (94.14) | 87.29 (85.07) | 92.95 (90.62) |
| `fus_mlp_norm` | QuPath + LEMON, centred | 95.42 (94.18) | 87.84 (88.33) | 93.96 (91.63) |
| `n2v_fus_mlp_norm` | QuPath + Nuc2Vec, centred | 95.43 (93.74) | **88.04** (87.57) | 93.45 (91.25) |
| `shuf48_norm` | QuPath, set model, centred | **96.54** (93.73) | 87.82 (87.97) | 93.27 (89.23) |
| `n2v_fus_shuf48_norm` | QuPath + Nuc2Vec, set model, centred | 95.70 (94.11) | **88.44** (90.11) | 93.02 (92.32) |
| `fus_set32_norm` | QuPath + LEMON, set 32, centred | 94.03 (93.94) | 87.28 (91.00) | **95.09** (94.91) |

Per-slide reference accuracy: see `compare_all.py --per_slide`. `n2v_shuf48` (Nuc2Vec only, set model) was not run: `train_partition.py --input` accepts only `qupath` and `fusion`. Note (2026-12-01): `lem_mlp` most likely used the single-scale 10 µm LEMON embedding reduced to PCA-64 (section 15.1), not the full two-scale embedding; section 18 has the full 768-d LEMON-only MLP.

**Findings.**
- **As a replacement for LEMON:** tied on ER (88.58 vs 88.55), worse on Ki67 (-3.2) and PR (-3.7). Both embedding-only models fail on ER CIS24-000938 (77.0 and 76.7), so that slide is a domain shift problem for image embeddings in general.
- **As an add-on to QuPath:** with centring, +0.75 on Ki67 and +0.5 on PR over `mlp_norm`, -0.2 on ER; without centring it lowers ER by 0.9. About the same as LEMON on ER and Ki67, 0.5 below on PR.
- **With the set model:** `n2v_fus_shuf48_norm` has the best Ki67 reference score of any config (88.44, 5/6 slides above `mlp`) and +2.1 CV over `shuf48_norm`, but only +0.6 on the reference, which is inside the noise. On ER (-0.8) and PR (-0.25) it is below `shuf48_norm`. There is no LEMON version of this config to compare with.
- **Overall:** this first Nuc2Vec encoder is about as useful as LEMON on ER and a bit weaker on Ki67 and PR, never beats the QuPath features on their own, and gives at most a small, unconfirmed gain in fusion. This matches the diagnostics: it encodes tissue context more than the nucleus.

### 14.3 Round 2: keep nucleus size and stain (`pooled_keep`)

**Why.** The round-1 neighbour montage suggested the augmentations removed the cues QuPath relies on: random zoom (up to 2x) hides nucleus size and 30% brightness/contrast jitter weakens stain intensity.

**Change.** New `pretrain.py` options `--p_zoom`, `--zoom_min` and `--slides_per_batch k`. Round 2 used `--p_zoom 0 --jitter 0.1 0.1 0.1 0.0`, everything else as round 1 (box background, pooled Ki67/ER/PR, 296,659 patches from 86 slides, 30 epochs, about 80 min). The augmentation grid confirmed nuclei keep their size and brown stays brown. The pasted box edge is still visible in both views.

**Training.** Top-1 0.999 (round 1: 0.972), alignment 0.024 (0.10), uniformity -3.95. The pretext task became nearly trivial.

**Label-free tests (Ki67).**

| | same-label@k | x-slide label@k | slide-ID probe |
|---|---|---|---|
| QuPath | 0.889 | 0.827 | - |
| LEMON | 0.777 | 0.752 | 0.258 |
| box (round 1) | 0.763 | 0.737 | 0.166 |
| keep (round 2) | 0.776 | 0.750 | 0.200 |

Round 2 reached LEMON's level on neighbour agreement but carries more slide identity than round 1.

**Downstream, reference (CV), round 1 -> round 2.** First-round logs moved to `runs/compare_n2v_round1/`; round 2 run with `EMB_POOLED=embeddings/nuc2vec_keep_all.npz`.

| config | ER | Ki67 | PR |
|---|---|---|---|
| `n2v_mlp` | 88.58 -> 88.27 (89.67 -> 88.95) | 79.08 -> 78.05 (81.15 -> 79.52) | 87.35 -> 83.31 (84.18 -> 81.56) |
| `n2v_fus_mlp` | 94.96 -> 95.15 (91.22 -> 90.92) | 83.52 -> 81.69 (85.81 -> 85.33) | 93.10 -> 91.95 (87.13 -> 86.13) |
| `n2v_fus_mlp_norm` | 95.43 -> 95.07 (93.74 -> 93.60) | 88.04 -> 87.31 (87.57 -> 87.50) | 93.45 -> 93.02 (91.25 -> 91.08) |
| `n2v_fus_shuf48_norm` | 95.70 -> 95.76 (94.11 -> 94.44) | 88.44 -> 87.91 (90.11 -> 88.76) | 93.02 -> 92.90 (92.32 -> 91.84) |
| reference rows: `lem_mlp` | 88.55 | 82.25 | 91.06 |
| `shuf48_norm` (no embedding) | 96.54 | 87.82 | 93.27 |

**Findings.**
- Round 2 is equal or slightly worse downstream on almost every config and stain, despite the small gain on the Ki67 neighbour test. Label-free diagnostics did not predict downstream accuracy.
- Neither round adds to the QuPath model with the same architecture beyond noise: `n2v_fus_shuf48_norm` vs `shuf48_norm` is -0.78 (ER), +0.09 (Ki67), -0.37 (PR) on the reference slides.
- Embedding alone, Nuc2Vec is level with LEMON on ER and 4-8 points below it on Ki67 and PR.

### 14.4 Conclusion on Nuc2Vec

Two pretraining rounds with quite different augmentations (plus a mask variant evaluated label-free) give the same answer: self-supervised nucleus embeddings trained on our IHC slides are at best as useful as LEMON and do not improve on QuPath features with slide centring. Treated as a negative result; further tuning stopped. Not tried (would only complete the ablation): `--slides_per_batch 4`, per-stain encoders (`n2vs_*`), a tighter field of view, QuPath + LEMON + Nuc2Vec fusion, and `n2v_shuf48` (needs embedding-only input in `train_partition.py`).

---

## 15. Summary of everything so far (2026-11-27)

### 15.1 What was trained and how

| component | what it is | trained on our labels? | role |
|---|---|---|---|
| QuPath features (`all_derived`, ~108) | handcrafted shape, size, H/DAB optical density, texture, QuPath smoothing | no (no training) | main input |
| Whole-slide centring (`_norm`) | subtract each slide's per-feature mean over all its detections | no | input calibration |
| MLP (`train.py`) | 5 hidden layers 96-48-24-12-6, weighted sampling, 200 epochs, last epoch kept | **supervised** (pathologist region labels) | classifier |
| Set Transformer (`train_partition.py`) | 2 attention blocks, 64-d, 4 heads; sets = spatial kd-groups (`set32`), size 1 (`set1`) or 48 random same-slide nuclei (`shuf48`) | **supervised** | classifier with context |
| Set Transformer with all-detection context (`train_context.py`) | sets include unlabelled detections, loss on annotated nuclei only | **supervised** | realism check for spatial context |
| LEMON embeddings | pretrained external nucleus image encoder (ViT-S/8, 384-d), frozen; PCA 64 for fusion (`fus_`) or used alone (`lem_`) | no (not trained by us) | extra input |
| Nuc2Vec encoders (box, mask, keep) | ResNet34 -> 128-d, contrastive alignment + uniformity on 296k nucleus patches from training slides | no (**self-supervised**) | extra input (`n2v_`) |

All classifiers are supervised: labels are pathologist annotation regions (Tumor / Non Tumor) on training slides. Unsupervised or label-free parts are the inputs: QuPath features, centring, LEMON and Nuc2Vec.

**Evaluation.** Per stain (Ki67, ER, PR): 5-fold slide-level CV on training slides (28-30), 6 annotated reference slides (3 seeds), and, since 2026-11-30, all classified detections of the reference slides (an existing classifier's calls; secondary, section 17; the earlier 3k-subset labelled-binary numbers for Ki67 and ER are superseded). Model choice never uses the reference slides (last epoch kept).

### 15.2 What helped

| idea | verdict | evidence (reference unless noted) |
|---|---|---|
| Whole-slide centring | **helps most, stain-dependent** | Ki67 MLP +4.2 (4/6 slides), all detections +7.1; CV gain on ER and PR for every architecture; neutral on ER/PR reference |
| Random same-slide sets (`shuf48`) | small help | best ER config with centring (96.54, +0.7, 5/6); Ki67 +2.7 without centring; works mainly as learned slide calibration |
| Spatial neighbourhood sets (`set32`) | **not supported** | best in CV on Ki67/PR but never clearly beats the MLP on reference; with all-detection context the gain disappears |
| LEMON fusion | helps on PR only | `fus_set32_norm` best PR (95.09, +2.2, 5/6); about +0.5 on Ki67 once centred; none on ER |
| LEMON alone | **mixed, see section 18** | PCA-64 10 µm (`lem_mlp`): below `mlp` by 7.3 (ER), 0.8 (Ki67), 1.8 (PR). Full two-scale 768-d MLP: above uncentred `mlp` on Ki67 (+1.8) and PR (+1.5), below on ER (-4.1); below centred QuPath except PR annotated; the 50 µm context drives the gain |
| Nuc2Vec (self-supervised, ours) | **no measurable help** | as fusion partner within ±0.8 of the matching QuPath model; alone at or below LEMON |
| Dividing by slide sd (z instead of centring) | hurts | Ki67 labelled-binary (3k subset) falls to 81.5 |
| Domain-adversarial training, `default` feature set (from old `train_deploy.py`) | not used | decided against; CV replaces validation on reference slides |

### 15.3 Recommended model per stain

| stain | config | reference | CV | simpler alternative |
|---|---|---|---|---|
| ER | `shuf48_norm` | 96.54 | 93.73 | `mlp` 95.84 (already near ceiling) |
| Ki67 | `shuf48_norm` / `fus_mlp_norm` / `mlp_norm` (within 0.6) | 87.82 / 87.84 / 87.29 | 87.97 / 88.33 / 85.07 | `mlp_norm`, needs no set model or LEMON |
| PR | `fus_set32_norm` | 95.09 | 94.91 | `fus_mlp_norm` 93.96 |

Caveats: 6 reference slides per stain, differences under about 0.5-1 point are noise; CV and reference rankings often disagree for spatial set models; Ki67 `set1` reference is a 2-seed mean.

### 15.4 Remaining

- Decide the final per-stain configs (above) and write the comparison into the thesis.
- Optional ablations: Nuc2Vec `--slides_per_batch 4`, per-stain encoders, triple fusion; `n2v_shuf48`; third Ki67 `set1` reference seed.

---

## 16. Ki67 follow-ups run separately (2026-11-27)

These runs used `train.py` / `train_partition.py` directly, not `run_compare.sh`. Important difference: fusion here uses the **two-scale LEMON pair** (`lemon_vits8.npz` plus the 50 µm, 40 px context embedding `lemon_vits8_50um_40px.npz`) with **no PCA**; the `fus_*` configs in sections 13-14 use the single-scale `lemon_vits8.npz` reduced to PCA 64.

| check | result |
|---|---|
| Wider MLP (10 µm fusion, uncentred, seed 42): default 85.09; `512 96 ...` 83.95; `512 128 96 ...` 84.67 | no gain; training accuracy also lower (0.967/0.964 vs ~0.985). Width is not the limit |
| Centred, reference (3 seeds): QuPath 87.29; two-scale LEMON + QuPath 87.92 | +0.64, 4/6 slides, p = 0.53 |
| Centred, CV (28 slides, 3 seeds): QuPath 85.24; two-scale LEMON + QuPath 92.00 | +6.76, 24/28 slides, p < 0.001 |
| Case leakage in Ki67 CV | 28 cases for 28 slides; none |
| Random same-slide group size (CV, seed 42): 48 87.93/87.97, 96 87.72/87.96, 128 87.10/87.20 (raw/centred) | 48 ≈ 96 > 128; centring does not change the shuffled set model |

**CV vs reference transfer (Ki67).**

| idea | CV gain | reference gain |
|---|---|---|
| whole-slide centring (MLP) | +0.4 | +4.2 |
| random same-slide sets (48) | +3.3 | +2.7 |
| spatial sets (32) | +5.7 | -0.03 |
| two-scale LEMON fusion, centred | +6.8 | +0.6 |

**Reading.** On Ki67, ideas based on slide-relative statistics transfer; ideas that bring in surrounding context (spatial sets, the 50 µm LEMON context embedding) give large CV gains that do not transfer, which fits the annotation-layout explanation (section 5): context inside annotated regions predicts the region label in CV but not on new slides. The single-scale, PCA-64 fusion gives a smaller CV gain (`fus_mlp_norm` 88.33 vs `mlp_norm` 85.07, +3.3) with a similar reference gain (+0.55), consistent with the 50 µm context being what inflates CV.

**Caveat on "centring is a reference-slide fix".** That holds for Ki67 only. On ER and PR (section 13) the pattern is the reverse: centring gives large CV gains (MLP +3.6 ER, +5.9 PR) and is neutral on the reference slides. So centring's effect is stain-dependent, not specific to reference slides.

**Still open.** More seeds for the set-model CV. The boundary split of fusion vs QuPath (near the other class vs deep in regions) can now use `--save_pred` (section 17). ER and PR with centring are done (section 13).

---

## 17. Update (2026-11-30): all classified detections, and why centring helps so much

### 17.1 What changed in the test set

- **Test set.** Every detection of the 6 reference slides, labelled Tumor / Non Tumor by an existing classifier (the `detections-binary` classification; Ghost and BadTissue dropped). Counts: Ki67 3,004,058; ER 2,817,438; PR 2,704,476. `lemon_paths.REFERENCE_LABELLED` now points every stain to its `detections-binary` folder. In `load_reference_labelled`, a duplicate ER file (`...-cls.svs`, CIS24-000938) is excluded, so each stain has 6 slides. These labels are another classifier's calls, not pathologist labels, so every number below is agreement with it; which model produced them should be confirmed before citing (the files sit under the `cellpose-dino-cls` QuPath project).
- **LEMON for every labelled detection.** ViT-S/8 at 10 µm and at 50 µm (40 px), about 1 h for all six jobs, extracted from per-stain manifests (`prepare_manifest.py` filtered to `split == labelled`; crop check passed). Merged with the existing embeddings into `embeddings/{Ki67,ER,PR}_all_vits8_10um.npz` and `..._all_vits8_50um_40px.npz` (existing keys plus `lab|<stain>|<slide>|<id>` keys; 3,518,859 / 3,332,239 / 3,219,277 rows). Fusion uses both scales with no PCA (876 inputs).
- **`train.py` changes:** float32 embedding lookup, the labelled tensor kept on the CPU and moved to the GPU in 50,000-row slices when predicting, `n_per_slide` and `n_per_slide_labelled` in the RESULT line, and `--save_pred <csv.gz>` (per-nucleus label, prediction and P(Tumor) with `det_uuid`, centroids and slide, for `export_geojson.py`).
- **Runs:** per stain, seeds 42-44, QuPath-only (108 `all_derived` features) and fusion, each uncentred and centred (`--slide_norm center --slide_norm_stats all`, which centres only the QuPath block; the 768 LEMON columns are unchanged). Logs in `runs/lab_all`.

### 17.2 Slide-mean accuracy on all detections (3 seeds)

| stain | QuPath | QuPath centred | Fusion | Fusion centred |
|---|---|---|---|---|
| Ki67 | 76.42 | 83.48 | 77.51 | 81.40 |
| ER (6 slides) | 90.28 | 89.40 | 88.84 | 89.07 |
| PR | 88.12 | 89.25 | 86.23 | 89.34 |

| stain | centring effect, QuPath | centring effect, fusion | fusion minus QuPath, uncentred | fusion minus QuPath, centred |
|---|---|---|---|---|
| Ki67 | +7.06 | +3.89 | +1.09 | -2.08 |
| ER | -0.88 | +0.23 | -1.44 | -0.33 |
| PR | +1.13 | +3.11 | -1.89 | +0.09 |

Per slide (accuracy %, 3-seed mean; n = nuclei scored):

**Ki67**

| slide | n | QuPath | QuPath centred | Fusion | Fusion centred |
|---|---|---|---|---|---|
| CIS24-000938 | 716,193 | 75.6 | 86.1 | 72.7 | 79.2 |
| FHS24-019049 | 215,304 | 71.1 | 74.0 | 71.1 | 73.5 |
| MIS24-007597 | 334,723 | 67.1 | 85.0 | 74.3 | 80.5 |
| PLS24-009859 | 1,218,086 | 74.6 | 92.4 | 83.1 | 90.5 |
| RDS24-012921 | 73,047 | 83.5 | 77.8 | 79.7 | 80.5 |
| RVS24-009627 | 446,705 | 86.5 | 85.6 | 84.1 | 84.2 |

**ER**

| slide | n | QuPath | QuPath centred | Fusion | Fusion centred |
|---|---|---|---|---|---|
| CIS24-000938 | 693,475 | 80.5 | 83.6 | 74.8 | 79.8 |
| FHS24-019049 | 171,733 | 93.4 | 91.9 | 90.8 | 90.2 |
| MIS24-007597 | 327,316 | 90.0 | 90.6 | 91.6 | 91.7 |
| PLS24-009859 | 1,127,729 | 89.1 | 86.3 | 90.1 | 87.3 |
| RDS24-012921 | 79,273 | 92.1 | 88.6 | 90.6 | 90.0 |
| RVS24-009627 | 417,912 | 96.6 | 95.4 | 95.2 | 95.3 |

**PR**

| slide | n | QuPath | QuPath centred | Fusion | Fusion centred |
|---|---|---|---|---|---|
| CIS24-000938 | 685,251 | 86.5 | 84.5 | 79.9 | 84.4 |
| FHS24-019049 | 140,109 | 91.2 | 94.7 | 86.9 | 91.3 |
| MIS24-007597 | 281,446 | 78.7 | 84.5 | 84.4 | 86.2 |
| PLS24-009859 | 1,179,500 | 91.3 | 89.3 | 92.7 | 93.0 |
| RDS24-012921 | 35,911 | 85.1 | 90.8 | 79.4 | 86.5 |
| RVS24-009627 | 382,259 | 95.8 | 91.7 | 94.1 | 94.7 |

**Findings.**
- Fusion does not beat centred QuPath on all detections: centred, the difference is Ki67 -2.1 (fusion lower on 5/6 slides; paired t-test about p = 0.18, only 6 slides), ER -0.3, PR +0.1.
- Uncentred, fusion helps only on Ki67 (+1.1, from MIS24 and PLS24); it hurts on ER (-1.4) and PR (-1.9).
- Centring carries over: QuPath +7.1 on Ki67, +1.1 on PR, -0.9 on ER. This matches the annotated reference: LEMON and centring correct largely the same slide-level shift, and once QuPath is centred LEMON adds nothing on the reference slides. The Ki67 CV gain of +6.8 from two-scale fusion is still not reproduced on any reference test.
- Fusion centred sits below QuPath centred partly because only the QuPath block is centred; the LEMON block still carries each slide's offset. Centring the LEMON block would need whole-slide embeddings for the training slides too, so it is a separate experiment.

### 17.3 Why centring changes Ki67 so much (QuPath MLP, seed 42, `--save_pred`)

Predicted Tumor fraction, accuracy and AUC per slide, uncentred → centred:

| slide | true Tumor fraction | predicted Tumor fraction | accuracy | AUC |
|---|---|---|---|---|
| CIS24 | 0.54 | 0.32 → 0.59 | 74.4 → 86.3 | 0.925 → 0.936 |
| FHS24 | 0.42 | 0.23 → 0.45 | 70.4 → 73.4 | 0.777 → 0.813 |
| MIS24 | 0.67 | 0.38 → 0.67 | 66.2 → 84.9 | 0.833 → 0.916 |
| PLS24 | 0.35 | 0.59 → 0.36 | 75.2 → 92.8 | 0.969 → 0.977 |
| RDS24 | 0.25 | 0.15 → 0.37 | 83.3 → 77.9 | 0.863 → 0.870 |
| RVS24 | 0.68 | 0.66 → 0.63 | 86.5 → 85.4 | 0.925 → 0.922 |

- **Mostly a threshold shift.** On CIS24 and PLS24 the uncentred model already ranks nuclei very well (AUC 0.93, 0.97) but calls the wrong share of them Tumor (CIS24 too few, PLS24 too many), and centring moves the cut-off back. After centring the predicted fractions follow the true ones closely, not one constant value. MIS24 also gains in ranking (AUC +0.08). RDS24 is over-corrected (0.25 true, 0.37 predicted); RVS24 was already calibrated.
- **The jumps are larger on all detections than on annotated regions (QuPath, Ki67).** Annotated reference gain from centring vs all-detection gain: CIS24 +3.5 vs +10.5, MIS24 +3.6 vs +17.9, PLS24 +15.1 vs +17.8, FHS24 +2.6 vs +2.9, RDS24 +1.5 vs -5.7. The extra gain on CIS24 and MIS24 occurs in unannotated tissue (or in the classifier's labels) that the model was never trained on.
- **Which features shift (whole-slide mean vs training mean, in training SD).** The largest shifts are in the smoothed 50/75 µm context features, in stain intensity, not shape. PLS24: smoothed DAB Min +1.76, DAB Mean +1.45, DAB Median +1.43 (brown surroundings, including the least stained spot in a neighbourhood, which points to background stain strength more than extra positive cells). RDS24: smoothed Hematoxylin Min +2.05, OD Sum Min +2.02. CIS24: Hematoxylin Max +0.95, nearby detection counts -0.8. FHS24, MIS24 and RVS24: about 0.4-0.8 (size and shape of the smoothed neighbourhood).
- **Annotated vs whole slide.** Distance between the annotated nuclei's mean and the whole-slide mean (global-z units, averaged over features): median 0.14 on the reference slides (CIS24 0.08, PLS24 0.12, FHS24 0.17, MIS24 0.24, RDS24 0.47, RVS24 0.07), against 0.20 for training slides. RDS24 is the outlier: its annotated nuclei have much lower smoothed OD Min and Hematoxylin Min than its own slide (-1.3, -1.2), so a whole-slide mean over-corrects exactly those nuclei, which fits RDS24 not benefiting from centring. For the all-detection set the distance is about 0 by construction (the scored set is the whole slide), so that check only confirms the statistics line up with the nuclei.
- **Interpretation (hypothesis, not proven).** The MLP leans on the 50/75 µm context features, which carry a slide- or region-level stain offset. A model trained on 28 slides learns their offsets, and on a new slide with a different offset it is pushed toward one class. Centring is a per-slide recalibration. Brown surroundings also look like a tumour neighbourhood, which would explain PLS24's over-prediction of Tumor. The same slide-level shift is what LEMON partly corrects (PLS24 uncentred QuPath 74.6 → fusion 83.1 → centred QuPath 92.4).
- **What centring is.** Per-feature, per-slide mean subtraction in training-z units, using the mean over all detections of the slide; no covariance, no sd scaling, no labels. It is feature normalisation, not stain normalisation of the image.

### 17.4 Open

- QuPath without the smoothed context features (`no_context_derived`) and with only context (`context_only_derived`), centred and uncentred, on Ki67 all detections: if the jump shrinks without the context features, the offset comes from the context features, not from the nuclei. Commands prepared, not yet run.
- Visual check: `export_geojson.py` on `Ki67_flips.csv` (uncentred vs centred) was run for PLS24 (all 1,218,086 features matched by `det_uuid`); to be viewed in QuPath, with the truth-vs-uncentred and truth-vs-centred layers to see which flips centring fixed.
- Predicted-fraction/AUC check for ER and PR; the set-transformer models on all detections (none run); confirming which classifier produced the `detections-binary` labels.

---

## 18. Update (2026-12-01): LEMON on its own, fusion on annotated regions vs all detections, and next steps from Abhineet's email

### 18.1 Why these tests

Abhineet's reply (28 Nov) asked for: (1) a check that PLS24-009859 going from 82.5 to 97.6 with centring is correct, and which nuclei centring corrected; (2) how others use LEMON for classification (the authors' recommendations and papers that cite LEMON), since he doubted that a plain MLP does justice to 768-d LEMON features; (3) a Y-shaped fusion network (separate QuPath and LEMON branches that merge later) and a cross-attention alternative to concatenation; (4) a check of papers citing Nuc2Vec before training Nuc2Vec or a triplet version; (5) ghost-nuclei removal and a random-sampling check of how reliable the reference slides are as ground truth (his side).

Status: (1) the jump is reproduced and explained in section 17.3, and the per-nucleus GeoJSON export for PLS24 is done (viewing in QuPath pending); (2) sections 18.2-18.4; (3) specified in 18.6, not run; (4) Nuc2Vec was already trained for two rounds with a negative result (section 14), and a citation sweep has not been done; (5) not started.

### 18.2 Literature check: how LEMON is meant to be used

Sources: LEMON paper (Chadoutaud et al., arXiv 2603.25802, 26 Mar 2026), the Hugging Face model card (`aliceblondel/LEMON`), and two papers that cite it. This is a quick check, not a full "cited by" sweep.

- **Model.** ViT-S/8 (384-d) and ViT-B/8 (768-d), trained with self-supervised learning (MoCo v3) on about 10 million cell images from 10,000 TCGA slides. The model card says it expects 40x40 crops extracted at 0.25 µm/px (about 10 µm). TCGA slides are H&E, as far as known, so our brown/blue IHC crops are outside its training data. Our 50 µm context crop resized to 40 px is about 1.25 µm/px, a scale it was not trained on.
- **How the authors evaluate downstream.** Linear probing on frozen embeddings: logistic regression for classification (NuCLS, PanNuke, MIDOG25) and ridge regression for gene expression (HEST-derived Xenium data). Stain robustness was tested with Macenko stain normalisation on H&E. The paper does not describe concatenating the embeddings with handcrafted features, and it excludes spatial context by design.
- **Citing papers found.** C-LiTE (arXiv 2611.26316) lists LEMON among cell-level foundation models on 40x40 crops and reports it trailing on the more fine-grained benchmarks, which it links to LEMON using only 25 tokens per nucleus; its methods (which classifier head it used) were not read because the fetch was rate-limited. A paper on rim dense-grid pooling in pathology foundation models (arXiv 2611.19325) cites LEMON (its Table 3) and groups Nuc2Vec, VOLTA and LEMON as cell-morphology embedding methods; it is relevant to the Nuc2Vec novelty check.
- **Reading.** There is no published recipe, as far as found, for a deep MLP on LEMON or for LEMON plus handcrafted-feature fusion. The linear probe is the standard evaluation, so it was run as a yardstick.

### 18.3 LEMON alone: setup

- **Linear probe.** scikit-learn logistic regression on the frozen embedding, standardised with training-set statistics (clipped at ±20), class weights ∝ 1/n_class^0.5 (same strength as the MLP's sampling), `C` chosen from {0.01, 0.1, 1} by the same 5-fold slide-level CV as `train.py` on the training slides only, then fit on all training slides. Two inputs: 10 µm alone (384-d) and 10+50 µm (768-d). Run as an inline script, one run per input (no seeds).
- **MLP on the full embedding.** `train.py --input lemon` with the two-scale files, no PCA (768 inputs), 3 seeds (42-44), default MLP.
- Both scored on the annotated reference and on all detections (section 17).

### 18.4 LEMON alone: results (slide-mean %)

**Linear probe (logistic regression)**

| stain | input | C | CV | annotated | all detections |
|---|---|---|---|---|---|
| Ki67 | 10 µm | 1.0 | 83.30 | 81.33 | 74.52 |
| Ki67 | 10+50 µm | 0.1 | 87.96 | 83.99 | 76.94 |
| ER | 10 µm | 1.0 | not recorded | 87.00 | 83.81 |
| ER | 10+50 µm | 0.01 | 90.15 | 92.00 | 86.70 |
| PR | 10 µm | 0.01 | 85.97 | 90.13 | 84.46 |
| PR | 10+50 µm | 0.1 | 88.13 | 93.06 | 84.53 |

**MLP on the full 768-d embedding (3 seeds), annotated / all detections, per slide**

| slide | Ki67 | ER | PR |
|---|---|---|---|
| CIS24-000938 | 92.4 / 73.0 | 84.8 / 70.2 | 94.6 / 77.0 |
| FHS24-019049 | 70.3 / 71.4 | 93.5 / 89.8 | 95.8 / 86.8 |
| MIS24-007597 | 93.0 / 76.8 | 96.0 / 91.3 | 91.9 / 85.3 |
| PLS24-009859 | 88.5 / 81.1 | 96.0 / 88.8 | 98.2 / 92.2 |
| RDS24-012921 | 71.0 / 75.4 | 90.1 / 89.6 | 88.4 / 77.6 |
| RVS24-009627 | 94.1 / 84.0 | 89.9 / 94.4 | 97.4 / 93.4 |
| **slide mean** | **84.90 / 76.95** | **91.72 / 87.38** | **94.38 / 85.39** |

(Nuclei per slide are as in section 17.2.)

**Linear probe vs MLP, same two-scale input** (MLP minus linear probe, annotated / all detections): Ki67 +0.9 / 0.0, ER -0.3 / +0.7, PR +1.3 / +0.9.

**Effect of adding the 50 µm context (linear probe, 10+50 minus 10 µm):**

| stain | CV | annotated | all detections |
|---|---|---|---|
| Ki67 | +4.7 | +2.7 | +2.4 |
| ER | not available | +5.0 | +2.9 |
| PR | +2.2 | +2.9 | +0.1 |

### 18.5 Fusion on annotated regions vs all detections, same models

QuPath 108 `all_derived` features, and QuPath + two-scale LEMON without PCA (876 inputs), 3 seeds each, uncentred and centred (`--slide_norm center --slide_norm_stats all`; only the QuPath block is centred). The `fus_` numbers in section 13 are a different model (single-scale, PCA-64).

**Annotated reference**

| stain | QuPath | QuPath centred | LEMON alone (MLP, 768-d) | Fusion | Fusion centred | fusion minus QuPath (uncentred / centred) |
|---|---|---|---|---|---|---|
| Ki67 | 83.06 | 87.29 | 84.90 | 84.30 | 87.91 | +1.2 / +0.6 |
| ER | 95.84 | 95.58 | 91.72 | 94.54 | 94.62 | -1.3 / -1.0 |
| PR | 92.90 | 92.95 | 94.38 | 94.64 | 95.71 | +1.7 / +2.8 |

**All detections** (from section 17.2, with LEMON alone added)

| stain | QuPath | QuPath centred | LEMON alone (MLP, 768-d) | Fusion | Fusion centred | fusion minus QuPath (uncentred / centred) |
|---|---|---|---|---|---|---|
| Ki67 | 76.42 | 83.48 | 76.95 | 77.51 | 81.40 | +1.1 / -2.1 |
| ER | 90.28 | 89.40 | 87.38 | 88.84 | 89.07 | -1.4 / -0.3 |
| PR | 88.12 | 89.25 | 85.39 | 86.23 | 89.34 | -1.9 / +0.1 |

(The ER centred QuPath annotated value is 95.58 from the `runs/lab_all` logs; section 13 shows 95.59 from the `run_compare.sh` runs.)

### 18.6 Findings

- **The classifier head is not what limits LEMON.** A linear probe and an MLP on the same two-scale input agree within about 1 point on every stain and test set. This answers the question about a plain MLP for LEMON alone. It does not answer whether a better way of combining LEMON with QuPath helps.
- **LEMON alone does not beat QuPath once QuPath is centred**, except for PR on the annotated regions (94.38 vs 92.95, a tie within noise). Against uncentred QuPath it is above on the annotated regions of Ki67 (+1.8) and PR (+1.5) and below on ER (-4.1); on all detections it ties on Ki67 (+0.5) and is below on ER (-2.9) and PR (-2.7).
- **The advantage comes from the 50 µm context.** With 10 µm alone, LEMON is below uncentred QuPath on every stain (linear probe annotated: Ki67 81.3 vs 83.06, ER 87.0 vs 95.84, PR 90.1 vs 92.90). The 50 µm gain is larger on annotated regions than on all detections for all three stains (ER +5.0 vs +2.9, PR +2.9 vs +0.1, Ki67 +2.7 vs +2.4), which is consistent with the annotation-layout idea of section 5 for ER and PR but not shown by Ki67.
- **Fusion looks better on annotated regions than on whole slides.** On annotated regions fusion is level or ahead of QuPath on Ki67 and PR (+1.2/+0.6, +1.7/+2.8) and behind on ER. On all detections the sign flips for PR (-1.9 uncentred) and for Ki67 centred (-2.1). Differences under about 1 point are within noise with 6 slides.
- **CIS24-000938 is the weak slide for LEMON on all detections in all three stains** (MLP: Ki67 73.0, ER 70.2, PR 77.0) although its annotated regions score 92.4, 84.8 and 94.6. Cause not identified. RDS24 is also weak for LEMON on annotated regions (Ki67 71.0), which fits fusion collapsing on that slide.
- **Overall.** Adding LEMON to QuPath gives little or nothing beyond centring, and the head is not the reason. The embedding itself, on IHC, is the limit.

### 18.7 Planned: Y-shaped and cross-attention fusion (not run)

Motivation (Abhineet): LEMON and QuPath features live in different spaces, and plain concatenation lets the 768 LEMON inputs dominate the first layer (768 of 876 inputs). Proposed `--arch y` for `train.py`:

```
QuPath (108)  -> 96 -> 48 ---------------------\
                                                 concat (96) -> 48 -> 24 -> 12 -> 6 -> 2
LEMON (768)   -> 384 -> 192 -> 96 -> 48 -------/
```

Same BatchNorm, ReLU, dropout 0.5, weighted sampling and optimiser as the plain MLP; the QuPath columns come first in the fusion input, so the model splits at `len(qupath_cols)`. A `YMLP` class, an `--arch plain|y` argument, a conditional model constructor and an `"arch"` key in the RESULT line were given as edits; they have not been confirmed as applied or run. The cross-attention variant (the two 48-d branch outputs as two tokens, attention, one 48-d output, then 24-12-6) is deferred until the Y-shape is tested. Test with the QuPath branch centred as well as uncentred, since neither variant fixes the slide-level shift. Runs go to `runs/lab_y` so they do not mix with the plain fusion logs.

### 18.8 Open

- Run the Y-shaped fusion on Ki67 first (3 seeds, uncentred and centred), then ER and PR; compare with plain fusion on both test sets.
- Cross-attention fusion if the Y-shape shows any gain.
- QuPath without the smoothed context features (section 17.4) and the GeoJSON flip views for PLS24.
- Full "cited by" sweep for Nuc2Vec and LEMON before starting any new unsupervised pretraining (a ViT trained on IHC nuclei, as discussed).
- Confirm which classifier produced the `detections-binary` labels; ghost-nuclei removal and the reference-slide reliability check are pending.
