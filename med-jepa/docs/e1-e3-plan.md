# E1 to E3 plan: what CD-JEPA v8 teaches Med-JEPA

CD-JEPA v8 (`cd-jepa/docs/v8-joint-and-13shard-results.md`, branch `cd-jepa-v8-fast-and-13shard`) answers, for manga, the questions E1 and E3 ask for cells. This note maps each v8 finding to a Med-JEPA design choice, so E1 reuses tested parts instead of new ones.

## The mapping

| CD-JEPA (manga) | Med-JEPA (cells) |
| :--- | :--- |
| Panel with a masked speech bubble | Full image with cell A partly hidden behind cell B |
| Hidden dialogue | Hidden cell A |
| Frozen SONAR text space (target) | Frozen MedSigLIP image space (target): embedding of A alone |
| `DialoguePredictor`: one box query token cross-attending over patch tokens | Same, with the box of cell A |
| Qwen3-4B readout with predictor guess as one prefix token | MedGemma 1.5 readout with the predicted hidden-cell tokens |
| Zero-shot Western comics (`comix`) | Real overlaps (Cx22-Pair), never used in training |
| HOMO R@1, 1 in 10 and 1 in 50 | Recall at 1 of A against all test samples of the bin (S0 scoring) |

## What v8 found, and what E1 to E3 take from it

1. **The predictor's guess, given to the language model as one extra token, is the biggest single gain.** v8b against v8a: manga infill perplexity 31.91 to 28.43, the same within 0.04 over two seeds. E3 therefore conditions MedGemma on the predicted hidden cell instead of on the full image alone.
2. **A fully frozen language model transfers better than LoRA.** `lora_rank=0` beat `r=16` on zero-shot comics (37.72 against 38.12 perplexity) and kept generated text closer in SONAR space; LoRA's manga gain looked like style. E3 starts with MedGemma fully frozen and adds LoRA only if the frozen readout fails.
3. **Pure cosine loss on the predictor hurt transfer; queue InfoNCE fixed it.** v8 trains the predictor with `0.5 * MSE + 0.5 * DuplicateAwareInfoNCEQueue(4096, temperature 0.07)` in standardized target units. E1 uses the same loss. "Duplicate-aware" matters more here than in manga: one Cx22 cell appears, rotated and rescaled, in many samples, so samples of the same source cell are masked out as negatives (group id = source cell). S0's ridge baseline, fitted by squared error alone, is the control.
4. **Freeze the predictor once trained.** Fine-tuning it during joint training (v8c) cost zero-shot comics; keeping it frozen (v8e) recovered them and raised HOMO R@1 0.600 to 0.663. E3 freezes the E1 predictor.
5. **The guardrail is needed only when the vision encoder trains.** Without it (v8d) the homomorphism drifted. E1 keeps the MedSigLIP target frozen, and starts with the context encoder frozen too, so no guardrail is needed and the target cannot collapse. If E1 later unfreezes the last 4 context blocks, it adds v8's guardrail (SIGReg, InfoNCE, effective rank in fp32, once per optimizer step).
6. **v7's orthogonal direct sum is what made the equation hold.** S0 shows frozen spaces are not additive (`additivity_cosine` 0.54 to 0.71 on Cx22). v7 made `masked + text = unmasked` exact by splitting the embedding into a visual subspace and a SONAR subspace. E1b, if the equation is wanted, gives the context encoder output `[rest of the image ; hidden cell]` with the hidden-cell part trained to match MedSigLIP.
7. **Report what v8 did not.** v8's records rest mostly on single seeds and a 1-in-10 retrieval with gains of 0.4 to 1.3 points. E1 reports three seeds, retrieval against the full bin (chance 0.005), and the real-overlap test.

## The target: one space for E1 and E3

MedGemma 1.5 (`Gemma3ForConditionalGeneration`) reads images with a SigLIP vision tower of the MedSigLIP architecture (patch 14, width 1152) at 896 x 896, pools the patches to 256 tokens of width 1152, and maps them into the 2,560-wide language model with its own projector. MedSigLIP-448 has the same width. So E1 predicts in the vision tower's output space:

- a pooled 1152-d vector of A alone, scored by retrieval exactly as in S0, and
- the 256-token grid of A alone, which E3 passes through MedGemma's own frozen projector. That readout adds no trained parameters, the analogue of v8's `lora_rank=0`.

Checked on 2026-12-25: MedGemma 1.5's vision tower is MedSigLIP. All 436 vision weights match `google/medsiglip-448`; the only difference is the position table, sized for 896 x 896 input (64 x 64 patches) instead of 448 x 448 (32 x 32). So the S0 numbers are already in the space MedGemma reads. E1 can train at 448 (MedSigLIP-448, faster) and hand E3 a 16 x 16 grid by 2 x 2 average pooling, or train at 896 with MedGemma's own tower and its 4 x 4 pooling; E3 compares the two on the reference crops first. MedGemma 2 uses a different encoder (`gemma4_vision`, patch 16, width 768), so E2 repeats E1 in that space.

## E1: the hidden-cell predictor

- Data: the Cx22 cell pool (3,824 cells, split by source slide), composites as in S0 drawn fresh each step, so the training set is effectively unbounded.
- Context: frozen MedSigLIP patch tokens of the full image.
- Query: the box of cell A, encoded as `DialoguePredictor` does (x1, y1, x2, y2, centre, width, height). Train with A's full (amodal) box; also test with A's visible box, which is all a real slide gives.
- Predictor: `DialoguePredictor` (transformer decoder, box query, `norm_first`), plus a 256-query head for the grid target.
- Loss: `0.5 * MSE + 0.5 * DuplicateAwareInfoNCEQueue` on standardized pooled targets, group id = source cell; MSE on the grid.
- Controls: S0's `full` and `ridge_full`; the oracle `ridge_pair`.
- Bar: recall at 1 at 0.5 to 0.7 overlap clearly above MedSigLIP's `ridge_full` (0.523 ± 0.027), over three seeds, approaching `ridge_pair` (0.682). Then the same scoring on Cx22-Pair's real overlaps.

## E3: MedGemma readout

Prompts ask MedGemma 1.5 to describe and classify the cell. Four inputs per sample: the isolated true crop of A (reference), the full composite, the E1 prediction, and a shuffled prediction (control). Cx22 has no cell-type labels, so the measure is agreement with MedGemma's own answer on the true crop: same label, and text similarity of the descriptions. This mirrors v8's generated-text SONAR round trip. The prediction should agree with the reference clearly more than the full composite does, and the shuffled control should not.

## E1c: swap a JEPA-tuned tower into MedGemma

The literal version of "replace the VLM's image encoder with the JEPA": since MedGemma 1.5's tower is MedSigLIP, fine-tune MedSigLIP itself with the hidden-cell objective and load the result into MedGemma, leaving the language model untouched. This is the cell analogue of CD-JEPA's `v8_v3_joint_fixed` (last 4 ViT blocks unfrozen, guardrail on), with one change: the guardrail is distillation to the frozen tower, because here the tokens must stay readable by a language model that was trained on the original ones.

- Student: frozen MedSigLIP trunk plus a trainable copy of its last 4 blocks and final norm. Teacher: the same tower, frozen, which also gives the hidden-cell target.
- Loss: the E1 predictor loss on the student's full-image tokens, plus `guard = mean(1 - cos(T_student, T_teacher))` over tokens on both the full composite and the clean single cell, weight 1.
- Data: fresh composites every step, since the tokens change as the student trains.
- Swap: the student's 4 blocks and norm replace the last 4 blocks and norm of MedGemma 1.5's vision tower; MedGemma keeps its 896 x 896 position table.
- Measures: (1) S0 retrieval on the S0 test samples, against E1 with the tower frozen; (2) token drift, student against original tower on test images; (3) MedGemma readout on 60 heavy-overlap test samples: the answer on the full composite through the original tower and through the swapped tower, each compared with the original tower's answer on the true cell (cell-type label match and word overlap), plus the swapped tower on the true cell to check that ordinary reading survives.
- Worth keeping if retrieval beats frozen E1, drift stays small (token cosine near 1 on clean cells), and the swapped tower's answers on the full composite move toward the reference without the clean answers moving away from it.

### E1c outcome (2026-12-25, one seed)

- Retrieval matched frozen E1 at heavy overlap (R@1 0.885 against 0.880, same seed).
- Token drift was small at 448 and at 896 (vision tokens 0.997). MedGemma's projector amplified it to 0.982 to 0.986 on the soft tokens.
- In the readout, the swapped tower did not make MedGemma's answers on the full composite more like its answers on the clean cell (label match 0.37 against 0.53 with the original tower, n = 60). It also changed 38% of labels on clean cells.
- Decision: E3 injects the predicted cell as extra tokens with the original tower in place. A second tower swap would need the guardrail on the projected soft tokens.

## E3: does the hidden-cell predictor help on real labels? (plan, 2026-12-26)

E1 shows the predictor recovers a hidden cell in synthetic composites. E3 asks whether that carries over to real crowded slides with real labels, first with a cheap linear gate, then by giving MedGemma 1.5 the prediction as an extra token.

### Data

| Dataset | What it gives | Labels | Licence |
|---|---|---|---|
| CRIC Cervix | 400 conventional Pap slides (1376 x 1020), 11,534 cells with nucleus centre | 6 Bethesda classes: NILM 6,779, HSIL 1,703, LSIL 1,360, ASC-H 925, ASC-US 606, SCC 161 | CC BY 4.0 (per the paper) |
| SIPaKMeD | 966 multi-cell slides (2048 x 1536) with a cytoplasm and nucleus outline per cell; 4,049 cropped cells | 5 morphological classes | free for experiments, cite |
| Herlev | 917 single cropped cells | 7 classes | none stated, cite |

### Design decisions, fixed before any result

1. **Gate first.** Encode a window around each labelled cell with frozen MedSigLIP-448, run the frozen E1 predictor (InfoNCE, seeds 0 to 2), and fit a linear probe for the class on: (a) the window's pooled vector, (b) the mean of the window's tokens inside the cell's box, (c) the predictor output, (d) b and c together. The MedGemma stage runs only if (c) or (d) beats (b) on balanced accuracy over the three predictor seeds. Otherwise the predictor adds nothing an adapter could pass on.
2. **Boxes and scale.** E1 trained on cells of about 84 px (median long side) in a 384 x 384 canvas, with the true cytoplasm box. SIPaKMeD gives true boxes from its outlines; its cells are about 177 px, so windows are cut at 384 x 177 / 84 = 810 px and resized to 384. CRIC gives only the nucleus centre, so it gets a fixed square pseudo-box (the Cx22 median, 84 / 384 of the canvas) centred on the nucleus, and its window size is chosen from 256, 384 and 512 px on validation. CRIC results are reported as resting on a pseudo-box.
3. **Splits by slide.** Train, validation and test are split by source slide (60 / 20 / 20), so no slide is on two sides. SIPaKMeD slides sit in class folders, so all cells of one slide probably share a class and the context alone may reveal it. This is checked and reported, and the pooled-window baseline (a) is expected to be strong on SIPaKMeD for that reason.
4. **Controls for the MedGemma stage.** Every arm trains the same adapter (input vector to one extra token before the image) with the LLM and the tower frozen, on the same data and steps: (i) a learned constant token with no image input, which captures prompt tuning and class priors; (ii) box-pooled frozen MedSigLIP tokens, which has the same location information without the JEPA; (iii) the predictor output. Only (iii) beating (ii) counts as evidence for the JEPA.
5. **Scoring.** The class is read by comparing MedGemma's log-likelihood of each class name after the prompt, not by parsing free text. Metrics are balanced accuracy and macro-F1, with the majority-class and zero-shot baselines; the zero-shot baseline is checked for collapsing to one class. CRIC is also scored separately for crowded cells (another labelled nucleus within 80 px) and isolated cells.
6. **Label mapping across datasets.** Each dataset is trained and scored on its own classes. The only cross-dataset test is normal against abnormal: CRIC NILM against the rest; Herlev normal superficial, intermediate and columnar against the dysplastic and carcinoma-in-situ classes. A binary probe or adapter trained on CRIC is tested on all of Herlev, which it never trained on. SIPaKMeD is not mapped.

### E3 gate outcome (2026-12-26)

The gate failed: on CRIC, SIPaKMeD and the Herlev transfer, the predictor's output scores below the box-pooled frozen tokens (CRIC 6 classes 0.585 against 0.681; crowded cells 0.581 against 0.665), and adding it to them does not help. The MedGemma stage does not run with the predictor. Results in the README.

## E4: a slide JEPA against a plain location token, read through MedGemma (plan, 2026-12-26)

The E3 gate showed that a predictor trained on synthetic composites loses class information. E4 runs two arms side by side, scored the same way.

- **Arm 1, slide JEPA.** MedSigLIP's last 4 blocks are trained on real, unlabelled slides with an I-JEPA objective. The student sees only a context block of the window, and a narrow predictor predicts the frozen tower's tokens at 4 hidden target blocks. The targets come from the frozen original tower, so there is no collapse and no EMA. A light guardrail, `0.1 * mean(1 - cos)` against the frozen tower on the full window, limits drift. At test time the student tower reads the whole window, as in I-JEPA. The JEPA's contribution is a better tower, not a predictor output.
- **Arm 2, location token without a JEPA.** MedGemma 1.5 gets one extra "look here" token, built by an adapter from the box-pooled frozen MedSigLIP tokens of the cell. The LLM and towers stay frozen. Only the adapter is trained, on CRIC labels.

### Design decisions, fixed before any result

1. **Pretraining slides.** These are the 686 CCEDD slides, plus the CRIC and SIPaKMeD slides that are in no seed's test split (seeds 0 to 2 of the E3 split). No labels are used. Herlev is not used. Windows are 256 to 810 source px (log-uniform), resized to 384, with random flips and 90-degree turns. 3000 steps of 32 windows.
2. **Linear gate for arm 1.** This is the E3 gate with the student tower: same cells, windows, splits, seeds and probe. Arm 1 passes if the student's box tokens beat the frozen box tokens on CRIC 6 classes (best window) by more than the seed spread, and are not worse on the Herlev transfer. `box+pooled` is added as a control column for both towers.
3. **One MedGemma harness for both arms.** The window is the CRIC 512 px window, sent to MedGemma at 896. The prompt lists the six Bethesda classes as options A to F. The model turn is opened with "Answer:", and the answer is read from the logits of the six letter tokens at the next position (98% of the next-token mass in a smoke test). Zero-shot MedGemma picks only B or C on a 40-cell smoke sample, so the zero-shot row is expected near chance. The adapter output is added to the embedding of the word "cell" in the prompt. Its last layer starts at zero, so at step 0 every arm equals the zero-shot model. Training is cross-entropy over the six letters with class-balanced weights. Each arm uses the same steps (1000), batch (8, class-balanced sampling) and learning rate, and the checkpoint is chosen on validation balanced accuracy.
4. **Arms.** The arms are: zero-shot; constant token (label training with no cell information); box token from the frozen tower (arm 2); box token from the arm 1 student tower. Splits are the E3 slide splits, seeds 0 to 2. The CRIC linear probe on frozen box tokens (0.681) is shown as a reference line.
5. **Reading.** If box beats constant by at least 0.03, the location token helps MedGemma. If the student box token beats the frozen box token by more than the seed spread, the slide JEPA helps MedGemma. CRIC is the primary result; SIPaKMeD is not used in the MedGemma stage because whole-slide labels let context give the class away.

### E4 arm 1 outcome (2026-12-26, one pretraining seed)

The slide JEPA did not change the gate. Its box tokens score the same as the frozen tower's on CRIC 6 classes (w512: 0.682 against 0.681, seed sd 0.016), crowded cells (0.682 against 0.680), SIPaKMeD (0.974 against 0.974) and the Herlev transfer (0.602 against 0.611). This is a null for this run, not evidence against slide JEPAs: the student barely moved (token cosine to the frozen tower 0.99995 on held-out CRIC windows). The masked-token loss fell from 0.86 to 0.04 within 1000 steps, so the frozen tower's tokens at hidden blocks were easy to predict from context, and the predictor learned that without the tower having to change. A stronger arm 1 needs a harder target (deeper masking, or targets that carry less global context) or a less constrained student (higher learning rate, no guardrail, more blocks).

### E4 MedGemma outcome (2026-12-26, 3 seeds)

Test balanced accuracy on CRIC: zero-shot 0.163, constant token 0.539, box token from the frozen tower 0.638 ± 0.027, box token from the arm 1 student 0.646 ± 0.008 (linear probe reference 0.681). The location token helps MedGemma (box beats constant by 0.10). The slide JEPA does not, as expected from a student that did not move. Results in the README.

### E4b: a stronger slide JEPA (plan, 2026-12-26)

Same data, steps, batch and gate as arm 1, with three changes, so that the student has to move:

- **Residual targets.** Each hidden token's target is the frozen tower's token minus the window's mean token, layer-normed. The global part that every SigLIP token shares can no longer be copied from the context.
- **Larger hidden blocks.** 4 target blocks of 20 to 30% of the window each, instead of 15 to 20%.
- **Freer student.** The last 8 blocks are trained instead of 4, the tower learning rate is 1e-4 instead of 3e-5, and there is no guardrail. The frozen-tower targets still rule out collapse.

The pass rule is arm 1's: student box tokens beat frozen box tokens on CRIC 6 classes (best window) by more than the seed spread, and are not worse on the Herlev transfer. Token drift is reported. The MedGemma stage is run with this tower only if it passes.

### E4b outcome (2026-12-26, one pretraining seed)

E4b fails the gate, so the MedGemma stage was not run. This time the student moved (token cosine to the frozen tower 0.978, against 0.99995 for arm 1; masked-token loss 1.11 to 0.66), but not towards anything the probes use. CRIC 6 classes, box tokens: 0.667 ± 0.002 against 0.681 ± 0.016 at w512, and 0.671 against 0.669 at w384, the best student window, so no gain beyond the seed spread. The Herlev transfer is mixed: box tokens rise from 0.611 to 0.637, but pooled tokens fall from 0.772 to 0.685, the largest change anywhere in the gate. The CRIC and SIPaKMeD abnormal-vs-normal tasks stay within 0.01. Reading: predicting residual tokens of the frozen tower moves the last blocks away from MedSigLIP's own features, and that costs more global (pooled) information than it adds local information. One pretraining seed, one setting; three things changed at once, so this does not say which one hurt.

## E5: the predictor's surprise, and a Barlow Twins loss (plan, 2026-12-27)

Two slide JEPAs have not beaten frozen MedSigLIP: arm 1 did not move the tower, and E4b moved it for the worse. E5 tries two other uses of the same setup. Neither result is known when this is written.

### E5a: surprise as a feature

Every slide JEPA so far threw its predictor away. Yet a predictor that guesses a hidden region from its surroundings knows what a cell *should* look like on that slide, and an abnormal cell may be one it did not expect.

- **Predictor.** Trained like E4b (residual targets, layer-normed, from the frozen tower), but with the tower frozen (`--lr-tower 0`, checked to leave it identical) and with hidden blocks of 3 to 8% of the window, the size of a CRIC cell box (about 49 of the 1,024 tokens at 512 px). 3000 steps, one seed. The checkpoint now keeps the predictor.
- **Gate.** For each cell, at the E3 windows (CRIC 512 px, SIPaKMeD 810 px), the window is encoded once whole and once without the cell's box, as in training, and the predictor guesses the box from the rest. Inputs to the E3 linear probes, same splits and seeds: `box`; `box+pred` (box and the mean guess); `box+surprise` (box and the mean of actual minus guess); `box+sqerr` (box and the per-dimension squared error over the box); `box+sqerr_wrong` (the same, with the context taken from a window of another slide); and `err`, the mean squared error alone.
- **Why these controls.** A linear probe on `box+surprise` spans nearly the same space as `box+pred`, which E3 already tested with the E1 predictor, so new information has to come through the squared error. If the wrong-window error does as well, the predictor is not using the slide.
- **Pass rule.** On CRIC 6 classes, `box+sqerr` beats `box`, `box+pred` and `box+sqerr_wrong` each by more than the seed spread, and is not worse than `box` on SIPaKMeD. `box` is recomputed here on the 32 x 32 grid and must land within the seed spread of E3's 0.681. The mean error for normal and abnormal cells, with the right and the wrong context, is reported. Herlev is reported but not judged: its cells are single crops on a flat fill, so they have no real surroundings to be surprising against.

### E5b: Barlow Twins in place of MSE

Kartik's suggestion: a Barlow Twins loss between the predicted and target tokens, to reward each feature dimension for matching its own target without copying the others. Everything else is E4b, so E4b is the control.

- **Loss.** Over the batch's target tokens, each dimension of the prediction and of the target is standardized, and the cross-correlation matrix C (1152 x 1152) gives sum (1 - C_ii)^2 + lambda sum_{i != j} C_ij^2, with lambda = 0.005 fixed now, divided by the dimension so the E4b learning rates keep their meaning. It is computed in float32, outside autocast. The targets' own dimensions are correlated, so the off-diagonal term cannot reach zero; it only discourages the prediction from leaning on shared directions.
- **Pass rule.** E4b's: student box tokens beat frozen box tokens on CRIC 6 classes (best window) by more than the seed spread (frozen 0.681), and are not worse on the Herlev transfer (box 0.611, pooled 0.772). Token drift is reported, and so is the MSE that E4b optimised, for comparison only. The MedGemma stage runs only if it passes.

### E5a outcome (2026-12-27, one predictor seed)

E5a fails. The recomputed `box` probe matches E3 (CRIC 6 classes 0.683 ± 0.017 against 0.681), and `box+sqerr` does not beat it (0.679 ± 0.018), nor `box+pred` (0.673) or the wrong-slide control (0.680). SIPaKMeD is unchanged (0.974 against 0.971). The predictor does use the slide: the error of its guess at a held-out cell box is about 12% lower with the cell's own surroundings than with another slide's (CRIC 0.685 against 0.781 for normal cells, 0.700 against 0.803 for abnormal), and abnormal cells are 2 to 8% more surprising than normal ones. The scalar error alone is above chance (CRIC 6 classes 0.25, abnormal 0.56). Reading: surprise is real but small next to the cell-to-cell spread, and what it carries is already linearly available in the box tokens. It might still help a weaker reader such as MedGemma, or a predictor trained longer or on harder targets, but the linear gate gives no reason to run those. Herlev, not judged, behaves as expected for crops without surroundings: the wrong context gives a lower error than the right one.

### E5b outcome (2026-12-27, one pretraining seed)

E5b fails the gate, so the MedGemma stage was not run. The Barlow Twins loss moved the student further than E4b's MSE (token cosine to the frozen tower 0.958 against 0.978) without helping the probes. CRIC 6 classes, box tokens: 0.676 ± 0.012 at w512 and 0.671 ± 0.014 at w384, against frozen 0.681 and 0.669, so no gain beyond the seed spread. CRIC abnormal and SIPaKMeD stay within 0.01. On the Herlev transfer, box tokens rise from 0.611 to 0.660, but pooled tokens fall from 0.772 to 0.667, so the "not worse on Herlev" condition fails. The MSE to the residual targets fell only from 1.32 to 1.05 (E4b reached 0.66), as expected for a loss that ignores scale and the shared directions. Reading: changing the loss did not change the E4b pattern. Training the last blocks to predict residual MedSigLIP tokens trades global (pooled) information for a little local information on Herlev, and none on CRIC. With E4, E4b, E5a and E5b, four uses of the slide JEPA have now failed the linear gate against frozen MedSigLIP.

## E6 to E8: does a JEPA keep what the task needs? (plan, 2026-12-29)

Four uses of the slide JEPA have failed the linear gate (E4, E4b, E5a, E5b). The pattern matches a common criticism of JEPA objectives: they learn whatever is easy to predict from context, and nothing in the loss makes them keep information a later task needs. E4's hidden tokens were easy to predict, so the student never moved (cosine 0.99995). E4b and E5b were forced to move, and Herlev pooled accuracy fell (0.772 to 0.685 and 0.667). E5a's predictor used the slide, but what it knew was already in the frozen tokens. E6 to E8 test that reading directly instead of trying a fifth variant.

### E7: what did the students lose? (no training)

Every gate run cached, per labelled cell, MedSigLIP's pooled vector, the 16 x 16 token grid and the box, for the frozen tower (`e3_gate`) and the E4, E4b and E5b students. The students replaced the last blocks and the final norm only, so the attention pooling head that makes `pooled` is still the frozen tower's, reading tokens it was not trained on. E7 reads the caches (CRIC at 512 px, SIPaKMeD at 810 px, Herlev) and measures, per tower:

- **head:** the E3 probes on `pooled`, on `meanpool` (the plain mean of the token grid) and on `box`, for CRIC 6 classes, SIPaKMeD 5 classes and the Herlev transfer (trained on CRIC at each gate's own window, normal against abnormal).
- **cross:** ridge R^2 from student features to frozen features and back, on held-out slides (Herlev: held-out images), for `meanpool` and `box`.
- **rank:** RankMe of `meanpool`, `box` and of 100,000 sampled tokens.
- **pixels:** ridge R^2 from `meanpool` and `box` to the window at 4 x 4 in RGB (coarse), the high-pass magnitude on a 4 x 4 grid (fine), and the box's own high-pass magnitude and darkness.

Hypotheses, fixed now. Each is judged on 3 split seeds against frozen, and "drop" means larger than 2 seed sd.

- **H1, the head reads moved tokens.** If, on the Herlev transfer, E4b's and E5b's `meanpool` drop is less than half their `pooled` drop, then the "lost global information" reading of E4b and E5b is wrong: the frozen pooling head is reading moved tokens. If `meanpool` drops as much as `pooled`, the information is gone from the tokens.
- **H2, a lossy copy.** For E4b and E5b, R^2 student to frozen is lower than frozen to student by more than 0.05 on CRIC `meanpool`. E4 is expected to be symmetric.
- **H3, fine detail goes first.** For E4b and E5b, the fine-content R^2 drops more than the coarse-content R^2 on CRIC and SIPaKMeD.
- **H4, partial collapse.** A RankMe drop of more than 10% against frozen on any feature counts as partial collapse.

A Herlev-only smoke test of the code (rank, cross and pixel measures, no probes) ran before this plan was written, so H2 to H4 are judged on CRIC and SIPaKMeD only; Herlev is reported for them but not judged. H1 needs the CRIC-trained probes, which the smoke test did not run.

### E7 outcome (2026-12-29, 3 split seeds, one pretraining seed per student)

H1 holds; H2, H3 and H4 fail. The students did not lose information. The Herlev pooled drop comes mostly from MedSigLIP's frozen attention-pooling head reading tokens the students moved.

- **H1, the head reads moved tokens: holds.** Herlev transfer, frozen against E4b and E5b: `pooled` 0.772 ± 0.009 against 0.685 ± 0.037 (-0.087) and 0.667 ± 0.067 (-0.105); `meanpool` 0.747 ± 0.031 against 0.709 ± 0.025 (-0.038) and 0.733 ± 0.016 (-0.014). Both `meanpool` drops are less than half the `pooled` drop (E4b only just: 0.038 against 0.044), and neither is beyond 2 seed sd. E4 changes nothing (0.758 pooled, 0.735 meanpool). On frozen, the trained head is worth 0.025 over a plain mean.
- **H2, a lossy copy: fails.** Ridge R^2 on CRIC `meanpool` is close in both directions: E4b 0.922 student to frozen against 0.932 back, E5b 0.938 against 0.943; the largest gap anywhere is 0.026 (E4b, SIPaKMeD), below the 0.05 threshold. E4 is 0.999 both ways.
- **H3, fine detail goes first: fails.** Neither coarse nor fine pixel content drops. On CRIC and SIPaKMeD, every E4b and E5b R^2 is within about 0.01 of frozen or higher (SIPaKMeD fine content from box tokens rises from 0.658 to 0.679 and 0.671).
- **H4, partial collapse: fails.** The largest RankMe drop is E4b `meanpool` on SIPaKMeD, -9.4%, under the 10% threshold; token rank does not drop anywhere.
- The class probes reproduce the gates: CRIC box 0.681 frozen, 0.667 E4b, 0.676 E5b; SIPaKMeD box 0.975, 0.974, 0.973. Herlev box rises (0.611 to 0.634 and 0.660), but from one pretraining seed each.

Reading: E4b and E5b changed the last blocks without discarding what frozen MedSigLIP carried, and without adding anything a linear probe can use on CRIC. "Training the tower costs global information", the reading written under E4b and E5b, is wrong as stated: the tokens kept it, and the pooling head that was not trained with them no longer reads it as well. By the rule fixed in the E8 plan, E8's Herlev condition is judged on `meanpool` (frozen 0.747 ± 0.031).

### E6: the indicator-light toy, measured

A blog post ("Latent SSL doesn't touch grass", jchencxh.github.io, 2026-12-13) argues, with a thought experiment and no measurements, that two-view LeJEPA has no reason to encode a feature it can match its targets without. In the toy, a panel holds dial A, dial B and a light that is green when B = A and red when B = A + 1 (mod 8). With dial B covered, B can only be read from A and the light. A reply in a discussion of the post suggests masking would fix it. E6 builds the toy (64 px panels, a 6-block ViT on 8 px patches) and trains six arms with the same steps (4000), batch (256) and optimiser:

| Arm | Objective |
| :--- | :--- |
| `lejepa` | Two views (tint; flip and tint), LeJEPA: view-matching MSE to the views' mean plus SIGReg (lambda 0.05, 256 slices) |
| `lejepa_mask` | The same, and each view also loses 1 to 3 random grey rectangles |
| `ijepa` | I-JEPA: 4 target blocks of 10 to 20% of the grid, EMA target encoder, narrow predictor |
| `mae` | Masked autoencoder: 75% of patches hidden, normalized pixels of the hidden patches predicted |
| `supervised` | Cross-entropy on A, B and the light, with dial B covered half the time (ceiling) |
| `random` | The untrained encoder (floor) |

Two light conditions: 8 px at full colour, and 3 px at 15% contrast to the grey background (the faint, task-relevant feature). Probes read the tokens pooled to a 2 x 2 grid, on fixed probe panels (20,000 train, 5,000 validation, 5,000 test): the E3 linear probe and a one-hidden-layer MLP probe, for A, B and the light, on full panels and with dial B covered. 3 seeds.

Primary readouts. B with dial B covered is an AND of A and the light, which a linear probe cannot compute even when both are encoded (in a smoke run, every arm sat near 0.45 with the linear probe while the light was decodable), so it is read with the MLP probe. The light itself is read with the linear probe on full panels.

- **The post's failure is reproduced** for an arm if, with the faint light, its linear light accuracy on full panels is at most 0.6 while its A accuracy is at least 0.9, and its covered-B MLP accuracy is at most 0.6. `supervised` must reach 0.95 on covered B, or the toy is broken.
- **Masking fixes it** if `lejepa_mask` beats `lejepa` on covered B (MLP) by at least 0.2 and by more than 2 seed sd.
- **Reconstruction keeps it** if `mae` beats both `lejepa` and `ijepa` on the faint light by more than 2 seed sd.
- `random` is the floor: a learned arm below it on the light has discarded what random features carried.

### E6 outcome (2026-12-29, 3 seeds)

None of the three pre-registered results holds, and the toy is sound (`supervised` reaches 1.000 on covered B). With the faint light:

| Arm | A, linear | light, linear | covered light, MLP | covered B, MLP |
| :--- | ---: | ---: | ---: | ---: |
| `lejepa` | 0.902 ± 0.008 | 0.902 ± 0.009 | 0.506 ± 0.003 | 0.489 ± 0.004 |
| `lejepa_mask` | 0.793 ± 0.070 | 0.683 ± 0.010 | 0.675 ± 0.038 | 0.435 ± 0.097 |
| `ijepa` | 0.819 ± 0.010 | 0.560 ± 0.003 | 0.517 ± 0.010 | 0.471 ± 0.009 |
| `mae` | 0.995 ± 0.003 | 0.715 ± 0.026 | 0.516 ± 0.004 | 0.500 ± 0.002 |
| `random` | 0.962 ± 0.006 | 0.720 ± 0.008 | 0.689 ± 0.015 | 0.528 ± 0.017 |

- **The post's failure is not reproduced** under the rule. Two-view LeJEPA keeps the faint light (0.902 linear, above the random floor of 0.720). `ijepa` is the arm that drops it (0.560, below the floor), but its A accuracy (0.819) misses the rule's 0.9.
- **Masking does not fix it.** `lejepa_mask` is below `lejepa` on covered B (0.435 against 0.489 faint, 0.459 against 0.895 bright). Invariance to grey rectangles also costs dial A (0.646 linear with the bright light, against 0.916).
- **Reconstruction does not keep it better.** `mae` (0.715) beats `ijepa` on the faint light but not `lejepa`, and sits at the random floor.
- Covered B fails for every self-supervised arm with the faint light because the light itself becomes unreadable once dial B is covered (covered light 0.51 to 0.52 for `lejepa`, `ijepa` and `mae`, against 0.90, 0.56 and 0.72 on full panels). Only `lejepa_mask`, which saw occluders in training, keeps it (0.675), near `random` (0.689). The grey disc is out of distribution for arms that never saw an occluder, and it wipes out a 15% contrast signal elsewhere in the panel. So the covered-B readout measures robustness to the occluder as much as what was encoded.
- With the bright light, the untrained encoder already solves covered B (0.993 MLP). `mae` (0.996) and `lejepa` (0.895) keep that, while `ijepa` (0.492) and `lejepa_mask` (0.459) lose it, mostly through dial A.

Reading: in this toy, discarding a faint task-relevant feature is a property of I-JEPA's block prediction with an EMA target, not of two-view LeJEPA, and occlusion-style masking makes things worse, not better. The toy is small and pixel-easy (random features are a strong floor), so this argues against the post's specific claim; it does not show that LeJEPA keeps every such feature in general.

### E8: four objectives on the E4b setup

Same slides, windows, steps (3000), batch (32), 8 trained blocks, tower learning rate 1e-4 and gate as E4b, now with 3 pretraining seeds per arm (E4b had one):

1. `mse`: E4b again (residual targets from the frozen tower, MSE). Same code path and seeds as E4b, so pretraining seed 0 repeats E4b.
2. `self_sigreg`: LeJEPA-style, with targets from the student's own full-window tokens instead of the frozen tower's, and SIGReg (lambda 0.05, 256 slices) on a learned linear projection (1152 to 256) of the window's mean token. Loss = 0.95 MSE + 0.05 SIGReg. Gradients flow through both the context and the target side, as in LeJEPA; there is no stop-gradient and no EMA. The targets are the raw student tokens (no residual, no layer norm), because a layer-normed residual of the student's own tokens could be driven to zero and blow up. SIGReg sees only 32 windows per step, and it constrains only the mean token, so the residual tokens could still collapse to something that depends only on position. The effective rank (RankMe) of the student's residual tokens is logged during training and measured on held-out windows at the end, against the frozen tower's, so a collapse is read as a collapse and not as a result.
3. `mse_pixels`: E4b plus a pixel term (weight 1): a second masked predictor (width 384, depth 2) on the student's context tokens predicts the MAE-normalized pixels (14 x 14 x 3) of the target patches.
4. `mim`: masked image modelling with no latent target (SimMIM-style). The target patches (E4b's 4 blocks of 20 to 30%) are replaced by a learned mask token after the patch embedding and before the position embedding, so the hidden positions keep their position. A linear head on the student's output predicts their MAE-normalized pixels. The frozen trunk sees the mask token, and the token's gradient runs back through it. This is the masked-autoencoder arm that E1 planned and never ran.

Pass rule, fixed now: student box tokens beat frozen box tokens on CRIC 6 classes (best window) by more than the seed spread (frozen 0.681), and the Herlev transfer is not worse than frozen by more than the seed spread. Which Herlev input is judged depends on E7 H1 and is fixed before E8 runs: `pooled` (frozen 0.772) if H1 fails, `meanpool` if H1 holds. H1 held, so the Herlev input is `meanpool` (frozen 0.747 +- 0.031). The MedGemma stage runs only for an arm that passes.

Aggregation, fixed before E8 runs, since there are now two spreads. Every gate number is first averaged over the 3 split seeds. An arm's score is the mean over its 3 pretraining seeds. Its spread is the larger of the sd over pretraining seeds and the frozen tower's sd over split seeds (0.016 for CRIC box at w512, 0.031 for Herlev meanpool). The best CRIC window is the one with the highest arm score. CRIC passes if arm minus frozen exceeds the spread; Herlev passes if arm is at least frozen minus the spread. `medjepa e8-report` applies this rule, and `scripts/e8_run.sh` and `scripts/e8_report.sh` run E8. At about E4b's 1.7 hours per arm and seed, all 12 runs take about 20 hours. `self_sigreg` and `mim` backpropagate through every token of the window, so they will run slower.

### E9: echo (blocked)

The strongest outside evidence for JEPA is on echo video (EchoJEPA). E9 would compare the released EchoJEPA-L, MedSigLIP on frames, VideoMAE and a supervised model at 1%, 10% and 100% of the labels, for ejection fraction and view. No echo data is on Spark. EchoNet-Dynamic (Stanford AIMI) and CAMUS (CREATIS) both need registration and allow non-commercial research use only.
