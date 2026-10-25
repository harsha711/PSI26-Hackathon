# Scout: what made synthetic data pay off elsewhere, and what's missing from our plan

Desk research, 2026-10-24 ~10:30. Tags: [P] = I read the primary text or code this session · [S] = from a search summary or abstract only, numbers not double-checked · [G] = my own inference or recollection, treat it as a prior.
Already covered in earlier notes (not repeated here): SynthSeg ablations, Tobin/Tremblay/Prakash domain randomization, SimGAN, the "5–20 % real" mixing number, AnyStar, pretrain→fine-tune vs mixed (see `2026-10-23-2330-scout-synthseg-dr-simgan.md`).

## Plain-language summary

1. **In driving, synthetic data won through three things: lots of it, a realistic look, and then letting the model teach itself on unlabeled real images.**
   - *Volume:* a car detector trained only on 50k game images beat the same detector trained on 3k real Cityscapes images; 10k game images did not. One fake image is worth less than one real image (Driving in the Matrix).
   - *Some real:* game data plus 1/3 of the real set beat the full real set (Playing for Data, CamVid).
   - *Self-teaching:* the biggest single jump in synthetic→real segmentation came from the model labelling unlabeled real images and retraining on its own confident guesses. GTA→Cityscapes went from 45.6 to 58.2 mIoU, and to 68.3 with the full DAFormer recipe. The technical names are *self-training* or *pseudo-labelling* with a *mean teacher*. Pixel-level restyling (CyCADA) recovered only ~40 % of the gap.
   - We already have the realism lesson (learned painter 0.277 vs hand-built 0.168). **Self-training is the big lesson we haven't tried.** It needs no extra annotation.
2. **Our mixing problem is a known one: the two label sources follow different rules.** Driving papers that merge datasets mark anything one source didn't label as "don't care", so it adds nothing to the loss. That's the *ignore label* (255 in Cityscapes). Ours is the same situation: synthetic tiles label every cell, real tiles leave tissue unlabeled. **Cellpose has no ignore option, but a ~20-line monkeypatch adds one** (exact recipe below). I checked it against the current `train.py`, `dynamics.py` and `transforms.py`. With it we can (a) train on whole real images without teaching "unlabeled tissue = background", (b) mix synthetic and real without the conflict, and (c) learn from sparse annotation.
3. **Scattered annotation beats a fully drawn patch.** With the same number of annotated cells, labelling a few cells in each of many images beat labelling every cell in one image by a wide margin (0.691 vs 0.380 SBD on CVPPP plant leaves; Wolny et al., CVPR 2022, from the PlantSeg group). On plant ovules, 10 % of objects annotated got most of the way to full supervision. Cellpose 2.0: 100–200 corrected cells (about 1–2 h of a person's time) got close to the best accuracy when the model was trained with a human in the loop. **This gives the biologists a concrete protocol:** "click ~100–300 scattered cells, we train with the rest ignored." It is the most direct "spare the annotators" result we can produce, and it holds even if synthetic data never beats real.
4. **Self-training on cell images helps a weak model a lot and a strong one barely.** SelfAdapt (ICCVW 2025, a Cellpose extension) lifted stock Cellpose from 0.415 to ~0.50 AP@0.5 on LiveCell and from 0.603 to 0.76 on TissueNet nuclei. On top of a supervised fine-tune, the gain was ~0 to +0.01 (0.695 → 0.704). For us: big expected gain starting from the synthetic-only models (0.168 / 0.277), small on top of ft_real.
5. **One thing to measure before the rest:** does unannotated tissue *look* different (blurry, damaged, tissue edge), or did annotators skip it arbitrarily? If it looks different, the strict metric's "don't predict there" is learnable, and the synthetic generator can imitate it. If not, the ~0.05 that tile selection gains under the strict metric (E08) mostly rewards a cautious model, and the ignore-rule AP is the honest number for the annotation-sparing claim.
6. **Killed for the weekend:**
   - batch-norm statistics adaptation (Cellpose-SAM is a ViT with LayerNorm, so there are no BN statistics to adapt)
   - diffusion painters (5,000-epoch training)
   - transcript-based segmenters (Proseg, Baysor, BIDCell) as label sources: animal-cell assumptions, install cost, and our cells keep their RNA in a thin rim around a vacuole
   - PlantSeg (wall-stain models, and our stain isn't a wall stain)
   - Cellpose 3 restoration (our images aren't noise-limited)
   - adversarial feature alignment

## 1. Automotive / robotics: what actually made synthetic pay off

| Source | Setup | Key number | Lesson for us |
|---|---|---|---|
| Johnson-Roberson et al., *Driving in the Matrix*, ICRA 2017, arXiv 1610.01983 [P ar5iv] | Faster R-CNN, synthetic-only (GTA) vs Cityscapes (2,975 imgs), tested on KITTI (7,481) | KITTI mAP@0.7 Easy/Mod/Hard: Sim 10k 0.554/0.383/0.290 · **Sim 50k 0.686/0.501/0.393** · Sim 200k 0.680/0.526/0.421 · Cityscapes 0.625/0.427/0.357. Authors: a sim image carries less information than a real one | We have 3,100 synthetic vs 402 real tiles (7.7×). Driving needed ~17× to beat real. D2 painting is only inference, so **more D2 tiles is cheap**, but only pays with more steps (card C7). |
| Richter et al., *Playing for Data*, ECCV 2016, arXiv 1608.02192 [P abstract] | 25k GTA frames with pixel labels | Game data + **1/3 of CamVid** train > full CamVid | The "synthetic + fraction of real ≈ full real" claim is real but was shown on CamVid, not Cityscapes (cite it correctly). Our lowdata arms test the same thing. |
| Ros et al., *SYNTHIA*, CVPR 2016; BGC from arXiv 1604.01545 [S] | real + synthetic in every batch, *balanced gradient contribution* | Adding SYNTHIA "significantly improves" segmentation. BGC = a fixed share per batch, with the dense domain steering and the other perturbing. A pedestrian paper (arXiv 2001.03032) uses 2/3 synthetic, 1/3 real per batch | Mixing *within each batch* at a fixed share is standard. Cellpose's `train_probs` gives us the share without duplicating files (card C5). |
| Hoffman et al., *CyCADA*, ICML 2018, arXiv 1711.03213 [S] | pixel- + feature-level adversarial adaptation GTA→CS | source-only 17.9 mIoU; recovers ~40 % of the gap | Restyling pixels alone leaves most of the gap; skip GAN restyling for the weekend. |
| Yang & Soatto, *FDA*, CVPR 2020 [S] | swap the low-frequency Fourier amplitude of a synthetic image with a real one's, no training | 50.45 mIoU GTA→CS (ResNet-101, multi-band + self-training); ~42 with VGG16 | A 20-line, label-free restyle for the hand-built painter (D1). It's annotation-free, unlike D2 (card C6). |
| Hoyer et al., *DAFormer*, CVPR 2022, arXiv 2111.14887 [P ar5iv] | SegFormer + self-training on unlabeled target images | source-only 45.6 → ST 51.8 → **ST + LR warm-up 58.2** → + rare-class sampling 64.0 → full 68.3. Pseudo-label weight = share of pixels with confidence > 0.968; EMA teacher α 0.99–0.999 | (1) Self-training is the largest lever. (2) Warm-up/LR mattered (+6.4), which matches our E08 "starved schedule". (3) **Rare-class sampling** ≈ oversample tiles rich in small cells, our weak bin (C5). |
| Tobin / Tremblay / Prakash | see the earlier note | | Already applied. |

**What transfers:**
- **Volume plus realism first.** Done partly; the D2 set can grow.
- **Real data in the batch, at a fixed share, with the labels made compatible** (ignore index).
- **Self-training on unlabeled real images.**
- **Oversample the rare category** (small cells).

## 2. Biomedical / microscopy

| Source | Key number | Lesson for us |
|---|---|---|
| Pachitariu & Stringer, *Cellpose 2.0*, Nat Methods 2022, PMC9718665 [P] | Pretrained fine-tune: 500–1,000 ROIs ≈ near-max. One TissueNet image: AP 0.36 → **0.68 with four 256² tiles** → 0.76 with 16. Human-in-the-loop: **100–200 ROIs, 3–5 images, 1–2 h**; total 167 manual ROIs vs 663 offline. Corrections only touch cells the model got wrong | The "few annotations suffice" curve is the frame for our lowdata result. Report it **in cells annotated**, not % of tiles. |
| Wolny et al., *Sparse object-level supervision (SPOCO)*, CVPR 2022, arXiv 2103.14572 [P HTML] | Same object budget: **sparse (16 objects over 16 images) 0.691 vs dense (one image, 16 objects) 0.380 SBD**. Ovules ARand: 10 % objects 0.069 vs full 0.048 (PlantSeg 0.046). Ovules→Stem transfer: other-domain only 0.227 → + **1 % target objects 0.141**, 10 % 0.106 (target-only 0.074). Unlabeled pixels are excluded from "background" | (a) Scattered annotation >> dense patches. (b) "Pretrained elsewhere + 1–10 % of target objects" closes most of the gap, which is the role synthetic + sparse real could play. Needs an ignore-aware loss (C2). |
| Reith et al., *SelfAdapt*, ICCVW 2025, arXiv 2508.11411, code github.com/Kainmueller-Lab/self_adapt [P HTML] | Cellpose cyto2/nuclei, label-free: LiveCell 0.415 → 0.48–0.50; TissueNet cyto 0.324 → 0.39; nuclei 0.603 → 0.76. On top of supervised fine-tunes: 0.695 → 0.70. Recipe: flip/rot90 teacher-ensemble, masks the 20 % most uncertain pixels, EMA 0.99, L2-SP to the start weights, 25k iterations, label-free stopping (FN rate, embedding drift) | Self-training works for Cellpose-style flow models. Their code targets Cellpose 2 (U-Net), so for cpsam we'd do **offline** pseudo-labelling with our own train_seg (cheaper, no EMA loop). Expect a large gain from weak teachers and little from ft_real. |
| Eschweiler et al., DDPM for fully annotated microscopy, PLOS Comp Biol 2024, PMC10906858 [P] | Cellpose trained on 200 diffusion-made images ≈ the generalist model. **70–80 % of real samples replaceable by synthetic** at equal accuracy. A domain gap remained on 3D *A. thaliana* meristem. Dim cells were the failure mode. 5,000-epoch DDPM | Supports "learned painter > procedural" and "partial replacement, not full". Too slow to train this weekend. |
| Yu et al., *NuDiff*, MICCAI 2023, arXiv 2310.14197 [S] | 10 % labeled + diffusion synthetic ≥ fully supervised (Dice +0.9, AJI +1.3 over full; Hover-Net) | Same message, histology. Not buildable in 24 h. |
| Fujii et al., PU pseudo-label selection for cell detection with incomplete annotation, MICCAI 2021, arXiv 2107.09289 [S] | Masking the loss on unannotated areas cuts false negatives but **raises false positives**; fixed by adding confident pseudo-positives and reliable pseudo-background | Plain ignore-masking will make the model predict more cells in unannotated tissue (bad for strict AP). Pair it with pseudo-labels (C2 + C4). |
| Co-mining (Wang et al., AAAI 2021) [S] | Sparse-annotation detection: the usual fixes are re-weighting negatives or turning unlabeled regions into ignore regions; mining pseudo-labels adds +1.4–2.1 AP | Same pattern as above. |
| Cellpose-SAM (Pachitariu, Rariden & Stringer, bioRxiv 2025) [S] | Robust to channel order, size, noise, blur; cpsam_v2 "predicts fewer spurious masks in low-contrast regions" (README) | cpsam_v2 already leans conservative in dim tissue, which partly explains strict-metric behaviour. |
| BIDCell (Nat Commun 2024), Proseg (Nat Methods 2025), Baysor [S/P README] | Proseg needs per-transcript prior assignments or `--cellpose-masks` for initialization; `cargo install proseg`. BIDCell needs a single-cell reference + DAPI | **Kill.** Best case, they refine masks we already have; their assumptions (compact RNA clouds) don't fit vacuolated plant cells. |

## 3. The mixing pitfall: our labels follow two different rules

- Driving: GTA/SYNTHIA classes missing from Cityscapes → label 255 = ignore. Multi-organ medical datasets with partial labels use *marginal* or ignore losses for the same reason [G]. The general fix: **never let one source's "not labelled" count as another source's "background".**
- Our two sources: synthetic = complete; real = partial. A 1:1 mix teaches both "segment every cell" and "unannotated tissue is background". Under the strict metric the second rule scores better (E08: ~0.05 of AP). That explains why mixing lost the small-cell gain.
- **Three ways to fix it:**
  - (a) ignore-mask unannotated real tissue (C2)
  - (b) fill in the real labels with confident pseudo-labels, so both sources are "complete" (C4)
  - (c) make the synthetic side copy the real annotation habit: un-label synthetic cells in "skippable-looking" zones. Only valid if C1 shows the skipping is visually predictable.
- **Which metric?** Ignore-masking will probably raise ignore-rule AP and small-cell recall, and may lower strict AP. The strict metric is the organizers' score, so report both and decide with C1.

## 4. Cellpose ignore-mask patch (verified against MouseLand/cellpose main, 2026-10-24)

Facts from the source [P]:
- `train_seg(..., train_probs=None, ...)` exists. When `nimg_per_epoch != nimg`, it samples `np.random.choice(nimg, nimg_per_epoch, p=train_probs)`.
- `_process_train_test` always calls `dynamics.labels_to_flows`. That function **recomputes only if** `labels[0].shape[0] == 1 or labels[0].ndim < 3 or redo_flows`. Otherwise it uses the input as precomputed flows: 4 channels `[mask, mask>0.5, dy, dx]`.
- `_get_batch` drops channel 0. `random_rotate_and_resize` keeps only `lbl[:, -3:]`, warps it **bilinearly**, negates the last channel on flip and rotates the last two. So no extra channel survives, and the ignore flag has to live inside the cellprob channel.
- `_loss_fn_seg(lbl, y, device)` = `MSE(y[:, -3:-1], 5*lbl[:, -2:])/2 + BCE(y[:, -1], lbl[:, -3] > 0.5)`. It is looked up as a module global, so a monkeypatch works.

Recipe:
```python
from cellpose import train, dynamics
import torch.nn.functional as F
flows = dynamics.labels_to_flows([mask], device=dev)[0]   # (4,H,W): mask, cp, dy, dx
ign = unannotated_tissue_dilated2px                         # bool HxW; outside-tissue stays valid background
flows[1][ign] = -1.0; flows[2][ign] = 0; flows[3][ign] = 0
def masked_loss(lbl, y, device):
    cp = lbl[:, -3]; valid = (cp > -0.5).to(y.dtype)
    mse = ((y[:, -3:-1] - 5. * lbl[:, -2:]) ** 2).mean(1)
    bce = F.binary_cross_entropy_with_logits(y[:, -1], (cp > 0.5).to(y.dtype), reduction="none")
    return ((mse / 2 + bce) * valid).sum() / valid.sum().clamp(min=1)
train._loss_fn_seg = masked_loss          # then call train.train_seg(..., train_labels=[flows,...])
```
Self-test: with `ign` all False, `masked_loss` must equal stock `_loss_fn_seg` on a batch (to 1e-6). Bilinear blending at ignore/cell edges gives values near 0, which count as background; the 2 px dilation absorbs that. Synthetic tiles: pass plain masks, or flows with no ignore, so both sources go through the same code path.

## 5. Experiment cards (ranked by gain × P(works) / hours, for a ~24 h window)

**C1. Is unannotated tissue visually different?** (decides strict vs ignore strategy) · *Annotation-sparing: indirect*
- What: on DEV, cut 64 px patches from annotated vs unannotated tissue (tissue = smoothed PolyT > Otsu). Compare sharpness (Laplacian variance), contrast, mean PolyT and distance to tissue edge. Fit a logistic regression, report AUC, and look at 20 of each.
- Expect: AUC > 0.75 → the skipping is learnable; do C2 + C1c (copy the skip habit in synthetic). AUC ≈ 0.5 → strict-metric FPs there are noise; lead with ignore-rule AP for annotation-sparing claims.
- Cost: 45 min, CPU/Mac. Risk: low. Confidence: high (that it's informative).

**C2. Ignore-mask loss for partial labels** · *Annotation-sparing: YES (unlocks sparse annotation)*
- Knob: §4 patch; arms `ft_real_ign` (whole DEV tiles, unannotated tissue ignored, tiles chosen by ≥20 % annotated) and `ft_d2mix_ign` (D2 + real, synthetic share 0.25 via `train_probs`). Same budget as E06.
- Evidence: Cityscapes ignore index; Fujii 2021 (masking → fewer FNs, more FPs); SPOCO.
- Expect: ignore-rule AP +0.02–0.05 vs ft_real; the mix keeps small recall ≥ 0.18 and no longer trails real on ignore-rule AP. Strict AP −0.04 to +0.01 (depends on C1).
- Cost: 1.5 h code + self-test, ~45 min GPU (1 job). Risk: medium (sentinel interpolation, the strict-metric penalty).

**C3. Sparse vs dense annotation budget** · *Annotation-sparing: YES, the headline for biologists*
- Knob: needs C2. Keep K ∈ {100, 300, 1,000} DEV cells: *sparse* = random cells across all DEV images, the rest ignored; *dense* = all cells in contiguous windows with the same K. Each with and without D2 synthetic (share 0.25). Score strict + ignore-rule AP on VAL. Report "AP vs cells annotated", with ft_real (all cells) as the ceiling.
- Evidence: SPOCO 0.691 vs 0.380 at an equal budget; Cellpose 2.0 100–200 ROIs; SPOCO transfer (+1 % target objects closes ~60 % of the gap).
- Expect: sparse ≥ dense by a clear margin at K = 100–300; synthetic helps most at small K.
- Cost: 1 h script + 2 GPU jobs (~12 arms × 13 min ≈ 2.6 h total, split). Risk: medium (job count). Supersedes the tile-fraction `lowdata` design.

**C4. Offline self-training on unlabeled real tissue** · *Annotation-sparing: YES; zero-annotation if the teacher is ft_synth (D1)*
- Knob: teacher → predict DEV + SPARE whole images (no VAL/TEST pixels) at 3× with 4 flip TTAs. Keep a cell if its IoU across TTAs is ≥ 0.8 and its mean cellprob is above the 70th percentile. Pixels not claimed by a kept cell, inside tissue → ignore (C2). Train a fresh-cpsam_v2 student on pseudo-labels, with real labels overriding where present. Arms: student(ft_synth teacher) = **the annotation-free row**; student(ft_d2 teacher); optionally student(fused ft_real+d2 teacher).
- Evidence: DAFormer +12.6 mIoU from self-training + warm-up; SelfAdapt +0.07–0.16 AP from weak Cellpose teachers, ~0 from fine-tuned ones.
- Expect: ft_synth 0.168 → 0.20–0.24; ft_d2 0.277 → 0.30–0.33; on ft_real ±0.01.
- Cost: 2–2.5 h code + 1 job (~15 min inference + 2–3 × 13 min students). Risk: confirmation bias (errors reinforced). Mitigation: high threshold + ignore. Without C2, use only tiles fully covered by kept cells.

**C5. Batch share and small-cell oversampling via `train_probs`** · *Annotation-sparing: no*
- Knob: `train_probs` for the synthetic share p_syn ∈ {0.25, 0.5}, instead of copying real tiles 7×. Real tiles weighted ∝ (1 + n_small_cells)^0.5 (DAFormer rare-class sampling).
- Expect: small recall 0.15 → 0.17–0.20 for real-only; AP +0–0.02.
- Cost: 30 min + 1 job (3 arms). Risk: low. Best run together with C2.

**C6. Fourier low-frequency swap on D1 tiles (FDA)** · *Annotation-sparing: YES (uses unlabeled real pixels only)*
- Knob: per synthetic tile, replace the centred low-frequency amplitude (β = 0.01–0.05) with that of a random real DEV/SPARE tile, per channel, then clip.
- Expect: ft_synth 0.168 → 0.19–0.22; below D2. Gives an annotation-free painter row next to D2.
- Cost: 40 min + 1 arm. Risk: ringing or seam artifacts at large β; check side-by-sides.

**C7. More D2 tiles plus more steps**
- Knob: D2 paints 15k mesh masks (inference only); ft_d2 at 3,000 steps vs 1,000.
- Evidence: Sim 10k → 50k jump; Tremblay saturation ~10k.
- Expect: +0.01–0.03; it can't separate data from steps unless a 3k-tile × 3,000-step control is run.
- Cost: 30 min + 1 job. Confidence: low-med.

**Parked / killed:**
- CUT/CycleGAN unpaired painter: 3–4 h, geometry-hallucination risk; only if C6 shows that appearance is the gap.
- AdaBN: there are no BN layers to adapt.
- Diffusion painters: training time.
- Proseg/Baysor/BIDCell: assumptions and install cost.
- PlantSeg: needs a wall stain.
- Cellpose 3 restoration: our images aren't noise-limited.
- ADVENT/CyCADA feature alignment: GAN training; ~40 % of the gap at best.

## Sources
- Johnson-Roberson et al. 2017: https://arxiv.org/abs/1610.01983 (ar5iv HTML)
- Richter et al. 2016: https://arxiv.org/abs/1608.02192
- Ros et al. 2016 SYNTHIA: https://openaccess.thecvf.com/content_cvpr_2016/html/Ros_The_SYNTHIA_Dataset_CVPR_2016_paper.html; BGC: https://arxiv.org/abs/1604.01545; https://arxiv.org/abs/2001.03032
- CyCADA: https://arxiv.org/abs/1711.03213
- FDA: https://openaccess.thecvf.com/content_CVPR_2020/html/Yang_FDA_Fourier_Domain_Adaptation_for_Semantic_Segmentation_CVPR_2020_paper.html
- DAFormer: https://arxiv.org/abs/2111.14887
- Cellpose 2.0: https://pmc.ncbi.nlm.nih.gov/articles/PMC9718665/ (doi 10.1038/s41592-022-01663-4)
- SPOCO: https://arxiv.org/abs/2103.14572
- SelfAdapt: https://arxiv.org/abs/2508.11411 ; https://github.com/Kainmueller-Lab/self_adapt
- Eschweiler et al. 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC10906858/
- NuDiff: https://arxiv.org/abs/2310.14197
- Fujii et al. 2021: https://arxiv.org/abs/2107.09289 ; Co-mining: https://arxiv.org/abs/2012.01950
- Cellpose-SAM: https://www.biorxiv.org/content/10.1101/2025.04.28.651001 ; README https://github.com/mouseland/cellpose
- Cellpose source checked: https://raw.githubusercontent.com/MouseLand/cellpose/main/cellpose/{train,dynamics,transforms}.py
- BIDCell: https://github.com/SydneyBioX/BIDCell ; Proseg: https://github.com/dcjones/proseg
