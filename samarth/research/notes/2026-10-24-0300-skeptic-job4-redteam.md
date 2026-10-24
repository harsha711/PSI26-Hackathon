# Skeptic: job 4 red-team + best missing experiment (Sat 03:00)

## Plain summary
Job 4 is a good menu, but as designed it will produce a table where most layer differences are inside the noise, and one small code detail would quietly break the lowdata arms. Fix four things (below), keep the rest. Best extra experiment: multi-scale inference merge (no training, cheap, a likely big win).

## 1. Red-team
1. **One seed replicate is not enough to name layers.** The replicate gives ONE noise number (full-vs-full repeat). Fine-tune seed noise on 2 VAL samples is probably +-0.02-0.04 AP, bigger than most single-layer effects. Rule to pre-register now: a layer "matters" only if its drop vs the control exceeds the control-vs-replicate gap AND the paired CI excludes 0; otherwise say "no clear difference". Cheap upgrade: make the control and the replicate two fine-tunes of the same config (ablate_a control + ablate_b replicate + job 2 ft_synth = 3 draws -> a real spread). Use all three: report mean +- range, and compare each ablation to the mean. Note the bootstrap CI only covers where-on-the-slide noise, not training-seed noise; say so on the slide.
2. **Synth-only is right for ablation** (a mix arm hides a missing layer because real data fills the gap). But synth-only AP may sit near 0.2 where everything is compressed. Do the ablations only if ft_synth in job 2 is clearly above stock 0.150; if ft_synth is at or below stock, ablating it is meaningless, so instead run the ablation on mix arms. Decision gate: look at job 2 first.
3. **Tile repaint vs section-rendered ft_synth.** Not a fair control unless you show it: the control (full layers, repainted) must be compared with job 2 ft_synth. If they differ by more than the seed gap, the repaint path changed something (edge handling, tile-level normalisation, per-tile seeds); then ablate_a is only comparable within itself. State that explicitly and always compare ablations to the repainted control, never to ft_synth. Also confirm the repaint is the same mask set and same count (3,103 tiles) and 3x scale.
4. **Lowdata traps.**
   - `cp.finetune` uses `nimg_per_epoch=min(nimg, max(len(imgs),8))`. With 10% of real tiles (few tiles) the real-only arm gets far fewer images per epoch, so fewer gradient steps than the other arms. That breaks "same step budget". Force nimg_per_epoch = NIMG (sampling with replacement) in these arms, or log steps and equalise.
   - Contiguous top strips: tissue differs top vs bottom, and DEV is only 3 samples, so 10% is ~a few hundred cells from one corner. Results depend on which corner. Take a strip per sample (as designed) but also say the number of cells. A second strip choice (bottom) for 10% real-only would show whether the curve is strip luck; if budget is tight, skip but caveat.
   - Mix arm: `k = len(syn)//len(real)` gives 1:1 sampling, so at 10% each real tile repeats about 10x more than in the full mix: overfit risk. That is a fair finding but label it. A cleaner synth+real arm keeps a fixed 1:1 ratio AND reports it.
   - Claim to make only if: synth+real at 10% >= real-only at 25-100% with paired CI excluding 0, otherwise say synthetic gives a head start but we cannot show equivalence. One run per point means curve shape is noisy; do not draw a smooth line, show points.
5. **What a judge will distrust:** (a) VAL is only 2 samples, both group B; every number here is VAL, so none are final; say TEST comes once. (b) Many arms on the same VAL = picking winners; do not pick the "best ablation" and call it generalisation. (c) Cherry-picked "most important layer" story from differences inside noise. (d) Ablating layers that, once removed, change cell density or sizes (no nuclei/cytoplasm_rim shifts which pixels are cell): masks stay the same, so it is the image appearance only, good; say that. (e) Cell size 20% too big in the generator is a confound common to all arms.

## 2. Best missing experiment: multi-scale inference merge (no training)
- Why: job 1 shows 2x recalls small cells 0.08 vs 0.01 at 6x, 6x recalls large 0.62 vs 0.22. Fine-tuned models will probably keep part of this pattern. It applies to every model and costs inference only, about 2-3 min per scale per model on VAL.
- Cost: ~10-15 min total for the best 1-2 models at 2x/3x/6x + merge (keep the larger of overlapping objects, or take small-cell masks from 2x and large from 6x, resolve overlaps by IoU>0.5). Fits inside one Hazel job alongside anything.
- Decision rule (set before running): choose the scales and merge rule on VAL once; keep it if paired CI of delta F1/AP vs the single-scale 3x of the same model excludes 0, otherwise drop it. Freeze for TEST. Do not tune the merge rule beyond 2 variants.
- Run it as soon as job 2 models exist (they have saved weights), ideally in round 2. Runner-up: two-stage synthetic -> real (one more fine-tune, 22 min; run only if ft_mix does not beat ft_real, since then the mix recipe is the weak link). The cell-size fix is cheap in code but needs a new synthetic set and retraining; only worth it if ft_synth clearly beats stock but trails ft_real, and run it as a single arm vs the control, not as a replacement.

## Experiment cards
- X1 Seed noise: add a third ft_synth draw (other seed). Cost 22 min. Decide: gives noise spread for all job 4 claims.
- X2 Fix lowdata budget: force nimg_per_epoch = NIMG in cp.finetune calls for lowdata; log step count. Cost 0. Must be done before submit.
- X3 Control-gap check: compare ablate_a full-layers vs job 2 ft_synth on VAL with paired CI; report before ablation claims.
- X4 Multi-scale merge on ft_real/ft_mix/ft_synth. Cost ~15 min. Rule above.
- X5 (gated) Switch ablations to mix arms if job 2 ft_synth <= stock + 0.03.

## Follow-ups
- (foreground) Does the repainter produce byte-identical masks and the same count as job 2's synthetic set?
- (realism-expert) If cell size matters, what fix to the generator reaches median eqd 36-41 without changing cell density?
