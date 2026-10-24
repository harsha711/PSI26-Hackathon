# Research queue

`/research` takes the first open `[ ]` item that fits the current phase (AGENTS.md §2).
Markers: `[ ]` open · `[~]` in progress (with timestamp) · `[x]` done → note link.
Format: `- [ ] (agent · phase) question`

- [x] (skeptic · P0) Eval protocol for callus + `eval.py` spec → [note](notes/2026-10-23-2000-skeptic-callus-eval-protocol.md); merged as protocol v1.0
- [ ] (scout · P0 · **needs VM, light**) In cellpose 4.2.1.1: does `metrics.average_precision` use `>=` or `>` and which assignment solver? How are output label IDs ordered (seed raster vs tile order)? (Feeds the `eval.py` self-test and provenance check 4.)
- [ ] (realism-expert · P1 · **needs thumbnails from backlog #4**) Look at thumbnails and overlays of all 11 callus samples: serial sections of one callus (a split-leakage risk)? How different are tissue, stain and cell size? Which masks look hand-annotated vs Cellpose-made?
- [x] (scout · P0) Cellpose-SAM fine-tuning on a shared T4 → [note](notes/2026-10-23-2100-scout-cpsam-finetune-t4.md)
- [ ] (skeptic · P0) Fix one **normalization policy** for both training and eval: Cellpose's per-crop 1–99 percentile, or our full-image `preprocess_image` + `normalize=False`? Add it to the eval protocol before any fine-tune number is reported.
- [x] (realism-expert · P0) Layer spec for callus DAPI/PolyT → [note](notes/2026-10-23-2230-realism-layer-spec.md)
- [x] (main · P0) Pixel size / section thickness → transcripts are already in pixels, so the extent can't give µm. **Assume 0.108 µm/px** (MERSCOPE default; consistent with 30–40 px nucleus blobs) and 10 µm sections (literature). Estimates; see AGENTS.md §8.
- [x] (scout · P1) SynthSeg / domain randomization / SimGAN → [note](notes/2026-10-23-2330-scout-synthseg-dr-simgan.md)
- [ ] (skeptic · P2) For ~6k-step runs, is a 2–3 AP-point difference between ablation arms meaningful? How many seeds or bootstrap resamples, and should ablations run on a `cyto3` proxy?
- [ ] (scout · P1) Usability check on microsim and CytoPacq: install, minimal 2D example, speed, does either beat our hand-rolled optics/camera layers within 2 h?
- [ ] (scout · P2) Mask→image generators trainable in under 6 h from one paired 12k image + unlabeled real pixels (pix2pix on tiles, CycleGAN/CUT, SPADE): expected quality, geometry-preservation risk, GPU needs.
- [ ] (realism-expert · P2) Transcript coordinates → PolyT: does transcript density predict PolyT intensity well enough to use as a layer? What fraction of RNA do the detected transcripts represent?
- [x] (skeptic · P2) Red-team job 4 (ablation / lowdata design, noise floor, best missing experiment) → [note](notes/2026-10-24-0300-skeptic-job4-redteam.md); applied: step-budget fix, auto synth/mix gate, 3 ft_synth draws, multi-scale in `job4_fair`
- [x] (realism-expert · P2) Synthetic cells too big → measured per cell (real DEV median 38 px at 3× vs v3 ~52, small share 0.20 vs 0.14) and fixed by one global size factor fitted on DEV (job 5, synth_v4; RESULTS E05). Still open: does the large-cell tail need its own fix?
