# Scout: smallest reliable Cellpose-SAM fine-tune on a shared T4

Phase P0-setup. Pipeline step: fine-tuning. Date 2026-10-23.

## Plain-language summary
- Cellpose-SAM is a big image model (about 312M numbers to learn, 305M of them in a "ViT-L" vision-transformer encoder). It looks at 256x256 pixel squares, cut into 8x8 patches, so 1,024 patches go through 24 layers at once. Training it means keeping the model, a copy of its gradients, and two extra copies for the optimizer (AdamW) in GPU memory. The authors say batch size 1 fits in 8-12 GB, so on a T4 shared by four people we should use batch size 1 and check `nvidia-smi` first.
- In Cellpose a training "epoch" is NOT a pass over all your tiles unless you leave `nimg_per_epoch` at default. Total work = `n_epochs x nimg_per_epoch` tiles seen. The default 100 epochs x 600 tiles = 60,000 tile-steps. That is hours on a T4. For the weekend, plan roughly 5,000-10,000 tile-steps per run.
- Nobody has published T4 timings. Our time numbers below are ESTIMATES from FLOP counting, not measurements. Measure 20 steps on the VM before committing.
- The T4 has no native bfloat16 (the Cellpose 4 default, `use_bfloat16=True`). It can be emulated and slow. We must time bf16 vs fp32 for 20 steps, because the default may be the slow choice.
- Cellpose does NOT resize crops while training (`rescale=False`), so our own 3.3x downsample to about 35 px cells is the right way to put cells in the range the model knows (7.5-120 px, mean 30).
- `cyto3` is worth keeping only as an insurance policy, not a main track.

## 1. train_seg signature (cellpose main, 4.2.x), verbatim
```
train_seg(net, train_data=None, train_labels=None, train_files=None,
  train_labels_files=None, train_probs=None, test_data=None, test_labels=None,
  test_files=None, test_labels_files=None, test_probs=None, channel_axis=None,
  load_files=True, batch_size=1, learning_rate=1e-5, SGD=False, n_epochs=100,
  weight_decay=0.1, normalize=True, compute_flows=False, save_path=None,
  save_every=100, save_each=False, nimg_per_epoch=None, nimg_test_per_epoch=None,
  rescale=False, scale_range=None, bsize=None, min_train_masks=5,
  model_name=None, class_weights=None)
```
Behaviour read from the source (https://raw.githubusercontent.com/MouseLand/cellpose/main/cellpose/train.py, summarised by a fetch tool, so re-check on the VM with `inspect.getsource(train.train_seg)`):
- `bsize=None` resolves to 256 for cpsam; any other explicit value errors.
- `rescale=False`: no diameter-based resizing. `normalize=True`: per-image 1-99 percentile, applied per crop.
- `min_train_masks=5`: tiles with fewer masks are dropped with a warning.
- LR ramps up linearly over the first 10 epochs, then stays constant; halved in stages for runs over 99 epochs.
- AdamW over ALL parameters, no freezing, no GradScaler. Forward runs under `torch.autocast` with `net.dtype`; loss outside autocast. If the net is bf16 it is switched to fp32 for training and restored after.
- Test loss is evaluated only every 5 then 10 epochs. The notebook leaves test data out "to speed up training".
- Output: `save_path/models/<model_name>` (default save_path = current dir; default name a timestamp). Returns `(path, train_losses, test_losses)`. `save_every=100` means a 30-epoch run saves only at the end; fine.
- `CellposeModel(gpu=False, pretrained_model="cpsam_v2", ..., use_bfloat16=True)`; `eval(batch_size=8, tile_overlap=0.1, flow_threshold=0.4, cellprob_threshold=0.0, normalize=True, diameter=None, resample=True)` (https://raw.githubusercontent.com/MouseLand/cellpose/main/cellpose/models.py).

Official fine-tune notebook (https://github.com/MouseLand/cellpose/blob/main/notebooks/train_Cellpose-SAM.ipynb): `batch_size=1, n_epochs=100, learning_rate=1e-5, weight_decay=0.1, nimg_per_epoch=max(2, len(train_data)), model_name="new_model"`, no test data passed. Reload with `models.CellposeModel(gpu=True, pretrained_model=new_model_path)`; evaluate with `model.eval(test_data, batch_size=32)` and `metrics.average_precision` at IoU 0.5.
Docs (https://cellpose.readthedocs.io/en/latest/train.html): same defaults; warn that retraining from a previous retrain biases toward earlier images; training images are not resized, so test diameters should match training ones; per-crop normalization can differ from full-image normalization (workaround `normalize={"tile_norm_blocksize":128}` or custom percentiles).
Another public example: a 13-image, 1,069-mask hemocytometer fine-tune with lr 1e-5, wd 0.1, 60 epochs, batch 1 (https://huggingface.co/LiangLabUMB/cellposecellcounter).

## 2. Memory and time on a T4 (ESTIMATES)
Sources: paper (https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1.full): ViT-L, 24 blocks, dim 1024, 305M of 312M params, 256x256 input, patch 8, global attention; "fine-tuning can run with batch size 1 on GPUs with 8-12 GB VRAM (Table S2)"; pretraining was 20 h on 8 H200. Benchmark page (https://cellpose.readthedocs.io/en/latest/benchmark.html) has training-vs-GPU plots only as images, with no T4 and no cpsam text numbers.

Memory (my arithmetic): fp32 weights 1.25 GB + grads 1.25 GB + AdamW state 2.5 GB = about 5 GB before activations. Activations at batch 1, 1,024 tokens, 24 layers are about 1-3 GB. Expect about 6-9 GB; consistent with the paper's 8-12 GB. Batch 2-4 may fit but not on a shared GPU. If a teammate holds 8+ GB, we OOM.
Time (my arithmetic): forward about 2 x 3.0e8 params x 1,024 tokens = 0.6 TFLOP plus attention about 0.1 TFLOP, so about 0.7 TFLOP; train step about 3x = about 2.1 TFLOP per tile. T4 realistic throughput: fp32 about 5 TFLOPS, fp16 tensor cores about 15-25 TFLOPS in practice, bf16 emulated (no speedup, possibly slower). So:
| precision | per tile-step | 6,000 steps | 60,000 steps (default 100 ep x 600) |
|---|---|---|---|
| fp32 | about 0.4-0.5 s | about 40-50 min | about 7-8 h |
| fp16 (if it works) | about 0.15 s | about 15 min | about 2.5 h |
| bf16 on T4 | unknown, treat as fp32 or worse | | |
Halve speed if a teammate is also training. Sharing the GPU also means per-step time is noisy, so benchmark at the moment you launch.
Support for mixed precision: yes, built in via `use_bfloat16`; the code uses autocast of `net.dtype` and has no GradScaler. fp16 is not exposed. A hack is to set `model.net.dtype = torch.float16` before `train_seg`, but with no GradScaler small gradients may underflow: UNTESTED, card below. A June 2026 issue shows dtype handling in training was recently changed (MPS crash fixed by "training in float32 again", https://github.com/MouseLand/cellpose/issues/1343), so train_seg dtype behaviour differs between versions; trust what `inspect.getsource` shows on the VM.
Ways to save memory/time, no built-in support for any: (a) batch 1 (default); (b) freeze early encoder blocks by setting `requires_grad=False` before calling train_seg (AdamW skips params with no grad, so this saves grad and optimizer memory and time on the backward pass; layer attribute names unverified, run `print(model.net)`); (c) LoRA/QLoRA: no Cellpose support; a Chalmers thesis (https://odr.chalmers.se/items/095de56f-6b96-42f2-849b-7799a1e58a85) reports QLoRA avoided forgetting on a small set and trained in about 15 min on an A100, but implementing it (peft) is a multi-hour gamble: killed for this weekend; (d) fewer steps via `nimg_per_epoch`.

## 3. Pitfalls
- Channels in v4: "Channels are no longer an input to Cellpose-SAM"; it uses the first 3 channels and truncates the rest (https://cellpose.readthedocs.io/en/latest/settings.html). Paper: channels randomly permuted and third sometimes dropped in pretraining, so channel order is not critical. For 2-channel input pass HxWx2 with `channel_axis=-1`; for training, confirm on a 3-tile smoke test that `channel_axis` is accepted by `train_seg` and that two channels run.
- Normalization mismatch: training normalizes each crop on its own (1-99 pct). Eval normalizes the whole image. For a callus crop that is mostly dark or mostly tissue, the stretch differs. Mitigations: use the same `normalize` dict for train and eval; or pre-normalize ourselves (starter `preprocess_image`) and then pass `normalize=False`. Pick one and log it. Do not double normalize (percentile then Gaussian then percentile again is mostly harmless but changes contrast).
- Few-cell masks: tiles under 5 cells are silently dropped, so print `len(train_data)` before and after (the warning scrolls by).
- Unlabeled cells in real masks teach "background". Use fully annotated tiles only (see playbook).
- Forgetting: lr 1e-5 and few steps are the official safe regime. Mixing real and synthetic helps. Docs warn against restarting from an earlier fine-tune: always start from fresh `cpsam_v2`.
- Saving: model lands in `./models/<name>` relative to the cwd, not `save_path` parent. Set `save_path` explicitly to a teammate-proof folder, and put it in `~`, not `/opt`. Load with `pretrained_model=<that path>`.
- Per-epoch eval is expensive: pass `test_data` only if val-loss curves are wanted; use val AP after training instead (matches our protocol of picking epochs by AP). With `save_each=True, save_every=5` we can save checkpoints and pick by AP.
- RAM: `load_files=True` holds all tiles in RAM; 1,000 tiles x 256 x 256 x 2 ch float32 is about 0.5 GB plus flows (3 maps) about 0.8 GB. With only about 3 GB free, keep to 500 tiles in memory or use `load_files=False` with files on disk.

## 4. Is cyto3 worth it?
Paper says Cellpose-SAM is a better start and fine-tunes as fast or faster than cyto3, and in speed it was fastest per image on an A100. But on a T4 without bf16 tensor-core help the gap narrows: cyto3 is about 7M params (U-Net), a train step is probably 20-50x cheaper. Verdict: keep as insurance only (a 30-minute install, with no obligation). If the VM is contended and cpsam runs at under 2 steps/s... or rather if 6,000 steps would take over 1 hour, run cyto3 for the ablation table (many ablation rows x one model). Cellpose-SAM ablation runs are cheap only at about 1,500-3,000 steps each.
Install side by side (cellpose 3 final is 3.1.1.x; PyPI latest is 4.2.1.1, https://pypi.org/pypi/cellpose/json):
```
python3 -m venv ~/cp3 && ~/cp3/bin/pip install "cellpose<4" scikit-image tifffile
~/cp3/bin/python -c "from cellpose import models; m=models.CellposeModel(gpu=True, model_type='cyto3')"
```
Needs another torch install (about 2.5 GB disk); `/opt/cellpose` is a separate venv so it is untouched. v3 API: training via `train.train_seg(m.net, ..., channels=[0,0], n_epochs=..., batch_size=8, diameter or rescale)`; v3 does rescale to diameter 30. Check docs v3.1.1.1 (https://cellpose.readthedocs.io/en/v3.1.1.1/). Weights download from the internet on first use, so need outbound access (confirm).

## 5. Inference time, 3,600 x 3,600 on a T4 (ESTIMATE)
Tiles of 256 with 10% overlap: about 16 x 16 = 256 tiles x 0.7 TFLOP = about 180 TFLOP. fp32 at about 5 TFLOPS is about 35 s; fp16 about 10-15 s; plus flow integration and mask cleanup (GPU, a few tens of seconds for a dense image with 1,000+ cells). Expect 1-2 min per image at working scale; memory fine at `batch_size=8`. Lower to 4 if OOM. Full-resolution 12,000 px images would be about 11x more tiles (about 15-20 min), another reason to downsample. A 12k image downsampled 3.3x has 3,600 px: the same number.

## Cards
See the returned message.
