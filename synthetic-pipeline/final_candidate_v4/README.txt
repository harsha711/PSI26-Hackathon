adit_v4 (Cellpose-DINO warmed up on synthetic + real leaf, im, sam, nodule, root data, then fine-tuned on callus;
adit_v2 pipeline). Shareable model trained with all organs; callus validation AP@0.5 0.470 (adit_v3, the final candidate: 0.487).
Files: model.pt (weights, 1.2 GB), card.txt (training data, settings, validation scores), predict.py (image -> mask).
Run: python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
Needs Cellpose 4.2.1.1, Python >= 3.11, dinov3 (pip install git+https://github.com/facebookresearch/dinov3), opencv.
