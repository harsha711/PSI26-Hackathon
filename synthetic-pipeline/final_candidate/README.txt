adit_v1 (Cellpose-DINO, real5, 3-scale merge + TTA): final candidate for the team TEST run.
Files: model.pt (weights, 1.2 GB), card.txt (everything the scorer needs), predict.py (image -> final mask, reproduces
the card's VAL number). Run: python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
Needs Cellpose 4.2.1.1, Python >= 3.11, dinov3 (pip install git+https://github.com/facebookresearch/dinov3).
