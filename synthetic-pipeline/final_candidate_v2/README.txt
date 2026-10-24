adit_v2 (Cellpose-DINO, real5, 4-scale merge + TTA + plain/CLAHE input average): final candidate for the team TEST run.
Same weights as adit_v1; better inference. VAL 1+2: AP@0.5 0.481 / AP@0.75 0.240 (adit_v1: 0.464 / 0.233).
Files: model.pt (weights, 1.2 GB), card.txt (everything the scorer needs), predict.py (image -> final mask, reproduces
the card's VAL number). Run: python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
Needs Cellpose 4.2.1.1, Python >= 3.11, dinov3 (pip install git+https://github.com/facebookresearch/dinov3), opencv.
