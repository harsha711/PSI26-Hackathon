adit_v3 (Cellpose-DINO pretrained on GAN-refined synthetic data, fine-tuned on real; adit_v2 pipeline):
final candidate for the team TEST run. Uses our synthetic pipeline in training; same inference as adit_v2.
Files: model.pt (weights, 1.2 GB), card.txt (everything the scorer needs), predict.py (image -> final mask, reproduces
the card's VAL number). Run: python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
Needs Cellpose 4.2.1.1, Python >= 3.11, dinov3 (pip install git+https://github.com/facebookresearch/dinov3), opencv.
