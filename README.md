# PSI26-Hackathon

## Branch `pratham`: evaluation kit, synthetic data and Hazel setup

| Folder | What's in it |
|---|---|
| `ncpsi_eval/` | Evaluation + training kit (split guard, crops, Cellpose runs, metrics, paired comparison), synthetic renderer (`render.py`), mesh slicer (`mesh_slice.py`), multi-scale merge, pipeline scripts |
| `ncpsi_eval/EXPERIMENT_LOG.md` | **Start here:** every experiment, why it was run, what happened, all VAL numbers |
| `ncpsi_eval/figs/` | Real-vs-fake renderer previews, mesh-slice synthetic previews |
| `ncpsi_eval/results/` | `results.csv` (every scored run), inventory, mask provenance, both frozen splits, crop / slice / synthetic manifests, training logs |
| `ncpsi_eval/logs/` | Pipeline logs (progress bars stripped) |
| `hazel/` | Slurm job scripts for NC State Hazel: packed env, GPU hold, notebooks, data checksum |
| `docs/` | Team setup guide (hack04 VM + Hazel), server findings, team playbook |
| `notebooks/` | The three starter notebooks combined into one |

Headline so far (VAL, callus 1, 2, 6, 10; TEST untouched): stock Cellpose-SAM 0.237 AP@0.5;
fine-tuned on 3 real samples 0.47; with ds2 + ds3 merged inference and mesh synthetic data 0.485.
Details and caveats in the experiment log.
