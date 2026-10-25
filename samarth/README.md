# samarth/ — Samarth's PSI26 work

Start with **[FINDINGS.md](FINDINGS.md)**. It covers the results, the measured callus facts, how this relates to the `harsha` and `synthetic-pipeline` branches, and a split conflict the team needs to decide.

- `psi/`: synthetic generator (geometry, render, make_dataset), learned painter (p2p, pix2pix trained on DEV), audit (analyze, measure), scorer (evaluate), Cellpose wrappers (cp: fine-tune, multi-scale merge, size-based model fusion), team split (splits)
- `research/`: DIRECTIONS (every approach tried or considered), RESULTS, BACKLOG, QUEUE, and research notes
- `figs/`: real vs synthetic side-by-sides, contact sheet, measurement plots
- `web/` + `server/`: Cell Studio, the demo site (React) and its live API (FastAPI). Start with [web/HANDOFF.md](web/HANDOFF.md)
- `design/`: first mockup and the 3D-slice reference image
- `claude/`: Claude Code agents and skills used for the research (copy into `.claude/` to use)

Quick start (Python 3.12; numpy scipy scikit-image trimesh shapely tifffile matplotlib, plus cellpose 4.2.1.1 for scoring):
```bash
PSI_DATA=/path/to/hackathon-data python -m psi.make_dataset --meshes $PSI_DATA/root/3d/root.ply:1 --n 250 --out synth/test
python -m psi.analyze synth/test        # audit against real callus tiles (needs callus 9 and 1)
```
