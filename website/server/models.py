"""Which segmentation setups the server can run, and the one GPU lock they share.

A setup is a card (final_candidates/README.md). The server always offers stock Cellpose. It also offers every card it
finds under final_candidates/<name>/card.json (or the folders in $PSI_CARDS, separated by ':') whose model file is
on this machine. To add a teammate's model, copy their card folder with the model file next to card.json and
restart the server.
"""
import os
import threading
from pathlib import Path

from psi import card as cards

ROOT = Path(__file__).resolve().parents[1]
STOCK_CARD = dict(name="stock", owner="cellpose", model="cpsam_v2", channels="polyt", inference="single", scale=3,
                  cellprob_threshold=0.0, flow_threshold=0.4, isolation_gap=None, val_ap_expected=0.150,
                  notes="Stock Cellpose-SAM, PolyT at 3x, defaults: the honest baseline.")
GPU = threading.Lock()          # one Cellpose job at a time: the laptop GPU is shared by every request


def card_dirs():
    extra = [Path(p) for p in os.environ.get("PSI_CARDS", "").split(":") if p]
    return [ROOT / "final_candidates", *extra]


def discover():
    """→ {id: dict(card, model, ready, why)} for stock plus every card found on disk."""
    out = {"stock": dict(card=cards.validate(dict(STOCK_CARD)), model="cpsam_v2", ready=True, why="")}
    for d in card_dirs():
        for f in sorted(d.glob("*/card.json")) if d.is_dir() else []:
            try:
                c, m = cards.load(f)
                out[c["name"]] = dict(card=c, model=m, ready=True, why="")
            except cards.CardError as e:
                out[f.parent.name] = dict(card=None, model=None, ready=False, why=str(e))
    return out


class Registry:
    def __init__(self):
        self.entries = discover()
        self._nets = {}

    def public(self):
        rows = []
        for k, e in self.entries.items():
            c = e["card"] or {}
            rows.append(dict(id=k, owner=c.get("owner", ""), val_ap=c.get("val_ap_expected"), ready=e["ready"],
                             channels=c.get("channels"), describe=cards.describe(c) if c else "", why=e["why"]))
        return rows

    def runner(self, mid, gpu=True):
        e = self.entries.get(mid)
        if not e or not e["ready"]:
            raise KeyError(f"model '{mid}' isn't available on this machine" + (f": {e['why']}" if e else ""))
        c = e["card"]
        if c["inference"] == "script":
            return c, None
        if e["model"] not in self._nets:                      # load each network once, keep it warm
            from psi import cp
            self._nets[e["model"]] = cp.model(path=None if e["model"] in cards.STOCK else e["model"], gpu=gpu)
        return c, cards.Runner(c, e["model"], net=self._nets[e["model"]], gpu=gpu, log=lambda *a: None)
