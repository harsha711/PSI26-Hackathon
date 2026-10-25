"""Hazel job 9 (v3, team split): the final exam. Frozen candidate setups ("cards", see final_candidates/README.md)
are verified on VAL, then, only when switched on explicitly after the team freeze, scored ONCE on the sealed TEST.

Menus (PSI_EXP):
  verify  VAL 1,2 only. Creates two cards if missing:
            stock       cpsam_v2, PolyT, 3×, Cellpose defaults (expected 0.150)
            samarth_v2  r3_tiles (recipe v2), PolyT, merge 2×3×6, cellprob 1.0, flow 0.4, isolation gap 2
                        (job 8 clean: expected 0.435)
          Runs every card in $PSI_FINAL_DIR (default psi_hackathon/final_candidates/<name>/card.json), scores it with
          job 1's scorer (run final_<card>), flags |AP − val_ap_expected| > 0.01 as DOES NOT REPRODUCE, and prints
          STRICT-metric paired CIs vs stock and vs samarth_v2. Also re-scores our ladder (r3_tiles 3× default,
          2×3×6 default, 3× tuned, and samarth_v2 = 2×3×6 tuned) with strict CIs, to re-check job 7/8 decisions
          that were made with the lenient instrument (RESULTS E16). VAL predictions → final_preds/val/*.npz.
  test    TEST 5,7,8,11, once. Refuses unless PSI_RUN_TEST=YES; refuses if final_test_done.json exists unless
          PSI_TEST_FORCE=YES; refuses if any card is invalid, or changed since (or never) verified. Appends who/when/
          which cards to test_access.log BEFORE any TEST file is read. Writes final_test.json + a table and saves
          predictions → final_preds/test/. QUICK (Mac): no TEST data, VAL callus_1 is a logged stand-in.

Strict CIs: paired block bootstrap of strict F1 (every unmatched prediction counts; strict AP = F1 / (2 − F1)),
from the _blocks_strict.npy files score_pred now saves. The old _blocks.npy (ignore-rule F1) is shown next to it.
TEST samples are never opened by any other menu (guarded in load_sample below).
"""
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import DATA, OUT, QUICK, blocks, log, pooled, score_pred, split_lists, strict_delta_ci  # noqa: E402
from job6 import diagnostic, load  # noqa: E402

from psi import card as cards  # noqa: E402

EXP = os.environ.get("PSI_EXP", "verify")
HAZEL_FINAL = "/gpfs_common/share01/nwiai/psi_hackathon/final_candidates"
FINAL = Path(os.environ.get("PSI_FINAL_DIR") or (OUT / "final_candidates" if QUICK else HAZEL_FINAL))
PREDS = OUT / "final_preds"
VERIFY_JSON = OUT / "final_verify.json"
TEST_JSON = OUT / "final_test.json"
TEST_PROGRESS = OUT / "final_test_progress.json"
VERIFY_PROGRESS = OUT / "final_verify_progress.json"
DONE = OUT / "final_test_done.json"
ACCESS = OUT / "test_access.log"
README = Path(__file__).resolve().parent.parent / "final_candidates" / "README.md"
TOL = 0.01                       # |VAL AP − expected| above this = does not reproduce
QUICK_SCALES = (3, 6)            # the Mac skips 2× passes (too slow on CPU/MPS); logged per card
R3 = OUT / "models" / "models" / "r3_tiles"
BASE_CARD, OURS = "stock", "samarth_v2"
NB = 1000                        # bootstrap draws

DEFAULT_CARDS = {
    "stock": dict(name="stock", owner="samarth", model="cpsam_v2", channels="polyt", inference="single", scale=3,
                  cellprob_threshold=0.0, flow_threshold=0.4, isolation_gap=None, val_ap_expected=0.150,
                  notes="Stock Cellpose-SAM, PolyT at 3x, defaults: the honest baseline (job 1, = harsha's 0.150)."),
    "samarth_v2": dict(name="samarth_v2", owner="samarth", model=str(R3), channels="polyt", inference="merge",
                       scales=[2, 3, 6], cellprob_threshold=1.0, flow_threshold=0.4, isolation_gap=2,
                       val_ap_expected=0.435,
                       notes="recipe v2 (job 6 r3_tiles: team 512-px crops incl. background + our optimizer), "
                             "2x3x6 merge, cellprob/flow/isolation tuned on SPARE 6,10 (job 8 clean, RESULTS E16)."),
}
_r3 = dict(owner="samarth", model=str(R3), channels="polyt", isolation_gap=None, notes="ladder (internal, VAL only)")
LADDER = {   # internal cards: VAL only, never scored on TEST; samarth_v2 is the ladder's top step
    "ladder_r3_3x": dict(_r3, name="ladder_r3_3x", inference="single", scale=3, cellprob_threshold=0.0,
                         flow_threshold=0.4, val_ap_expected=0.401),
    "ladder_r3_ms236": dict(_r3, name="ladder_r3_ms236", inference="merge", scales=[2, 3, 6], cellprob_threshold=0.0,
                            flow_threshold=0.4, val_ap_expected=0.415),
    "ladder_r3_3x_tuned": dict(_r3, name="ladder_r3_3x_tuned", inference="single", scale=3, cellprob_threshold=1.0,
                               flow_threshold=0.4, isolation_gap=2, val_ap_expected=0.410),
}
LADDER_STEPS = [   # (from, to, what the step adds)
    (BASE_CARD, "ladder_r3_3x", "fine-tuning (recipe v2) at 3×"),
    ("ladder_r3_3x", "ladder_r3_3x_tuned", "inference cleanup at 3× (cellprob 1, isolation 2)"),
    ("ladder_r3_3x", "ladder_r3_ms236", "multi-scale merge alone (E15 decision)"),
    ("ladder_r3_ms236", OURS, "inference cleanup on the merge (E16 decision)"),
    ("ladder_r3_3x", OURS, "merge + cleanup together"),
]


# ---------------------------------------------------------------- data access (TEST guard)
_TEST_OPEN = False


def load_sample(n):
    from psi import io, splits
    if n in splits.TEST and not (EXP == "test" and _TEST_OPEN):
        raise RuntimeError(f"refusing to open TEST sample callus_{n} outside the gated test menu")
    return io.load_sample("callus", n)


# ---------------------------------------------------------------- cards
def ensure_defaults():
    FINAL.mkdir(parents=True, exist_ok=True)
    for path in [FINAL] + [FINAL / n for n in DEFAULT_CARDS]:
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path, 0o2775)              # teammates (same group) can add their own cards
        except OSError:
            pass
    for name, c in DEFAULT_CARDS.items():
        p = FINAL / name / "card.json"
        if p.exists():
            log(f"card {name}: exists, left as is ({p})")
        else:
            p.write_text(json.dumps(c, indent=1) + "\n")
            log(f"card {name}: created {p}")
    if README.exists() and not (FINAL / "README.md").exists():
        shutil.copy(README, FINAL / "README.md")
        log(f"copied README.md into {FINAL}")


def discover():
    """All cards in FINAL → ({name: (card, model)}, [problems]). Folders starting with _ or . are ignored."""
    good, bad = {}, []
    for d in sorted(p for p in FINAL.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        f = d / "card.json"
        if not f.exists():
            bad.append(f"{d}: no card.json")
            continue
        try:
            card, model = cards.load(f)
            if card["name"] != d.name:
                raise cards.CardError(f"{f}: 'name' {card['name']!r} must equal its folder name {d.name!r}")
            if card["name"] in LADDER:
                raise cards.CardError(f"{f}: name {card['name']!r} is reserved for job 9's internal ladder")
            good[card["name"]] = (card, model)
        except cards.CardError as e:
            bad.append(str(e))
    return good, bad


def plan(card):
    """Scales to run → (scales or None = all, reason to skip or None). Only QUICK changes anything."""
    sc = cards.scales(card)
    if not QUICK:
        return None, None
    avail = [s for s in sc if s in QUICK_SCALES]
    if avail == sc:
        return None, None
    if card["inference"] == "merge" and avail:
        log(f"QUICK: {card['name']}: scales {sc} → {avail} (no {sorted(set(sc) - set(avail))}× on the Mac)")
        return avail, None
    return None, f"QUICK: needs {sorted(set(sc) - set(avail))}× passes, which the Mac skips"


def run_cards(todo, samples, prefix, subdir, progress_path):
    """Run + score every card on every sample. `todo` = {name: (card, model)}. A score is reused only if the card's
    digest matches the one recorded in `progress_path` (saved after every card, so a preempted job resumes).
    One card failing does not stop the others. Returns ({name: skip/failure reason}, progress)."""
    import traceback
    from psi import io
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    skipped, nets = {}, {}
    plans = {}
    for name, (card, model) in todo.items():
        use, why = plan(card)
        if why:
            skipped[name] = why
            log(f"SKIP {name}: {why}")
        else:
            plans[name] = use
    (PREDS / subdir).mkdir(parents=True, exist_ok=True)
    for n in samples:
        need = [nm for nm in plans if not ((OUT / "scores" / f"{prefix}{nm}__callus_{n}.json").exists()
                                           and progress.get(nm, {}).get(str(n)) == cards.digest(todo[nm][0]))]
        if not need:
            log(f"callus_{n}: all {len(plans)} cards already scored")
            continue
        d, p, m = load_sample(n)
        cache = {}
        for nm in need:
            if nm in skipped:
                continue
            card, model = todo[nm]
            try:
                t = time.time()
                if card["inference"] == "script":     # the owner's own predictor, on the image files
                    img = DATA / "callus" / "images"
                    pred, secs = cards.run_script(card, img / f"callus_{n}_polyt.tif", img / f"callus_{n}_dapi.tif",
                                                  PREDS / subdir / f"{nm}__callus_{n}_full.tif", log=log)
                    if pred.shape != m.shape:
                        raise cards.CardError(f"script output {pred.shape} ≠ image {m.shape}")
                    (PREDS / subdir / f"{nm}__callus_{n}_full.tif").unlink(missing_ok=True)
                else:
                    if model not in nets:
                        from psi import cp
                        nets[model] = cp.model(path=None if model == "cpsam_v2" else model, gpu=True)
                    pred, secs = cards.Runner(card, model, net=nets[model], cache=cache, log=log).run(p, d, plans[nm])
                score_pred(f"{prefix}{nm}", n, m, pred, cards.describe(card), card["channels"], time.time() - t)
                np.savez_compressed(PREDS / subdir / f"{nm}__callus_{n}.npz",
                                    mask=io.down_mask(pred, io.F).astype(np.uint32), f=io.F, card=nm, sample=n,
                                    digest=cards.digest(card))
                del pred
            except Exception:
                skipped[nm] = f"FAILED on callus_{n}: {traceback.format_exc().strip().splitlines()[-1]}"
                log(f"CARD FAILED {nm} on callus_{n}:\n{traceback.format_exc()}")
                continue
            progress.setdefault(nm, {})[str(n)] = cards.digest(card)
            save_json(progress_path, progress)
        del d, p, m, cache
    return skipped, progress


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ---------------------------------------------------------------- tables
def rec_mean(res):
    return np.nanmean([[x if x is not None else np.nan for x in r["iou0.5"]["recall_team_bins"]]
                       for r in res.values()], 0)


def table(names, todo, prefix, samples, expect=True):
    """One line per card: pooled strict AP@0.5 (vs expected), AP@0.75, recall S/M/L, per-sample AP, outside."""
    log(f"{'card':<20}{'AP@0.5':>8}{'expect':>8}{'diff':>8}  {'verdict':<20}{'AP@0.75':>8}  {'recall S/M/L':<20}"
        f"{'per sample':<26}{'outside':>8}  setup")
    out = {}
    for nm in names:
        res = load(f"{prefix}{nm}", samples)
        card = todo[nm][0]
        if res is None:
            log(f"{nm:<20} (not scored)")
            continue
        ap, ap75 = pooled(res, "AP_strict"), pooled(res, "AP_strict", "iou0.75")
        exp = card["val_ap_expected"]
        if not expect or exp is None:
            diff, verdict = None, "(no expectation)" if expect else ""
        else:
            diff = ap - exp
            verdict = "REPRODUCES" if abs(diff) <= TOL else "DOES NOT REPRODUCE"
        rec = rec_mean(res)
        per = " ".join(f"{n}:{res[n]['iou0.5']['AP_strict']:.3f}" for n in samples)
        outside = sum(r["iou0.5"]["ignored"] for r in res.values())
        log(f"{nm:<20}{ap:>8.3f}{(f'{exp:.3f}' if exp is not None and expect else '-'):>8}"
            f"{(f'{diff:+.3f}' if diff is not None else '-'):>8}  {verdict:<20}{ap75:>8.3f}  "
            f"{str(np.round(rec, 2).tolist()):<20}{per:<26}{outside:>8}  {cards.describe(card)}")
        out[nm] = dict(ap50=ap, ap75=ap75, expected=exp if expect else None, diff=diff, verdict=verdict,
                       recall_SML=[None if np.isnan(x) else float(x) for x in rec],
                       per_sample={str(n): res[n]["iou0.5"]["AP_strict"] for n in samples},
                       outside=outside, setup=cards.describe(card), digest=cards.digest(card))
    return out


def ci_line(a, b, prefix, samples, label=""):
    """ΔAP and paired CIs of b − a: strict F1 (decides) and the old lenient F1 (for comparison)."""
    from psi import evaluate as ev
    ra, rb = load(f"{prefix}{a}", samples), load(f"{prefix}{b}", samples)
    if ra is None or rb is None:
        log(f"  {b} vs {a}: not scored")
        return None
    d = pooled(rb, "AP_strict") - pooled(ra, "AP_strict")
    s = strict_delta_ci(f"{prefix}{a}", f"{prefix}{b}", samples, n=NB)
    la, lb = blocks(f"{prefix}{a}", samples), blocks(f"{prefix}{b}", samples)
    lci = ev.paired_bootstrap_delta(la, lb, n=NB) if la is not None and lb is not None else None
    word = ("n/a" if s is None else "better" if s[0] > 0 else "worse" if s[1] < 0 else "no clear difference")
    fmt = lambda c: "n/a" if c is None else f"[{c[0]:+.3f},{c[1]:+.3f}]"
    log(f"  {b:<20} vs {a:<20} ΔAP {d:+.3f}  strict ΔF1 CI {fmt(s)} → {word:<20} (old lenient CI {fmt(lci)})"
        + (f"  {label}" if label else ""))
    return dict(a=a, b=b, d_ap=d, strict_ci=s, lenient_ci=lci, verdict=word)


# ---------------------------------------------------------------- menus
def verify():
    _, val, _ = split_lists()
    log(f"verify on VAL {val}; cards in {FINAL}")
    ensure_defaults()
    good, bad = discover()
    for b in bad:
        log(f"INVALID CARD: {b}")
    ladder = {}
    if R3.exists():
        ladder = {nm: (cards.validate(c, f"ladder {nm}"), str(R3)) for nm, c in LADDER.items()}
    else:
        log(f"ladder skipped: {R3} not found")
    todo = {**good, **ladder}
    log(f"{len(good)} card(s): {sorted(good)}; ladder: {sorted(ladder)}")
    skipped, progress = run_cards(todo, val, "final_", "val", VERIFY_PROGRESS)

    log(f"================ JOB 9 VERIFY SUMMARY (VAL {val}; strict AP@0.5 = TP/(TP+FP_all+FN), team metric) ================")
    if QUICK:
        log("QUICK rehearsal: Mac data/scales, so 'expected' values (Hazel VAL 1+2) are not meant to match here")
    log("-- candidate cards (val_ap_expected vs what this run gets; |diff| > 0.01 → DOES NOT REPRODUCE)")
    rows = table(sorted(good, key=lambda x: (x != BASE_CARD, x != OURS, x)), todo, "final_", val)
    cis = {}
    extra = [r for r in os.environ.get("PSI_REF_CARDS", "adit_v1,adit_cpdino_real5_3scale").split(",") if r]
    for ref in (BASE_CARD, OURS, *extra):
        if ref in good:
            log(f"-- paired CIs vs {ref} (strict F1 decides; lenient = the old instrument, blind to cells on background)")
            cis[ref] = [ci_line(ref, nm, "final_", val) for nm in sorted(good) if nm != ref]
    if ladder:
        log("-- ladder (internal cards, VAL only): re-check of job 7/8 decisions with strict CIs")
        rows_l = table([nm for nm in [BASE_CARD] + list(LADDER) + [OURS] if nm in todo], todo, "final_", val)
        cis["ladder"] = [ci_line(a, b, "final_", val, what) for a, b, what in LADDER_STEPS
                         if a in todo and b in todo]
        rows.update({k: v for k, v in rows_l.items() if k in LADDER})
    diagnostic([f"final_{nm}" for nm in todo], val)
    for nm, why in skipped.items():
        log(f"SKIPPED {nm}: {why}")
    for b in bad:
        log(f"INVALID CARD (fix and re-submit verify): {b}")
    ok = [nm for nm in good if load(f"final_{nm}", val) is not None and nm not in skipped
          and all(progress.get(nm, {}).get(str(n)) == cards.digest(good[nm][0]) for n in val)]
    out = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), val=val, quick=QUICK, final_dir=str(FINAL),
               cards={nm: {**rows.get(nm, {}), "digest": cards.digest(todo[nm][0]), "card": todo[nm][0],
                           "ladder": nm in ladder, "scored": progress.get(nm, {})} for nm in todo},
               verified=sorted(ok), skipped=skipped, invalid=bad, cis=cis)
    save_json(VERIFY_JSON, out)
    log(f"wrote {VERIFY_JSON}; VAL predictions in {PREDS / 'val'}")
    log(f"VERIFIED (ready for the TEST menu once the team freezes): {sorted(ok)}")
    return 1 if bad else 0


def test_gate():
    """All refusals happen here, before anything is logged as an access or any TEST file is touched."""
    if os.environ.get("PSI_RUN_TEST") != "YES":
        log("REFUSED: the TEST menu needs PSI_RUN_TEST=YES (job9_test.sbatch sets it). Submit it only after the team "
            "freeze. Nothing was read.")
        return None
    force = os.environ.get("PSI_TEST_FORCE") == "YES"
    if DONE.exists() and not force:
        log(f"REFUSED: TEST was already scored ({DONE}: {json.dumps(json.loads(DONE.read_text()))}). It is scored once only; "
            f"set PSI_TEST_FORCE=YES only if the team agrees (the re-run is logged). Results: {TEST_JSON}")
        return None
    good, bad = discover() if FINAL.exists() else ({}, [f"{FINAL} does not exist"])
    ver = json.loads(VERIFY_JSON.read_text()) if VERIFY_JSON.exists() else {}
    _, val, _ = split_lists()
    unverified = []
    for nm, (card, _) in good.items():
        v = ver.get("cards", {}).get(nm, {})
        if v.get("digest") != cards.digest(card) or nm not in ver.get("verified", []):
            unverified.append(f"{nm} (digest now {cards.digest(card)}, verified {v.get('digest', 'never')})")
    if bad or unverified or not good:
        for b in bad:
            log(f"REFUSED: invalid card: {b}")
        for u in unverified:
            log(f"REFUSED: card changed since VAL verify, or never verified: {u} → run job9_verify first")
        if not good:
            log(f"REFUSED: no cards in {FINAL}")
        log("Nothing was read from TEST.")
        return None
    return good, force


def test():
    global _TEST_OPEN
    from psi import splits
    g = test_gate()
    if g is None:
        return 2
    good, force = g
    if QUICK:
        samples = [1]
        log("QUICK STAND-IN: TEST samples 5,7,8,11 do not exist on the Mac → using VAL callus_1 so the code path runs. "
            "These numbers are NOT test results.")
    else:
        samples = list(splits.TEST)
    who = os.environ.get("SLURM_JOB_USER") or os.environ.get("USER") or "?"
    entry = dict(when=time.strftime("%Y-%m-%d %H:%M:%S %Z"), who=who, job=os.environ.get("SLURM_JOB_ID"),
                 host=socket.gethostname(), force=force, quick_standin=QUICK, samples=samples,
                 cards={nm: cards.digest(c) for nm, (c, _) in sorted(good.items())})
    with open(ACCESS, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    log(f"TEST ACCESS LOGGED → {ACCESS}: {json.dumps(entry)}")
    if force and DONE.exists():          # a forced re-run re-scores everything; the old closure is kept for the record
        old = DONE.with_name(f"final_test_done_{time.strftime('%Y%m%d_%H%M%S')}.json")
        os.replace(DONE, old)
        if TEST_PROGRESS.exists():
            TEST_PROGRESS.unlink()
        log(f"PSI_TEST_FORCE=YES: previous closure moved to {old.name}; all cards are re-scored")
    _TEST_OPEN = True

    skipped, progress = run_cards(good, samples, "test_", "test", TEST_PROGRESS)

    _, val, _ = split_lists()
    ver = json.loads(VERIFY_JSON.read_text())
    log(f"================ JOB 9 TEST SUMMARY (TEST {samples}{' = QUICK STAND-IN, not test results' if QUICK else ''}; "
        f"strict AP@0.5 = TP/(TP+FP_all+FN)) ================")
    rows = table(sorted(good, key=lambda x: (x != BASE_CARD, x != OURS, x)), good, "test_", samples, expect=False)
    for nm, r in rows.items():
        v = ver["cards"].get(nm, {})
        r["val_ap50"] = v.get("ap50")
        log(f"  {nm:<20} VAL {(v.get('ap50') if v.get('ap50') is not None else float('nan')):.3f} → TEST {r['ap50']:.3f}")
    cis = []
    if BASE_CARD in good:
        log(f"-- paired CIs vs {BASE_CARD} on TEST (strict F1)")
        cis = [ci_line(BASE_CARD, nm, "test_", samples) for nm in sorted(good) if nm != BASE_CARD]
    if OURS in good:
        cis += [ci_line(OURS, nm, "test_", samples) for nm in sorted(good) if nm not in (OURS, BASE_CARD)]
    log(f"-- error breakdown below is pooled over the TEST samples {samples} (the header's 'VAL' is job 6's wording)")
    diagnostic([f"test_{nm}" for nm in good], samples)
    complete = [nm for nm in good if load(f"test_{nm}", samples) is not None and nm not in skipped
                and all(progress.get(nm, {}).get(str(n)) == cards.digest(good[nm][0]) for n in samples)]
    out = dict(access=entry, samples=samples, quick_standin=QUICK, cards=rows, cis=cis, skipped=skipped,
               complete=sorted(complete), val=val)
    save_json(TEST_JSON, out)
    if len(complete) == len(good):
        save_json(DONE, dict(when=entry["when"], who=who, job=entry["job"], cards=entry["cards"],
                             quick_standin=QUICK))
        log(f"wrote {TEST_JSON} and {DONE} (TEST is now closed; a second run needs PSI_TEST_FORCE=YES)")
    else:
        log(f"wrote {TEST_JSON}; NOT closed: {sorted(set(good) - set(complete))} incomplete → re-submit to finish "
            f"(finished cards are reused)")
    log(f"TEST predictions in {PREDS / 'test'}")
    return 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "split_callus.json").exists():
        log("job 1's split_callus.json is missing; job 9 needs it (size bins).")
        sys.exit(1)
    t = time.time()
    log(f"job 9 menu {EXP}{' (QUICK)' if QUICK else ''}")
    if EXP == "verify":
        rc = verify()
    elif EXP == "test":
        rc = test()
    else:
        log(f"unknown PSI_EXP={EXP!r} (verify | test)")
        rc = 2
    log(f"JOB9_DONE ({EXP}, rc {rc}, {(time.time() - t) / 60:.0f} min)")
    sys.exit(rc)
