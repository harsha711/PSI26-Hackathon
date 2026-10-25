"""Team split, adopted 2026-10-24 from harsha:pipeline/splits.json (drawn with
random.Random(2026) after mask QC, fixed before any results). Never change.

  DEV   9, 3, 4     calibration + real training tiles (9 = organizers' tutorial sample)
  VAL   1, 2        choosing settings, checkpoints and mixing ratios
  TEST  5, 7, 8, 11 scored ONCE at the end with frozen settings; never opened before
  SPARE 6, 10       extra real training data ("5-sample" runs)

Caveat (state it on slides): VAL is all processing group B and TEST has no group-A
(raw-intensity) sample. Spare 10 (group A) can be reported as an "other regime" check,
never used for choices.
"""
DEV = [9, 3, 4]
VAL = [1, 2]
TEST = [5, 7, 8, 11]
SPARE = [6, 10]
GROUP = {9: "A", 10: "A", 1: "B", 2: "B", 3: "B", 4: "B", 5: "B", 8: "B", 11: "B", 6: "C", 7: "C"}
