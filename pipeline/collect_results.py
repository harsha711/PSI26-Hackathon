#!/usr/bin/env python3
"""Collect every finished VALIDATION result (callus 1+2, pooled) from the VM and the Brev A100 into one table.

Read-only on both machines. Per machine, one ssh streams a tar of small files: config.json, summary.json and
merge_val.json of every run dir under ~/psi_work/runs/, plus the queue files (scripts/arms_*.txt). The VM also sends
the stock baseline: baseline/merge_val_polyt*.json, and the rows of baseline/results.jsonl for samples 1, 2 only
(filtered remotely by grep). Nothing else runs remotely (awk, find, tar, grep), and the VM fetch is skipped while the
VM has under 2 GB of available RAM. runs_test/ and the test samples (5, 7, 8, 11) are never read.

Outputs
  /home/harsha/Documents/psi/localwork/results_val/{vm,brev}/<run>/{config,summary,merge_val}.json   local mirror
      (+ _queues/, and _baseline/ for the VM). A failed fetch keeps that machine's previous mirror.
  pipeline/results_val.csv          one row per valid run, plus the two stock baselines (group "stock")
  pipeline/results_val_summary.md   per-recipe mean +- sd and the paired seed differences (also printed)

Rules (main agent's brief, Sat Oct 24):
  - a run counts when its summary.json exists; runs still training are skipped (re-run this script later);
  - Brev real_only_both_s1 is excluded (seeding bug: it replayed seed 0; it was killed);
  - the machine that trained a run is the one whose queue files list "--name <run>"; copies on the other machine
    (cal_then_real_both, real_only_both_brev, _s1b, _s2 were copied to the VM) are compared with the original and
    counted once;
  - recipe = run name without its seed suffix (_s1, _s1b, _s2, ...) or platform suffix (_brev); _e60, _5smp, _rf80m
    mark different recipes;
  - two-pass = the merge_val.json entry with mode merge, fine 3, coarse 6, area_thr 30k / 50k / 100k and the highest
    AP@0.5 (missing merge_val.json = two-pass pending, empty fields);
  - one run per seed in the recipe statistics: when a recipe has two runs with the same seed (real_only_both seed 0
    ran on the VM and on the A100), the A100 run is used, as in the paired reference; the other row stays in the CSV
    with in_recipe_mean = no.

usage:  python3 -I pipeline/collect_results.py              fetch both machines, then write the CSV and the summary
        python3 -I pipeline/collect_results.py --no-fetch   rebuild from the local mirror only
plot_results.py imports read_rows / recipe_stats / paired_diffs from here, so the figures and the summary agree.
"""
import argparse
import csv
import io
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = '/home/harsha/Documents/psi/localwork/results_val'
CSV_PATH = os.path.join(HERE, 'results_val.csv')
SUMMARY_PATH = os.path.join(HERE, 'results_val_summary.md')

MACHINES = {  # order = preference when a recipe has two runs with the same seed (A100 first)
    # queues: regex of this machine's own queue files (today arms_brev_a-d.txt; arms_v2, arms_v3, arms_overnight.txt),
    # so a new lane is picked up on a re-run and a copied queue file of the other machine is never read
    'brev': dict(host='rolling-emerald-constrictor', label='Brev A100', min_avail_mb=0, baseline=(),
                 queues=r'^arms_brev_\w+\.txt$'),
    'vm': dict(host='hack04', label='VM T4', min_avail_mb=2000,  # AGENTS.md: start nothing under ~2 GB free
               baseline=('merge_val_polyt.json', 'merge_val_polyt+dapi.json'),
               queues=r'^arms_(v\d+|overnight)\w*\.txt$'),
}
EXCLUDE = {('brev', 'real_only_both_s1'):
           'invalid: --seed 1 started before the seed fix, so it replayed seed 0; killed (valid seed 1 = _s1b)'}
# train_arms.py offsets Cellpose's per-epoch np.random.seed only from this time on (VM file mtime 15:24:06 UTC; NOTES
# 11:25 am EDT: deployed to both machines). A nonzero-seed run whose config.json is older replays seed 0.
SEED_FIX_UTC = datetime(2026, 10, 24, 15, 24, 6, tzinfo=timezone.utc).timestamp()
# Training-loss curves fingerprint the draw sequence: the same seed on the T4 and the A100 differs by 0.0007 per epoch
# (real_only_both vs real_only_both_brev), different seeds by 0.11-0.19. Different seeds closer than this = replay.
LOSS_SAME = 0.02
VAL_SAMPLES = '1,2'
TWO_PASS_THRS = (30000, 50000, 100000)
REFERENCE = 'real_only_both'                                        # paired differences are taken against this
GEOMETRY = ('synth_v3g2_plus_real_both', 'synth_v3_plus_real_both')  # (new, old) geometry, same renderer v3
GROUP_ORDER = ('stock', 'real-only', 'synthetic-only', 'mixed', 'two-stage')
GROUP_LABEL = {'stock': 'stock Cellpose-SAM (no fine-tuning)', 'real-only': 'real only',
               'synthetic-only': 'synthetic only', 'mixed': 'synthetic + real, mixed',
               'two-stage': 'two-stage (synthetic, then real)'}
RECIPE_KEYS = ('channels', 'synth', 'synth_zoom', 'real_dev', 'real_max', 'real_frac', 'factor', 'crop', 'epochs',
               'nimg_per_epoch', 'lr', 'eval_factors', 'pretrain_run')
COLUMNS = ['name', 'machine', 'recipe', 'group', 'seed', 'seed_in_name', 'channels', 'init_model', 'pretrain_run',
           'synth_sets', 'n_synth_sets', 'n_synth_pairs', 'real_dev', 'n_real', 'real_frac', 'epochs',
           'nimg_per_epoch', 'n_train',
           'ap50_3x', 'ap75_3x', 'ap50_6x', 'ap75_6x', 'recall50_small_3x', 'recall50_medium_3x', 'recall50_large_3x',
           'ap50_2pass', 'ap75_2pass', 'area_thr_2pass', 'recall50_small_2pass', 'recall50_medium_2pass',
           'recall50_large_2pass', 'train_min', 'config_utc', 'in_recipe_mean', 'copies', 'note', 'flags']

RUN_FILE = re.compile(r'^runs/([A-Za-z0-9][A-Za-z0-9_.+-]*)/(config|summary|merge_val)\.json$')
QUEUE_FILE = re.compile(r'^scripts/(arms_[A-Za-z0-9_]+\.txt)$')
BASE_FILE = re.compile(r'^baseline/(merge_val_polyt(?:\+dapi)?\.json)$')
MAX_BYTES = 5 << 20
EDT = timezone(timedelta(hours=-4))


def edt(ts):
    return datetime.fromtimestamp(ts, EDT).strftime('%a %H:%M EDT')


# ----------------------------------------------------------------------------------------------------- fetching
def ssh(host, cmd, timeout=240):
    # -T and stdin=DEVNULL: never a pseudo-terminal, so the binary tar stream is not mangled
    return subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host, cmd],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)


def ram_guard(min_mb):
    if not min_mb:
        return ''
    return (f"a=$(awk '/^MemAvailable:/ {{print int($2/1024)}}' /proc/meminfo); "
            f"if [ \"$a\" -lt {min_mb} ]; then echo \"only $a MB RAM available, fetch skipped\" >&2; exit 3; fi; ")


def stderr_text(r):
    lines = r.stderr.decode(errors='replace').splitlines()
    return ' | '.join(line for line in lines if not line.startswith('Pseudo-terminal'))[:400]


def fetch(key):
    """Mirror one machine's small result files into MIRROR/<key>/; return True on success."""
    m = MACHINES[key]
    extra = [f'baseline/{b}' for b in m['baseline']]
    cmd = (ram_guard(m['min_avail_mb']) + 'cd ~/psi_work && { find runs -mindepth 2 -maxdepth 2 -type f '
           r'\( -name config.json -o -name summary.json -o -name merge_val.json \) -print0; '
           "find scripts -maxdepth 1 -type f -name 'arms_*.txt' -print0; for f in "
           + ' '.join(shlex.quote(x) for x in extra) + '; do [ -f "$f" ] && printf "%s\\0" "$f"; done; } '
           '| tar --null -T - -cf -')
    try:
        r = ssh(m['host'], cmd)
    except subprocess.TimeoutExpired:
        print(f"WARNING {m['label']}: ssh timed out; keeping the previous mirror", file=sys.stderr)
        return False
    if r.returncode != 0:
        print(f"WARNING {m['label']}: fetch failed (exit {r.returncode}: {stderr_text(r)}); keeping the previous mirror",
              file=sys.stderr)
        return False
    base_rows = b''
    if m['baseline']:  # stock rows of the validation samples only; test rows (if any ever appear) never leave the VM
        rb = ssh(m['host'], ram_guard(m['min_avail_mb'])
                 + "grep -E '\"sample\": (1|2),' ~/psi_work/baseline/results.jsonl")
        if rb.returncode != 0:
            print(f"WARNING {m['label']}: baseline rows not fetched ({stderr_text(rb)})", file=sys.stderr)
        base_rows = rb.stdout if rb.returncode == 0 else b''

    tmp = os.path.join(MIRROR, f'.tmp_{key}')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    n, rejected = 0, []
    with tarfile.open(fileobj=io.BytesIO(r.stdout), mode='r:') as tf:
        for mem in tf.getmembers():  # write only expected regular files, to paths built here (never archive paths)
            mm = None
            if mem.isfile() and mem.size <= MAX_BYTES:
                for pat, sub in ((RUN_FILE, None), (QUEUE_FILE, '_queues'), (BASE_FILE, '_baseline')):
                    mm = pat.match(mem.name)
                    if mm:
                        dest = (os.path.join(tmp, mm.group(1), mm.group(2) + '.json') if sub is None
                                else os.path.join(tmp, sub, mm.group(1)))
                        break
            if not mm:
                rejected.append(mem.name)
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, 'wb') as fh:
                fh.write(tf.extractfile(mem).read())
            os.utime(dest, (mem.mtime, mem.mtime))
            n += 1
    if base_rows:
        os.makedirs(os.path.join(tmp, '_baseline'), exist_ok=True)
        with open(os.path.join(tmp, '_baseline', 'results_val_rows.jsonl'), 'wb') as fh:
            fh.write(base_rows)
    with open(os.path.join(tmp, '_fetch.json'), 'w') as fh:
        json.dump({'host': m['host'], 'fetched_utc': time.time(), 'files': n, 'rejected': rejected}, fh)
    dest_dir, old = os.path.join(MIRROR, key), os.path.join(MIRROR, f'.old_{key}')
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(dest_dir):
        os.rename(dest_dir, old)
    os.rename(tmp, dest_dir)
    shutil.rmtree(old, ignore_errors=True)
    print(f"{m['label']}: fetched {n} files" + (f'; ignored unexpected {rejected}' if rejected else ''))
    return True


# ----------------------------------------------------------------------------------------------------- parsing
def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError) as e:  # e.g. copied while being written: re-run later
        return {'__error__': str(e)}


def split_name(name):
    """(recipe, seed from the name): strip the seed suffix (_s1, _s1b, ...) and the platform suffix (_brev)."""
    base, seed = name, None
    while True:
        m = re.search(r'_s(\d+)b?$', base)
        if m and seed is None:
            seed, base = int(m.group(1)), base[:m.start()]
        elif base.endswith('_brev'):
            base = base[:-len('_brev')]
        else:
            return base, (seed or 0)


def queue_files(key):
    qdir = os.path.join(MIRROR, key, '_queues')
    return [q for q in sorted(os.listdir(qdir)) if re.match(MACHINES[key]['queues'], q)] if os.path.isdir(qdir) else []


def queue_names(key):
    """run name -> queue files (of this machine) that list it."""
    out, qdir = {}, os.path.join(MIRROR, key, '_queues')
    for q in queue_files(key):
        with open(os.path.join(qdir, q)) as fh:
            for line in fh:
                line = line.strip()
                m = re.search(r'--name\s+(\S+)', line) if line and not line.startswith('#') else None
                if m:
                    out.setdefault(m.group(1), []).append(q)
    return out


def group_of(cfg):
    if cfg.get('init_model'):
        return 'two-stage'
    if cfg.get('synth'):
        return 'mixed' if cfg.get('real_dev') else 'synthetic-only'
    return 'real-only' if cfg.get('real_dev') else 'unknown'


def best_two_pass(merge, tag, flags):
    """Best (highest AP@0.5) 3x+6x merge over TWO_PASS_THRS, or None when pending / unusable."""
    if merge is None:
        return None
    if '__error__' in merge:
        flags.append('merge_val.json unreadable (being written?), two-pass left empty')
        return None
    args = merge.get('args', {})
    if str(args.get('samples')) != VAL_SAMPLES or (args.get('tag') or '') != tag:
        flags.append(f"merge_val.json is for samples {args.get('samples')} / tag {args.get('tag')!r}: ignored")
        return None
    pooled = merge.get('pooled', [])
    cands = [p for p in pooled if p.get('mode') == 'merge' and p.get('fine') == 3 and p.get('coarse') == 6
             and p.get('area_thr') in TWO_PASS_THRS]
    if not cands:
        flags.append('merge_val.json has no 3x+6x merge at 30k/50k/100k')
        return None
    missing = sorted(set(TWO_PASS_THRS) - {p['area_thr'] for p in cands})
    if missing:
        flags.append(f'two-pass thresholds missing: {missing}')
    best = max(cands, key=lambda p: p['all_AP50'])  # first maximum in file order, as report.py
    ties = sorted(p['area_thr'] for p in cands if p is not best and p['all_AP50'] == best['all_AP50'])
    if ties:
        flags.append(f"two-pass AP@0.5 tie at {best['all_AP50']}: thresholds {best['area_thr']} and {ties}")
    return best


def pooled_counts(rows):
    """evalkit.pooled: AP / recall from TP, FP, FN summed over samples."""
    out = {}
    for name in ('all', 'small', 'medium', 'large'):
        for k in (50, 75):
            tp, fp, fn = (sum(r[f'{name}_{c}{k}'] for r in rows) for c in ('tp', 'fp', 'fn'))
            out[f'{name}_AP{k}'] = round(tp / max(tp + fp + fn, 1), 4)
            out[f'{name}_recall{k}'] = round(tp / max(tp + fn, 1), 4)
    return out


def metric_fields(f3, f6, tp):
    out = {'ap50_3x': f3['all_AP50'], 'ap75_3x': f3['all_AP75'],
           'ap50_6x': f6['all_AP50'] if f6 else '', 'ap75_6x': f6['all_AP75'] if f6 else '',
           'recall50_small_3x': f3['small_recall50'], 'recall50_medium_3x': f3['medium_recall50'],
           'recall50_large_3x': f3['large_recall50']}
    if tp:
        out.update(ap50_2pass=tp['all_AP50'], ap75_2pass=tp['all_AP75'], area_thr_2pass=tp['area_thr'],
                   recall50_small_2pass=tp['small_recall50'], recall50_medium_2pass=tp['medium_recall50'],
                   recall50_large_2pass=tp['large_recall50'])
    return out


def load_runs():
    """{name: {machine: record}} for every run dir in the mirror."""
    found = {}
    for key in MACHINES:
        base = os.path.join(MIRROR, key)
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            d = os.path.join(base, name)
            if name.startswith(('_', '.')) or not os.path.isdir(d):
                continue
            cpath = os.path.join(d, 'config.json')
            found.setdefault(name, {})[key] = dict(
                name=name, machine=key, config=load_json(cpath), summary=load_json(os.path.join(d, 'summary.json')),
                merge=load_json(os.path.join(d, 'merge_val.json')),
                config_mtime=os.path.getmtime(cpath) if os.path.exists(cpath) else None)
    return found


def headline(rec):
    """Numbers compared between a run and its copy on the other machine."""
    s, flags = rec['summary'], []
    val = s.get('val') if isinstance(s.get('val'), dict) else s.get('pooled', {})
    tp = best_two_pass(rec['merge'], rec['name'], flags)
    return {f'{f}_{k}': (val.get(f) or {}).get(k) for f in ('f3', 'f6') for k in ('all_AP50', 'all_AP75')} | \
        {'two_pass_AP50': tp and tp['all_AP50'], 'two_pass_thr': tp and tp['area_thr']}


def build_run_row(rec, notes):
    name, s, flags = rec['name'], rec['summary'], []
    if '__error__' in s:
        notes['skipped'].append(f"{name} ({MACHINES[rec['machine']]['label']}): summary.json unreadable, re-run later")
        return None
    cfg = rec['config']
    if cfg is None or '__error__' in cfg:
        flags.append('config.json missing or unreadable; settings taken from summary.json')
        cfg = {k: v for k, v in s.items() if k not in ('val', 'model_path', 'train_min', 'train_loss')}
    elif str(cfg.get('val')) != VAL_SAMPLES:  # only validation-scored runs belong here
        notes['skipped'].append(f"{name}: scored on samples {cfg.get('val')!r}, not {VAL_SAMPLES}; left out")
        return None
    val = s.get('val') if isinstance(s.get('val'), dict) else s.get('pooled')
    if not isinstance(val, dict) or 'f3' not in val:
        notes['skipped'].append(f'{name}: summary.json has no 3x validation result; left out')
        return None
    recipe, seed_in_name = split_name(name)
    seed = int(cfg.get('seed') or 0)
    if seed != seed_in_name:
        flags.append(f'SEED MISMATCH: name implies seed {seed_in_name}, config.json says {seed}')
    if seed and rec['config_mtime'] and rec['config_mtime'] < SEED_FIX_UTC:
        flags.append('nonzero seed started before the seed fix (15:24 UTC): it may replay seed 0')
    tp = best_two_pass(rec['merge'], name, flags)
    if tp:  # the merge's fine-only reference must be this summary's 3x result (else the merge is stale)
        fo = [p for p in rec['merge'].get('pooled', []) if p.get('mode') == 'fine_only' and p.get('fine') == 3]
        if fo and abs(fo[0]['all_AP50'] - val['f3']['all_AP50']) > 1e-4:
            flags.append(f"merge_val fine-only AP50 {fo[0]['all_AP50']} != summary 3x {val['f3']['all_AP50']} (stale?)")
    sources = cfg.get('sources') or {}
    n_real = sum(v for k, v in sources.items() if k.startswith('real_dev'))
    synth = list(cfg.get('synth') or [])
    init = cfg.get('init_model') or ''
    row = dict(name=name, machine=MACHINES[rec['machine']]['label'], recipe=recipe, group=group_of(cfg), seed=seed,
               seed_in_name=seed_in_name, channels=cfg.get('channels', ''), init_model=init,
               pretrain_run=os.path.basename(init.rstrip('/')) if init else '',
               synth_sets=' + '.join(x.split('/')[-1] for x in synth), n_synth_sets=len(synth),
               n_synth_pairs=sum(v for k, v in sources.items() if not k.startswith('real_dev')), real_dev=cfg.get('real_dev', ''),
               n_real=n_real, real_frac='' if cfg.get('real_frac') is None else cfg['real_frac'],
               epochs=cfg.get('epochs', ''), nimg_per_epoch=cfg.get('nimg_per_epoch', ''), n_train=cfg.get('n_train', ''),
               train_min=s.get('train_min', ''),
               config_utc=(datetime.fromtimestamp(rec['config_mtime'], timezone.utc).strftime('%Y-%m-%d %H:%M')
                           if rec['config_mtime'] else ''),
               _recipe_cfg={k: (str(cfg.get(k)) if k != 'pretrain_run' else None) for k in RECIPE_KEYS},
               _loss=s.get('train_loss') or [], _flags=flags)
    row['_recipe_cfg']['pretrain_run'] = row['pretrain_run']
    row.update(metric_fields(val['f3'], val.get('f6'), tp))
    return row


def stock_rows(notes):
    """Stock Cellpose-SAM (no fine-tuning), PolyT and PolyT+DAPI: 3x / 6x pooled from baseline/results.jsonl rows of
    samples 1, 2, two-pass from baseline/merge_val_<channels>.json (same rule as the runs)."""
    bdir = os.path.join(MIRROR, 'vm', '_baseline')
    path = os.path.join(bdir, 'results_val_rows.jsonl')
    if not os.path.exists(path):
        notes['checks'].append('stock baseline rows not fetched; stock rows left out')
        return []
    with open(path) as fh:
        base = [json.loads(line) for line in fh if line.strip()]
    base = [r for r in base if r.get('sample') in (1, 2)]  # the remote grep already keeps only these
    out = []
    for ch in ('polyt', 'polyt+dapi'):
        flags, vals = [], {}
        for f in (3, 6):
            rs = [r for r in base if r.get('channels') == ch and r.get('factor') == f]
            if sorted(r['sample'] for r in rs) == [1, 2]:
                vals[f] = pooled_counts(rs)
            else:
                flags.append(f'{f}x: expected one row per sample 1, 2, found samples {sorted(r["sample"] for r in rs)}')
        if 3 not in vals:
            notes['checks'].append(f'stock {ch}: no 3x rows; left out')
            continue
        merge = load_json(os.path.join(bdir, f'merge_val_{ch}.json'))
        tp = best_two_pass(merge, '', flags)
        if merge and '__error__' not in merge:  # thresholds outside the runs' set, for the record only
            allm = [p for p in merge.get('pooled', []) if p.get('mode') == 'merge' and p.get('fine') == 3
                    and p.get('coarse') == 6]
            b_all = max(allm, key=lambda p: p['all_AP50']) if allm else None
            if tp and b_all and b_all['all_AP50'] > tp['all_AP50']:
                notes['checks'].append(f"stock {ch}: two-pass at {b_all['area_thr']} px2 would score {b_all['all_AP50']} "
                                       f"(> {tp['all_AP50']} at the runs' thresholds); the table uses the runs' rule")
            fo = [p for p in merge.get('pooled', []) if p.get('mode') == 'fine_only' and p.get('fine') == 3]
            if fo and abs(fo[0]['all_AP50'] - vals[3]['all_AP50']) > 1e-4:
                flags.append(f"merge fine-only AP50 {fo[0]['all_AP50']} != pooled 3x {vals[3]['all_AP50']}")
        row = dict(name=f'stock_{ch}', machine=MACHINES['vm']['label'], recipe=f'stock_{ch}', group='stock', seed='',
                   seed_in_name='', channels=ch, init_model='', pretrain_run='', synth_sets='', n_synth_sets=0,
                   n_synth_pairs=0, real_dev='', n_real=0, real_frac='', epochs=0, nimg_per_epoch='', n_train=0,
                   train_min='', config_utc='', _recipe_cfg={}, _flags=flags,
                   note='STOCK Cellpose-SAM (cpsam), no fine-tuning; scored on the VM (baseline/)')
        row.update(metric_fields(vals[3], vals.get(6), tp))
        out.append(row)
    return out


def collect():
    notes = {'skipped': [], 'excluded': [], 'checks': []}
    queues = {k: queue_names(k) for k in MACHINES}
    notes['checks'].append('Queue files read: ' + '; '.join(
        f"{m['label']} {', '.join(queue_files(k)) or 'NONE'}" for k, m in MACHINES.items()))
    rows = []
    for name, by_machine in sorted(load_runs().items()):
        for key in list(by_machine):
            if (key, name) in EXCLUDE:
                notes['excluded'].append(f"{name} ({MACHINES[key]['label']}): {EXCLUDE[(key, name)]}")
                del by_machine[key]
        done = {k: r for k, r in by_machine.items() if r['summary'] is not None}
        trained = [k for k in MACHINES if name in queues[k]]
        if not done:
            if by_machine:
                where = ', '.join(MACHINES[k]['label'] for k in by_machine)
                notes['skipped'].append(f'{name} ({where}): no summary.json yet (training, or stopped)')
            continue
        if len(done) == 1:
            keep = list(done)
        elif len(trained) == 1 and trained[0] in done:
            keep = trained
        else:  # cannot tell the original from a copy: keep both and say so
            keep = list(done)
            notes['checks'].append(f'{name}: summary.json on both machines and queued on {trained or "neither"}; '
                                   'both rows kept (possible duplicate)')
        for key in keep:
            row = build_run_row(done[key], notes)
            if row is None:
                continue
            if key not in trained:
                row['_flags'].append(f"not listed in the {MACHINES[key]['label']} queue files"
                                     + (f" (listed on {', '.join(MACHINES[k]['label'] for k in trained)})" if trained else ''))
            copies = []
            for other, rec in by_machine.items():
                if other in keep:
                    continue
                if rec['summary'] is None:
                    row['_flags'].append(f"a {MACHINES[other]['label']} dir of the same name has no summary.json "
                                         '(earlier attempt stopped, or a copy in progress)')
                    continue
                a, b = headline(done[key]), headline(rec)
                diff = {k: (a[k], b[k]) for k in a if a[k] != b[k] and b[k] is not None}
                copies.append(f"copy on {MACHINES[other]['label']}: "
                              + ('identical numbers' if not diff else f'DIFFERS {diff}'))
            row['copies'] = '; '.join(copies)
            rows.append(row)
    # one run per (recipe, seed) for the statistics: A100 first (MACHINES order), then by name
    order = {MACHINES[k]['label']: i for i, k in enumerate(MACHINES)}
    by_key = {}
    for r in rows:
        by_key.setdefault((r['recipe'], r['seed']), []).append(r)
    for (recipe, seed), rs in by_key.items():
        rs.sort(key=lambda r: (order[r['machine']], r['name']))
        rs[0]['in_recipe_mean'] = 'yes'
        for r in rs[1:]:
            r['in_recipe_mean'] = 'no'
            r['_flags'].append(f"duplicate seed {seed} of {recipe}: statistics use {rs[0]['name']} ({rs[0]['machine']})")
            notes['checks'].append(f"{recipe} seed {seed}: {len(rs)} runs ({', '.join(x['name'] + ' ' + x['machine'] for x in rs)}); "
                                   f"statistics use {rs[0]['name']} ({rs[0]['machine']})")
    # every run of a recipe must share its training settings (only the seed may differ)
    by_recipe = {}
    for r in rows:
        by_recipe.setdefault(r['recipe'], []).append(r)
    for recipe, rs in by_recipe.items():
        ref = rs[0]
        for r in rs[1:]:
            diff = [k for k in RECIPE_KEYS if r['_recipe_cfg'].get(k) != ref['_recipe_cfg'].get(k)]
            if diff:
                r['_flags'].append(f"settings differ from {ref['name']} in {diff}")
                notes['checks'].append(f"{recipe}: {r['name']} differs from {ref['name']} in {diff}")
    loss_check(by_recipe, notes)
    stock = stock_rows(notes)
    for r in stock:
        r['in_recipe_mean'], r['copies'] = 'yes', ''
    return stock + rows, notes


def loss_check(by_recipe, notes):
    """Seed sanity from the saved training-loss curves: within a recipe, different seeds must not share a curve
    (seed replay) and runs of the same seed should share it (same draws on another GPU)."""
    same, diff = [], []
    for rs in by_recipe.values():
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                if not a['_loss'] or len(a['_loss']) != len(b['_loss']):
                    continue
                d = sum(abs(x - y) for x, y in zip(a['_loss'], b['_loss'])) / len(a['_loss'])
                (same if a['seed'] == b['seed'] else diff).append((d, a['name'], b['name']))
                if a['seed'] != b['seed'] and d < LOSS_SAME:
                    for r, o in ((a, b), (b, a)):
                        r['_flags'].append(f"SEED REPLAY? training loss matches {o['name']} (seed {o['seed']}) to "
                                           f"{d:.4f} per epoch")
                if a['seed'] == b['seed'] and d >= LOSS_SAME:
                    notes['checks'].append(f"{a['name']} and {b['name']} share seed {a['seed']} but their training "
                                           f"losses differ by {d:.3f} per epoch (different draws?)")
    if diff:
        lo = min(diff)
        msg = (f'Seed check from training-loss curves: runs of one recipe with different seeds differ by '
               f'{lo[0]:.3f}-{max(diff)[0]:.3f} per epoch (closest: {lo[1]} vs {lo[2]})')
        if same:
            msg += '; same-seed pairs by ' + ', '.join(f'{d:.4f} ({x} vs {y})' for d, x, y in same)
        notes['checks'].append(msg + ('. No seed replay found.' if lo[0] >= LOSS_SAME else '. REPLAY SUSPECTED, see flags.'))


def write_csv(rows, path=CSV_PATH):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({**{c: r.get(c, '') for c in COLUMNS}, 'flags': '; '.join(r.get('_flags', []))})
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------- shared with plot_results.py
def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_rows(path=CSV_PATH):
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r['seed_int'] = int(r['seed']) if r['seed'] not in ('', None) else None
    return rows


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else None), len(xs)


def recipe_stats(rows):
    """recipe -> dict(group, channels, seeds, runs (counted), all_runs, two-pass / 3x mean, sd, n), in display order."""
    out = {}
    for r in rows:
        d = out.setdefault(r['recipe'], dict(recipe=r['recipe'], group=r['group'], channels=r['channels'],
                                             runs=[], all_runs=[]))
        d['all_runs'].append(r)
        if r['in_recipe_mean'] == 'yes':
            d['runs'].append(r)
    for d in out.values():
        d['runs'].sort(key=lambda r: (r['seed_int'] is None, r['seed_int']))
        d['seeds'] = [r['seed_int'] for r in d['runs'] if r['seed_int'] is not None]
        d['tp_mean'], d['tp_sd'], d['tp_n'] = mean_sd([num(r['ap50_2pass']) for r in d['runs']])
        d['f3_mean'], d['f3_sd'], d['f3_n'] = mean_sd([num(r['ap50_3x']) for r in d['runs']])
        # value plotted per run: two-pass, or 3x while the two-pass merge is pending
        d['plot_mean'], _, _ = mean_sd([num(r['ap50_2pass']) if num(r['ap50_2pass']) is not None else num(r['ap50_3x'])
                                        for r in d['runs']])
    return sorted(out.values(), key=lambda d: (GROUP_ORDER.index(d['group']) if d['group'] in GROUP_ORDER else 99,
                                               -(d['plot_mean'] or 0), d['recipe']))


def runs_by_seed(rows, recipe):
    """seed -> (run counted in the statistics, [other runs with that seed])."""
    out = {}
    for r in rows:
        if r['recipe'] == recipe and r['seed_int'] is not None:
            prim, alts = out.get(r['seed_int'], (None, []))
            if r['in_recipe_mean'] == 'yes':
                prim = r
            else:
                alts = alts + [r]
            out[r['seed_int']] = (prim, alts)
    return out


def diff_pair(a, b):
    """Differences a - b at two-pass and 3x (None where either side lacks the value)."""
    d = {}
    for k in ('ap50_2pass', 'ap50_3x'):
        x, y = num(a[k]), num(b[k])
        d[k] = None if x is None or y is None else round(x - y, 4)
    return d


def paired_diffs(rows, recipe, ref):
    """Per seed: recipe minus ref (same seed). Returns {'pairs': [...], 'alt': [...]}; 'alt' pairs use the other
    ref runs of that seed (real_only_both seed 0: the VM run beside the A100 reference)."""
    a, b = runs_by_seed(rows, recipe), runs_by_seed(rows, ref)
    pairs, alt, unpaired = [], [], []
    for seed in sorted(a):
        run = a[seed][0]
        if run is None or seed not in b or b[seed][0] is None:
            unpaired.append(seed)
            continue
        pairs.append(dict(seed=seed, run=run['name'], ref=b[seed][0]['name'], **diff_pair(run, b[seed][0])))
        for other in b[seed][1]:
            alt.append(dict(seed=seed, run=run['name'], ref=other['name'], ref_machine=other['machine'],
                            **diff_pair(run, other)))
    return dict(recipe=recipe, ref=ref, pairs=pairs, alt=alt, unpaired=unpaired)


def paired_sets(rows):
    """All paired comparisons of the summary and the figure: every recipe with >= 2 seeds and the reference's
    channels vs REFERENCE, then the geometry pair (new minus old)."""
    stats = {d['recipe']: d for d in recipe_stats(rows)}
    ref = stats.get(REFERENCE)
    vs_ref = [paired_diffs(rows, d['recipe'], REFERENCE) for d in stats.values()
              if d['recipe'] != REFERENCE and d['group'] != 'stock' and len(set(d['seeds'])) >= 2
              and ref is not None and d['channels'] == ref['channels']]
    vs_ref = [p for p in vs_ref if p['pairs']]
    geom = paired_diffs(rows, *GEOMETRY)
    return vs_ref, geom


# ----------------------------------------------------------------------------------------------------- summary
def f3(x):
    return '–' if x is None else f'{x:.3f}'


def fsig(x):
    return '–' if x is None else f'{x:+.3f}'


def fmt_ms(m, sd, n):
    if not n:
        return 'pending'
    return f'{m:.3f}' + (f' ± {sd:.3f}' if sd is not None else '') + f' (n={n})'


def diff_summary(pairs, key):
    xs = [p[key] for p in pairs if p[key] is not None]
    if not xs:
        return '–', '–'
    m, sd, n = mean_sd(xs)
    return (f'{m:+.3f}' + (f' ± {sd:.3f}' if sd is not None else '') + f' (n={n})',
            f'{sum(x > 0 for x in xs)}/{n}')


def paired_table(sets, title_col):
    seeds = sorted({p['seed'] for s in sets for p in s['pairs']})
    lines = [f'| {title_col} | ' + ' | '.join(f'seed {s}' for s in seeds)
             + ' | mean ± sd, two-pass | > 0 | mean ± sd, 3x | > 0 |',
             '|---|' + '---|' * (len(seeds) + 4)]
    for s in sets:
        by = {p['seed']: p for p in s['pairs']}
        cells = [f"{fsig(by[x]['ap50_2pass'])} ({fsig(by[x]['ap50_3x'])})" if x in by else '' for x in seeds]
        m2, pos2 = diff_summary(s['pairs'], 'ap50_2pass')
        m3, pos3 = diff_summary(s['pairs'], 'ap50_3x')
        lines.append(f"| {s['recipe']} | " + ' | '.join(cells) + f' | {m2} | {pos2} | {m3} | {pos3} |')
    return lines


def write_summary(rows, notes, path=SUMMARY_PATH):
    stats = recipe_stats(rows)
    fetched = []
    for k, m in MACHINES.items():
        info = load_json(os.path.join(MIRROR, k, '_fetch.json')) or {}
        fetched.append(f"{m['label']} {edt(info['fetched_utc']) if 'fetched_utc' in info else 'never fetched'}")
    n_vm = sum(r['machine'] == MACHINES['vm']['label'] and r['group'] != 'stock' for r in rows)
    n_brev = sum(r['machine'] == MACHINES['brev']['label'] for r in rows)
    out = ['# Validation results by recipe (callus 1+2 pooled)', '',
           f"_Written {edt(time.time())} by `pipeline/collect_results.py` from {n_vm + n_brev} finished runs "
           f"(VM T4 {n_vm}, Brev A100 {n_brev}) plus the stock baseline. Data fetched: {'; '.join(fetched)}. "
           'Validation only; no test sample was read._', '',
           'AP@0.5 = TP / (TP + FP + FN) at IoU ≥ 0.5 (the Cellpose definition, not COCO mAP). 3x = one pass at 3x '
           'downsampling. Two-pass = 3x + 6x merge at the run\'s best area threshold (30k / 50k / 100k px², chosen on '
           'validation). Mean ± sample sd over seeds, one run per seed; n = runs in the mean. Full table: '
           '`pipeline/results_val.csv`.', '',
           '## Per recipe', '',
           '| group | recipe | channels | seeds | two-pass AP@0.5 | 3x AP@0.5 |', '|---|---|---|---|---|---|']
    for d in stats:
        seeds = ','.join(str(s) for s in d['seeds']) or '–'
        extra = len(d['all_runs']) - len(d['runs'])
        out.append(f"| {GROUP_LABEL.get(d['group'], d['group'])} | {d['recipe']} | {d['channels']} | {seeds}"
                   + (f' (+{extra} duplicate)' if extra else '')
                   + f" | {fmt_ms(d['tp_mean'], d['tp_sd'], d['tp_n'])} | {fmt_ms(d['f3_mean'], d['f3_sd'], d['f3_n'])} |")
    vs_ref, geom = paired_sets(rows)
    refs = runs_by_seed(rows, REFERENCE)
    ref_desc = ', '.join(f"seed {s} = {p['name']} ({p['machine']})" for s, (p, _) in sorted(refs.items()) if p)
    out += ['', f'## Paired seed differences vs {REFERENCE} (same seed index)', '',
            f'Each cell: two-pass AP@0.5 difference (3x difference in brackets); "–" = two-pass pending. '
            f'Reference runs: {ref_desc}. Recipes with at least 2 seeds and the same channels.', '']
    out += paired_table(vs_ref, f'recipe − {REFERENCE}')
    waiting = [f"{s['recipe']} seed {x}" for s in vs_ref for x in s['unpaired']]
    if waiting:
        out += ['', f'Waiting for the {REFERENCE} run of the same seed: ' + ', '.join(waiting) + '.']
    alts = [(s['recipe'], a) for s in vs_ref for a in s['alt']]
    if alts:
        out += ['', 'Second reference for the same seed (other runs of the reference recipe): '
                + '; '.join(f"{rec} seed {a['seed']} − {a['ref']} ({a['ref_machine']}): "
                            f"{fsig(a['ap50_2pass'])} ({fsig(a['ap50_3x'])})" for rec, a in alts) + '.']
    out += ['', f'## New minus old geometry ({GEOMETRY[0]} − {GEOMETRY[1]}, same seed)', '']
    if geom['pairs']:
        out += paired_table([geom], 'new − old')
        out += ['', 'Runs: ' + '; '.join(f"seed {p['seed']}: {p['run']} − {p['ref']}" for p in geom['pairs']) + '.']
        if geom['unpaired']:
            out.append(f"Waiting for the old-geometry run of seed(s) {geom['unpaired']}.")
    else:
        out.append('No seed has both runs yet.')
    out += ['', 'Pairing caveats: the two-stage and real-only recipes train on the same 87 real crops with the same '
            'seeded draws, so their pairs share sampling; mixed recipes draw from a different pool, so their pairing '
            'is by seed index only. Some pairs cross platforms (T4 vs A100); seed 0 of real_only_both on both '
            'platforms shows the size of that effect.', '', '## Checks', '']
    checks = notes['checks'] + [f"{r['name']} ({r['machine']}): {r['flags']}" for r in rows if r['flags']]
    copies = [f"{r['name']} ({r['machine']}): {r['copies']}" for r in rows if r['copies']]
    out += [f'- {c}' for c in checks] or ['- no flags']
    if copies:
        out += ['- Copies of runs on the other machine (counted once, as the original): ' + '; '.join(copies) + '.']
    if notes['excluded']:
        out += ['- Excluded: ' + '; '.join(notes['excluded']) + '.']
    if notes['skipped']:
        out += ['- Not in the table yet: ' + '; '.join(notes['skipped']) + '.']
    text = '\n'.join(out) + '\n'
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        fh.write(text)
    os.replace(tmp, path)
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--no-fetch', action='store_true', help='use the local mirror only')
    args = p.parse_args()
    os.makedirs(MIRROR, exist_ok=True)
    if not args.no_fetch:
        for key in MACHINES:
            fetch(key)
    rows, notes = collect()
    write_csv(rows)
    text = write_summary(read_rows(), notes)
    print(text)
    print(f'wrote {CSV_PATH} ({len(rows)} rows) and {SUMMARY_PATH}')


if __name__ == '__main__':
    main()
