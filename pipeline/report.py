"""Write ~/psi_work/STATUS.md: machine/queue status, the validation results table (stock Cellpose vs every
finished experiment, single pass and two-pass), headline comparisons, and figs/results_val.png.
Validation samples only (callus 1+2); never reads test results.

usage: ~/venvs/psi/bin/python -I scripts/report.py   (autopilot.sh runs it every 10 min)
"""
import glob
import json
import os
import subprocess
import sys
import time

W = os.path.expanduser('~/psi_work')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

rows = []  # (experiment, inference, pooled stats)
base = [json.loads(line) for line in open(f'{W}/baseline/results.jsonl')]
for ch in ('polyt', 'polyt+dapi'):
    for f in (3, 6):
        rs = [r for r in base if r['channels'] == ch and r['factor'] == f and r['sample'] in (1, 2)]
        if len(rs) == 2:
            rows.append((f'stock ({ch})', f'{f}x', evalkit.pooled(rs)))
    mp = f'{W}/baseline/merge_val_{ch}.json'
    if os.path.exists(mp):
        ms = [m for m in json.load(open(mp))['pooled'] if m['mode'] == 'merge' and m['fine'] == 3 and m['coarse'] == 6]
        if ms:
            b = max(ms, key=lambda m: m['all_AP50'])
            rows.append((f'stock ({ch})', f"two-pass 3x+6x >={b['area_thr'] // 1000}k", b))
for sp in sorted(glob.glob(f'{W}/runs/*/summary.json'), key=os.path.getmtime):
    s = json.load(open(sp))
    for k, v in s['val'].items():
        rows.append((s['name'], k[1:] + 'x', v))
    mp = os.path.join(os.path.dirname(sp), 'merge_val.json')
    if os.path.exists(mp):
        ms = [m for m in json.load(open(mp))['pooled'] if m['mode'] == 'merge']
        if ms:
            b = max(ms, key=lambda m: m['all_AP50'])
            rows.append((s['name'], f"two-pass 3x+6x >={b['area_thr'] // 1000}k", b))


def get(name, how):
    return next((s for n, h, s in rows if n == name and h.startswith(how)), None)


now = time.time()
out = [f"# Team 4 pipeline status (auto-generated)",
       f"_Updated {time.strftime('%a %H:%M', time.gmtime(now - 4 * 3600))} EDT ({time.strftime('%H:%M', time.gmtime(now))} UTC) "
       f"by scripts/report.py every 10 min. Validation = callus 1+2; test is untouched._", '',
       '## Validation results', '',
       '| experiment | inference | AP@0.5 | AP@0.75 | recall small | recall medium | recall large |',
       '|---|---|---|---|---|---|---|']
for n, h, s in rows:
    out.append(f"| {n} | {h} | {s['all_AP50']:.3f} | {s['all_AP75']:.3f} | {s['small_recall50']:.2f} | "
               f"{s['medium_recall50']:.2f} | {s['large_recall50']:.2f} |")
out += ['', '## Headline comparisons (3x single pass; then best two-pass)', '']
for label, a, b in [('synthetic + real vs real only', 'synth_plus_real_polyt', 'real_only_polyt'),
                    ('realistic vs naive renderer (each + real)', 'synth_plus_real_polyt', 'naive_plus_real_polyt'),
                    ('synthetic only vs stock', 'synth_only_polyt', 'stock (polyt)'),
                    ('real only vs stock', 'real_only_polyt', 'stock (polyt)'),
                    ('two-channel: synthetic v2b + real vs real only', 'synth_v2b_plus_real_both', 'real_only_both')]:
    for how in ('3x', 'two-pass'):
        sa, sb = get(a, how), get(b, how)
        if sa and sb:
            out.append(f"- {label} [{how}]: AP@0.5 {sa['all_AP50']:.3f} vs {sb['all_AP50']:.3f} "
                       f"({sa['all_AP50'] - sb['all_AP50']:+.3f}); small recall {sa['small_recall50']:.2f} vs "
                       f"{sb['small_recall50']:.2f}; large recall {sa['large_recall50']:.2f} vs {sb['large_recall50']:.2f}")
if out[-1] == '':
    out.append('- (waiting for experiments to finish)')
st = subprocess.run([sys.executable, '-I', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'status.py')],
                    capture_output=True, text=True, timeout=120).stdout
out += ['', '## Machine and queue', '', '```', st.rstrip(), '```', '']
tmp = f'{W}/STATUS.md.tmp'
with open(tmp, 'w') as fh:
    fh.write('\n'.join(out))
os.replace(tmp, f'{W}/STATUS.md')

try:  # bar chart of AP@0.5 per experiment (best single pass and best two-pass)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(n for n, _, _ in rows))
    single = [max((s['all_AP50'] for n2, h, s in rows if n2 == n and not h.startswith('two')), default=0) for n in names]
    two = [max((s['all_AP50'] for n2, h, s in rows if n2 == n and h.startswith('two')), default=0) for n in names]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names)), 4))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], single, 0.4, label='best single pass')
    ax.bar([i + 0.2 for i in x], two, 0.4, label='two-pass 3x+6x')
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('AP@0.5 (validation callus 1+2)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(f'{W}/figs', exist_ok=True)
    fig.savefig(f'{W}/figs/results_val.png', dpi=120)
except ImportError:
    pass
