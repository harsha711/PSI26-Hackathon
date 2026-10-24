"""One-screen status of the team-4 pipeline on hack04: machine load, tmux queues, synthetic sets,
validation results vs the stock baseline, and the side jobs.

usage: ssh hack04 '~/venvs/psi/bin/python -I ~/psi_work/scripts/status.py'
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

W = os.path.expanduser('~/psi_work')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'({e})'


def tail(path, n=3, pat=None):
    if not os.path.exists(path):
        return []
    lines = open(path, errors='replace').read().replace('\r', '\n').splitlines()
    if pat:
        lines = [line for line in lines if re.search(pat, line)]
    return [line[:170] for line in lines[-n:]]


def fmt(s):
    return (f"AP50 {s['all_AP50']:.3f}  AP75 {s['all_AP75']:.3f}  recall S/M/L "
            f"{s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}")


mem = dict(line.split(':', 1) for line in open('/proc/meminfo'))
print('time', time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
      '| load', ' '.join(open('/proc/loadavg').read().split()[:3]),
      '| disk-wait pressure', open('/proc/pressure/io').readline().split()[1],
      '| RAM free', int(mem['MemAvailable'].split()[0]) // 1024, 'MB')
print('gpu (MiB used, util):', sh('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'))
print('tmux psi:', sh("tmux list-windows -t psi -F '#{window_name}=#{?pane_dead,finished,running}'").replace('\n', '  '))
print('other users rsync streams:', sh("pgrep -c -f '^rsync --server --sender'") or '0')

print('\n[training queue]')
for line in tail(f'{W}/logs/q_train.log', 8, r'^===|training pairs|trained in|\] VAL|waiting for|Error|Traceback|FAILED'):
    print(' ', line)
for line in tail(os.path.expanduser('~/.cellpose/run.log'), 1, r'train_loss'):
    print('  latest epoch log:', line)

print('\n[synthetic sets]  pairs (flows cached)')
for d in sorted(glob.glob(f'{W}/data/*/')):
    man = os.path.join(d, 'manifest.jsonl')
    n = sum(1 for _ in open(man)) if os.path.exists(man) else 0
    print(f'  {os.path.basename(d.rstrip("/")):16s} {n:4d} ({len(glob.glob(d + "*_flows.npy"))})')

print('\n[validation results: callus 1+2 pooled]')
rows = [json.loads(line) for line in open(f'{W}/baseline/results.jsonl')] if os.path.exists(f'{W}/baseline/results.jsonl') else []
for f in (3, 6):
    rs = [r for r in rows if r['channels'] == 'polyt' and r['factor'] == f and r['sample'] in (1, 2)]
    if len(rs) == 2:
        print(f'  stock cellpose, PolyT {f}x       {fmt(evalkit.pooled(rs))}')
for path in sorted(glob.glob(f'{W}/runs/*/summary.json'), key=os.path.getmtime):
    s = json.load(open(path))
    for k, v in s['val'].items():
        print(f"  {s['name']:24s} {k:3s} {fmt(v)}  ({s['train_min']} min)")

print('\n[side jobs]')
for name, log, pat in [('cache warm-up', 'logs/warm_cache.log', None), ('synthetic builds', 'logs/q_synth.log', r'^==='),
                       ('difficulty probe', 'logs/probe.log', None), ('renderer v2 agent', 'logs/render2.log', None)]:
    for line in tail(f'{W}/{log}', 2, pat):
        print(f'  {name}: {line}')
