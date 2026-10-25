#!/usr/bin/env python3
"""Slide-ready figures of the VALIDATION results (callus 1+2 pooled) gathered by collect_results.py.

Reads pipeline/results_val.csv (run collect_results.py first) and writes, numbers only (no images):
  pipeline/figs/val_ap_by_recipe.png   two-pass AP@0.5 per recipe: one dot per run, a mean bar per recipe
  pipeline/figs/val_paired_diffs.png   paired seed differences vs real_only_both, and new minus old geometry
  pipeline/figs/val_size_recall.png    recall at IoU 0.5 by cell size: stock, real_only_both, cal_then_real_both

Encoding (same in all three): colour = recipe group (blue real only, orange two-stage, aqua synthetic + real mixed,
dark grey synthetic only, light grey stock); circle = trained on the Brev A100, square = VM T4; hollow = 3x single pass
where the two-pass merge is still pending.

usage: /home/harsha/Documents/psi/localwork/.venv/bin/python -I pipeline/plot_results.py
"""
import os
import statistics
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import collect_results as cr  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

FIGS = os.path.join(cr.HERE, 'figs')
# reference palette (dataviz skill): light surface, ink tokens, categorical slots 1-3 (validated all-pairs)
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
GROUP_COLOR = {'real-only': BLUE, 'two-stage': ORANGE, 'mixed': AQUA, 'synthetic-only': INK2, 'stock': MUTED}
GROUP_TITLE = {'stock': 'Stock (no fine-tuning)', 'real-only': 'Real crops only',
               'synthetic-only': 'Synthetic only (no real labels)', 'mixed': 'Synthetic + real, mixed',
               'two-stage': 'Two-stage: synthetic, then real'}
MARKER = {'Brev A100': 'o', 'VM T4': 's'}
DPI = 200

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11, 'axes.titlelocation': 'left',
    'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'grid.linestyle': '-', 'font.size': 9.5,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'text.color': INK,
})


def wrap(text, width=150):
    """Wrap each paragraph of a subtitle to fit the 11-inch figure width at 9 pt."""
    return '\n'.join(textwrap.fill(par, width) for par in text.split('\n'))


def header_in(subtitle, legend_rows):
    """Height (inches) of the title, subtitle and legend block at the top of a figure."""
    return 0.56 + 0.19 * (wrap(subtitle).count('\n') + 1) + 0.12 + 0.24 * legend_rows


def header(fig, fig_h, title, subtitle, handles, ncol):
    subtitle = wrap(subtitle)
    fig.text(0.012, 1 - 0.14 / fig_h, title, ha='left', va='top', fontsize=13, fontweight='bold', color=INK)
    fig.text(0.012, 1 - 0.50 / fig_h, subtitle, ha='left', va='top', fontsize=9, color=INK2, linespacing=1.4)
    y = 0.50 + 0.19 * (subtitle.count('\n') + 1) + 0.10
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.004, 1 - y / fig_h), ncol=ncol,
               handletextpad=0.6, columnspacing=1.8, borderaxespad=0)


def dot(ax, x, y, color, marker='o', hollow=False, alpha=1.0, size=7.5, z=4):
    ax.plot([x], [y], linestyle='none', marker=marker, markersize=size, alpha=alpha, zorder=z,
            markerfacecolor=SURFACE if hollow else color, markeredgecolor=color if hollow else SURFACE,
            markeredgewidth=1.6 if hollow else 1.1)


def spread(k, half=0.24):
    """Vertical offsets inside a row so close values stay visible (the offset carries no meaning)."""
    return [0.0] if k == 1 else [-half + 2 * half * i / (k - 1) for i in range(k)]


def plotted(r):
    """Value drawn for a run: two-pass AP@0.5, or 3x AP@0.5 while the two-pass merge is pending."""
    v2 = cr.num(r['ap50_2pass'])
    return (v2, False) if v2 is not None else (cr.num(r['ap50_3x']), True)


def nice_limits(values, step=0.05, pad=0.015):
    lo, hi = min(values) - pad, max(values) + pad
    return step * int(lo / step - (lo < 0)), step * (int(hi / step) + 1)


# ------------------------------------------------------------------------------------------------- figure a
def fig_ap_by_recipe(rows, path):
    stats = cr.recipe_stats(rows)
    items, last = [], None
    for d in stats:
        if d['group'] != last:
            items.append(('header', d['group']))
            last = d['group']
        items.append(('recipe', d))
    n = len(items)
    subtitle = ('Two-pass inference (3x + 6x merge, best area threshold per run, chosen on validation). '
                'One dot per run (seed); colour = recipe group.')
    top_in, bottom_in = header_in(subtitle, 2) + 0.30, 0.85
    fig_h = 0.30 * (n + 0.6) + top_in + bottom_in
    fig, ax = plt.subplots(figsize=(11, fig_h))
    fig.subplots_adjust(left=0.26, right=0.88, top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    lab = blended_transform_factory(ax.transAxes, ax.transData)
    yt, yl, allx = [], [], []
    has_fb = has_dup = False
    for y, (kind, p) in enumerate(items):
        if kind == 'header':
            ax.annotate(GROUP_TITLE.get(p, p), xy=(0, y + 0.08), xycoords=lab, xytext=(-(0.26 - 0.012) * 11 * 72, 0),
                        textcoords='offset points', ha='left', va='center', fontsize=9.5, fontweight='bold', color=INK)
            if y:
                ax.axhline(y - 0.5, color=GRID, lw=0.8, zorder=0)
            continue
        d = p
        color = GROUP_COLOR.get(d['group'], INK2)
        runs = sorted(d['all_runs'], key=lambda r: (r['seed_int'] if r['seed_int'] is not None else -1, r['machine']))
        for r, off in zip(runs, spread(len(runs))):
            v, fb = plotted(r)
            counted = r['in_recipe_mean'] == 'yes'
            dot(ax, v, y + off, color, MARKER.get(r['machine'], 'o'), hollow=fb, alpha=1 if counted else 0.35)
            allx.append(v)
            has_fb |= fb
            has_dup |= not counted
        fb_in_mean = any(plotted(r)[1] for r in d['runs'])
        m = d['plot_mean']
        ax.plot([m, m], [y - 0.36, y + 0.36], color=INK, lw=2.2, solid_capstyle='butt', zorder=3)
        k = len(d['runs'])
        ax.text(1.012, y, f'{m:.3f}' + ('*' if fb_in_mean else '') + (f'   {k} seeds' if k > 1 else ''),
                transform=lab, ha='left', va='center', fontsize=9, color=INK2)
        yt.append(y)
        yl.append(d['recipe'])
    ref = next((d for d in stats if d['recipe'] == cr.REFERENCE), None)
    if ref:
        ax.axvline(ref['plot_mean'], color=BLUE, lw=1.0, alpha=0.75, zorder=1)
        ax.text(ref['plot_mean'], -0.95, f"{cr.REFERENCE} mean {ref['plot_mean']:.3f}", ha='center', va='bottom',
                fontsize=8.5, color=INK2)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=9.5)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(n - 0.5, -1.1)
    lo, hi = nice_limits(allx)
    ax.set_xlim(lo, hi)
    ax.set_xticks([round(lo + 0.05 * i, 2) for i in range(int(round((hi - lo) / 0.05)) + 1)])
    ax.grid(axis='x', zorder=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('AP@0.5 on validation (callus 1 + 2 pooled); TP / (TP + FP + FN)')
    handles = [Line2D([], [], ls='none', marker='o', ms=7.5, mfc=INK2, mec=SURFACE, label='run on the Brev A100'),
               Line2D([], [], ls='none', marker='s', ms=7.5, mfc=INK2, mec=SURFACE, label='run on the VM T4'),
               Line2D([], [], color=INK, lw=2.2, label='mean over seeds (value at right)')]
    if has_fb:
        handles.append(Line2D([], [], ls='none', marker='o', ms=7.5, mfc=SURFACE, mec=INK2, mew=1.6,
                              label='3x single pass (two-pass pending; * in mean)'))
    if has_dup:
        handles.append(Line2D([], [], ls='none', marker='s', ms=7.5, mfc=INK2, mec=SURFACE, alpha=0.35,
                              label='second run of a seed (not in the mean)'))
    header(fig, fig_h, 'Validation AP@0.5 by training recipe', subtitle, handles, 3)
    fig.text(0.012, 0.14 / fig_h, 'Fine-tuned runs: Cellpose-SAM, 30 epochs x 100 images at 3x, real crops of DEV '
             '9, 3, 4, unless the name says otherwise: _both = PolyT + DAPI input; _e60 = 60 epochs; _5smp = adds '
             'spares 6, 10;\n_rf25 = 25% real; _rf80m = 80% real with matched real draws. Validation callus 1 + 2 only; '
             'test samples untouched.', fontsize=7.5, color=MUTED, ha='left', va='bottom', linespacing=1.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- figure b
def diff_rows(rows):
    vs_ref, geom = cr.paired_sets(rows)
    groups = {r['recipe']: r['group'] for r in rows}

    def mean_of(s):
        xs = [(p['ap50_2pass'] if p['ap50_2pass'] is not None else p['ap50_3x']) for p in s['pairs']]
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else 0

    panel1 = [(s['recipe'], GROUP_COLOR.get(groups.get(s['recipe']), INK2), s) for s in
              sorted(vs_ref, key=mean_of, reverse=True)]
    panel2 = ([(f'{cr.GEOMETRY[0]}\nminus {cr.GEOMETRY[1]}', GROUP_COLOR['mixed'], geom)] if geom['pairs'] else [])
    return panel1, panel2


def fig_paired(rows, path):
    panel1, panel2 = diff_rows(rows)
    if not panel1 and not panel2:
        print('no paired comparison available yet; skipped', path)
        return
    vals = [0.0]
    for _, _, s in panel1 + panel2:
        for p in s['pairs'] + s['alt']:
            vals += [x for x in (p['ap50_2pass'], p['ap50_3x']) if x is not None]
    lo, hi = min(vals) - 0.012, max(vals) + 0.012
    heights = [len(panel1) + 0.9] + ([len(panel2) + 1.6] if panel2 else [])
    refs = [p for _, (p, _) in sorted(cr.runs_by_seed(rows, cr.REFERENCE).items()) if p]
    machines = sorted({p['machine'] for p in refs})
    ref_desc = ', '.join(f"s{p['seed']} {p['name']}" + ('' if len(machines) == 1 else f" ({p['machine']})")
                         for p in refs) + (f' ({machines[0]})' if len(machines) == 1 else '')
    subtitle = (f'Two-pass AP@0.5, recipe minus reference with the same seed index. Reference runs: {ref_desc}. '
                'Two-stage and real-only runs share the same 87 real crops and seeded draws; mixed runs pair by '
                'seed index only. Some pairs cross platforms (T4 vs A100).')
    top_in, bottom_in = header_in(subtitle, 2) + 0.32, 0.85
    fig_h = 0.62 * sum(heights) + 0.45 + top_in + bottom_in
    fig, axes = plt.subplots(len(heights), 1, figsize=(11, fig_h), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=heights, hspace=0.45))
    fig.subplots_adjust(left=0.25, right=0.82, top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    has_fb = has_alt = False
    panels = [(axes[0][0], panel1, f'Recipe minus {cr.REFERENCE}, same seed (colour = recipe group)')]
    if panel2:
        panels.append((axes[1][0], panel2, 'New minus old tissue geometry (same renderer v3, 50% real), same seed'))
    for ax, items, title in panels:
        lab = blended_transform_factory(ax.transAxes, ax.transData)
        for y, (label, color, s) in enumerate(items):
            pts = [(p, False) for p in s['pairs']] + [(a, True) for a in s['alt']]
            pts.sort(key=lambda t: (t[0]['seed'], t[1]))
            xs = []
            for (p, alt), off in zip(pts, spread(len(pts), 0.28)):
                v, fb = (p['ap50_2pass'], False) if p['ap50_2pass'] is not None else (p['ap50_3x'], True)
                if v is None:
                    continue
                dot(ax, v, y + off, color, 's' if alt else 'o', hollow=fb)
                ax.annotate(f"s{p['seed']}" + (' vs VM' if alt else ''), xy=(v, y + off), xytext=(-7 if alt else 7, 0),
                            textcoords='offset points', va='center', ha='right' if alt else 'left', fontsize=7.5,
                            color=INK2)
                has_fb |= fb
                has_alt |= alt
                if not alt:
                    xs.append((v, fb))
            if xs:
                m = statistics.mean(v for v, _ in xs)
                ax.plot([m, m], [y - 0.4, y + 0.4], color=INK, lw=2.2, solid_capstyle='butt', zorder=3)
                ax.text(1.012, y, f'mean {m:+.3f}' + ('*' if any(fb for _, fb in xs) else '')
                        + f'\n{sum(v > 0 for v, _ in xs)}/{len(xs)} seeds > 0', transform=lab, ha='left',
                        va='center', fontsize=8.5, color=INK2, linespacing=1.3)
        ax.axvline(0, color=INK2, lw=1.0, zorder=1)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([label for label, _, _ in items], fontsize=9.5)
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(items) - 0.5, -0.6)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', zorder=0)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)
    axes[-1][0].set_xlim(lo, hi)
    axes[-1][0].set_xlabel('Difference in AP@0.5 on validation (two-pass); right of 0 = better than the reference')
    handles = [Line2D([], [], ls='none', marker='o', ms=7.5, mfc=INK2, mec=SURFACE,
                      label=f'vs the seed-matched {cr.REFERENCE} (A100); in the mean'),
               Line2D([], [], color=INK, lw=2.2, label='mean over seeds')]
    if has_alt:
        handles.insert(1, Line2D([], [], ls='none', marker='s', ms=7.5, mfc=INK2, mec=SURFACE,
                                 label=f'seed 0 vs the VM T4 {cr.REFERENCE} (second reference)'))
    if has_fb:
        handles.append(Line2D([], [], ls='none', marker='o', ms=7.5, mfc=SURFACE, mec=INK2, mew=1.6,
                              label='3x difference (two-pass pending; * in mean)'))
    header(fig, fig_h, 'Paired seed differences in validation AP@0.5', subtitle, handles, 2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- figure c
def fig_size_recall(rows, path):
    stats = {d['recipe']: d for d in cr.recipe_stats(rows)}
    models = [(r, c) for r, c in (('stock_polyt+dapi', MUTED), (cr.REFERENCE, BLUE), ('cal_then_real_both', ORANGE))
              if r in stats]
    bins = [('small', 'small\n< 5k px²'), ('medium', 'medium\n5k–100k px²'), ('large', 'large\n> 100k px²')]
    modes = [('3x', '3x single pass'), ('2pass', 'Two-pass 3x + 6x')]
    subtitle = ('Recall = share of ground-truth cells matched at IoU ≥ 0.5; size = ground-truth area at native '
                'resolution. Two-pass uses each run\'s own best threshold (chosen on validation).')
    top_in = header_in(subtitle, 1) + 0.32
    fig_h = top_in + 3.5 + 0.72
    fig, axes = plt.subplots(1, 2, figsize=(11, fig_h), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=1 - top_in / fig_h, bottom=0.72 / fig_h, wspace=0.08)
    width = 0.26
    for ax, (suffix, title) in zip(axes, modes):
        for j, (recipe, color) in enumerate(models):
            runs = stats[recipe]['runs']
            for i, (b, _) in enumerate(bins):
                vals = [cr.num(r[f'recall50_{b}_{suffix}']) for r in runs]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                x, m = i + (j - (len(models) - 1) / 2) * width, statistics.mean(vals)
                ax.bar(x, m, width=width, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=2)
                if len(vals) > 1:
                    ax.plot([x] * len(vals), vals, ls='none', marker='o', ms=4.2, mfc=INK, mec=SURFACE, mew=0.8,
                            zorder=4)
                ax.text(x, max(vals + [m]) + 0.018, f'{m:.2f}', ha='center', va='bottom', fontsize=8, color=INK2)
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([t for _, t in bins])
        ax.tick_params(axis='x', length=0)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis='y', zorder=0)
        ax.set_title(title, fontsize=10, pad=6)
    axes[0].set_ylabel('Recall at IoU 0.5 (validation, callus 1 + 2)')
    names = {'stock_polyt+dapi': 'Stock Cellpose-SAM, PolyT+DAPI'}
    handles = []
    for recipe, color in models:
        k = len(stats[recipe]['runs'])
        handles.append(Patch(facecolor=color, edgecolor=SURFACE,
                             label=names.get(recipe, recipe) + (f' (mean of {k} seeds)' if k > 1 else '')))
    handles.append(Line2D([], [], ls='none', marker='o', ms=5, mfc=INK, mec=SURFACE, label='individual seeds'))
    header(fig, fig_h, 'Recall by cell size: stock vs real-only vs two-stage', subtitle, handles, 4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    if not os.path.exists(cr.CSV_PATH):
        sys.exit(f'{cr.CSV_PATH} not found: run collect_results.py first')
    rows = cr.read_rows()
    os.makedirs(FIGS, exist_ok=True)
    for name, fn in (('val_ap_by_recipe.png', fig_ap_by_recipe), ('val_paired_diffs.png', fig_paired),
                     ('val_size_recall.png', fig_size_recall)):
        path = os.path.join(FIGS, name)
        fn(rows, path)
        if os.path.exists(path):
            print('wrote', path)


if __name__ == '__main__':
    main()
