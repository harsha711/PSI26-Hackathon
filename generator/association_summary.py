"""Summarize paired association_probe.py output without reading source images."""
import argparse
import collections
import json
import statistics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input')
    a = p.parse_args()
    rows = json.load(open(a.input))['rows']
    by = collections.defaultdict(dict)
    for r in rows:
        key = (r['sample'], r['crop'], r['channel'], r['size'], r['location'])
        by[key][r['source']] = r['contrast']
    diffs = collections.defaultdict(list)
    for (sample, crop, ch, size, loc), v in by.items():
        for source in ('v3', 'v3edge'):
            if 'real' in v and source in v:
                diffs[(sample, source, ch, size, loc)].append((v['real'], v[source]))
    print('sample source channel size location n real_mean synthetic_mean synthetic_minus_real')
    for (sample, source, ch, size, loc), pairs in sorted(diffs.items()):
        real = statistics.mean(x for x, _ in pairs)
        synth = statistics.mean(y for _, y in pairs)
        print(sample, source, ch, size, loc, len(pairs),
              f'{real:.4f}', f'{synth:.4f}', f'{synth-real:+.4f}')


if __name__ == '__main__':
    main()
