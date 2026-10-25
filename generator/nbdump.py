import json, sys
nb = json.load(open(sys.argv[1]))
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    print(f"\n===== [{i}] {c['cell_type'].upper()} =====")
    print(src)
    if c['cell_type'] == 'code':
        for o in c.get('outputs', []):
            t = o.get('output_type')
            if t == 'stream':
                txt = ''.join(o.get('text', []))
                print('--- stream ---'); print(txt[:3000])
            elif t in ('execute_result', 'display_data'):
                d = o.get('data', {})
                if 'text/plain' in d:
                    txt = ''.join(d['text/plain'])
                    print('--- result ---'); print(txt[:2000])
                kinds = [k for k in d if k != 'text/plain']
                if kinds: print(f'--- [{", ".join(kinds)}] ---')
            elif t == 'error':
                print('--- ERROR ---', o.get('ename'), o.get('evalue'))
