"""One-shot script: inject a probe-only loader into main ipynb cell-7 + halt-before-train.
Goal: dump real filenames from rhythmroy/SEN12FLOOD so we can fix BAND_ORDER pattern in v8.
"""
import json, sys
from pathlib import Path

NB = Path(__file__).parent / "kaggle_qska_sen12flood.ipynb"

PROBE_SRC = '''# v7-probe: dump real S2/S1 filenames + JSON metadata structure, then halt.
# Goal: figure out the real filename convention so v8's loader can match.
import os, json as _json

print(f'[v7-probe] SEN12_ROOT = {SEN12_ROOT}')
if SEN12_ROOT is None:
    raise SystemExit('[v7-probe] No SEN12_ROOT — input attachment missing')

s2_meta = _json.load(open(os.path.join(SEN12_ROOT,'S2list.json')))
s1_meta = _json.load(open(os.path.join(SEN12_ROOT,'S1list.json')))
print(f'[v7-probe] S2 events = {len(s2_meta)},  S1 events = {len(s1_meta)}')
print(f'[v7-probe] S2 first 3 event keys = {list(s2_meta.keys())[:3]}')

# Inspect first 3 S2 events: structure, folder, real filenames
for ev_i, (ev, meta) in enumerate(list(s2_meta.items())[:3]):
    print(f'\\n[v7-probe] ====== S2 event {ev!r} (idx={ev_i}) ======')
    print(f'  meta top-level keys: {list(meta.keys())[:12]}')
    folder_name = meta.get('folder', ev)
    folder = os.path.join(SEN12_ROOT, folder_name)
    print(f'  meta.get(folder, ev) -> {folder_name!r}')
    print(f'  resolved folder = {folder}')
    print(f'  isdir = {os.path.isdir(folder)}')
    numkeys = [k for k in meta.keys() if k.isdigit()]
    print(f'  numeric subkeys count = {len(numkeys)} (showing first 2 entries):')
    for k in numkeys[:2]:
        v = meta[k]
        print(f'    meta[{k!r}] = {v!r}')
    if os.path.isdir(folder):
        files = sorted(os.listdir(folder))
        print(f'  files in folder ({len(files)} total, first 25):')
        for f in files[:25]:
            print(f'    {f}')
        # count extensions
        from collections import Counter
        ext_counts = Counter()
        for f in files:
            parts = f.split('.')
            ext_counts['.'+parts[-1] if len(parts)>1 else 'NOEXT'] += 1
        print(f'  extension distribution: {dict(ext_counts)}')
        # group filenames by their pattern (first 2 underscore tokens + last 2)
        patterns = Counter()
        for f in files:
            stem = f.rsplit('.', 1)[0]
            tokens = stem.split('_')
            if len(tokens) >= 3:
                key = f'{tokens[0]}_*_*_{tokens[-1]}'
            else:
                key = stem
            patterns[key] += 1
        print(f'  filename pattern groups (first 12):')
        for p, c in patterns.most_common(12):
            print(f'    {p!r:50s}  count={c}')

# Inspect first S1 event for completeness
print(f'\\n[v7-probe] ====== S1 first event ======')
ev = list(s1_meta.keys())[0]
s1ev = s1_meta[ev]
print(f'  ev = {ev!r}')
print(f'  s1_meta[{ev!r}] top keys: {list(s1ev.keys())[:8]}')
numkeys = [k for k in s1ev.keys() if k.isdigit()]
for k in numkeys[:2]:
    print(f'  s1_meta[{ev!r}][{k!r}] = {s1ev[k]!r}')

# Try matching the assumed S2 filename pattern against reality (first event only)
print(f'\\n[v7-probe] ====== assumed pattern check ======')
ev0 = list(s2_meta.keys())[0]
meta0 = s2_meta[ev0]
folder0 = os.path.join(SEN12_ROOT, meta0.get('folder', ev0))
numkeys0 = [k for k in meta0.keys() if k.isdigit()]
if numkeys0 and os.path.isdir(folder0):
    k0 = numkeys0[0]
    v0 = meta0[k0]
    date0 = v0.get('date', '?')
    BAND_ORDER = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12']
    print(f'  ev={ev0!r} date={date0!r}')
    for b in BAND_ORDER[:3]:
        guess = f'S2_{date0}_{b}.tif'
        full = os.path.join(folder0, guess)
        print(f'  ASSUMED: {guess} -> exists={os.path.exists(full)}')
    # Find any file containing that band token
    matches_b01 = [f for f in os.listdir(folder0) if 'B01' in f]
    matches_b02 = [f for f in os.listdir(folder0) if 'B02' in f]
    print(f'  files containing B01: {matches_b01[:5]}')
    print(f'  files containing B02: {matches_b02[:5]}')

raise SystemExit('[v7-probe] Halting after dump. Push v8 with corrected loader after reading this log.')
'''


def main():
    nb = json.load(open(NB, encoding='utf-8'))
    # Locate the loader cell: it has 'load_sen12flood_real' in its source
    loader_idx = None
    for i, cell in enumerate(nb['cells']):
        if cell.get('cell_type') != 'code':
            continue
        src = ''.join(cell.get('source', []))
        if 'load_sen12flood_real' in src:
            loader_idx = i
            break
    if loader_idx is None:
        print('ERROR: loader cell not found', file=sys.stderr); sys.exit(1)

    print(f'Loader cell at index {loader_idx} (current size: {len("".join(nb["cells"][loader_idx]["source"]))} chars)')
    nb['cells'][loader_idx]['source'] = PROBE_SRC.splitlines(keepends=True)
    nb['cells'][loader_idx]['outputs'] = []
    nb['cells'][loader_idx]['execution_count'] = None
    print(f'Replaced with probe ({len(PROBE_SRC)} chars)')

    json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'Wrote: {NB}')


if __name__ == '__main__':
    main()
