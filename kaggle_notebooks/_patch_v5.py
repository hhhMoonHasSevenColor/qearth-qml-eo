"""Patch kaggle_qska_sen12flood.ipynb -> v5: nested-path discovery + JSON dump + halt-before-train.

Goal of v5: ONE-SHOT discovery run on Kaggle to learn the real SEN12-FLOOD layout
(335 event subdirs under /kaggle/input/datasets/rhythmroy/.../SEN12FLOOD/, plus
S1list.json / S2list.json metadata files). Halts before training so the next
push (v6) can write the correct loader + label rule (B.2).
"""
import json
from pathlib import Path

NB_PATH = Path(__file__).parent / 'kaggle_qska_sen12flood.ipynb'

CELL3_NEW = r'''import os, json as _json, time, glob, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score, confusion_matrix

# Smart device selection (T4 sm_75 OK, P100 sm_60 forces CPU on Kaggle's sm_70+ torch).
device = torch.device('cpu')
gpu_name = 'cpu (no GPU)'
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    cap = cap_major * 10 + cap_minor
    if cap >= 70:
        device = torch.device('cuda')
        print(f'GPU compatible: {gpu_name} (sm_{cap}) -> using CUDA')
    else:
        print(f'WARNING: {gpu_name} has sm_{cap}, but Kaggle torch needs sm_70+; falling back to CPU')
print(f'Device: {device}, GPU: {gpu_name}')

# === DEEP probe of /kaggle/input — find SEN12FLOOD wherever it is nested ===
def deep_list(root, max_depth=4, max_entries_per_dir=15):
    if not os.path.exists(root):
        print(f'  {root} does NOT exist')
        return
    for d_path, dirs, files in os.walk(root):
        depth = d_path[len(root):].count(os.sep)
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = '  ' * (depth + 1)
        rel = os.path.relpath(d_path, root) if d_path != root else '.'
        n_files = len(files)
        n_dirs = len(dirs)
        print(f'{indent}{rel}/  ({n_dirs} subdirs, {n_files} files)')
        files_sorted = sorted(files, key=lambda f: (0 if f.lower().endswith(('.csv', '.json', '.txt', '.md')) else 1, f))
        for f in files_sorted[:max_entries_per_dir]:
            print(f'{indent}  {f}')
        if n_files > max_entries_per_dir:
            print(f'{indent}  ... ({n_files - max_entries_per_dir} more files)')
        if depth == max_depth and n_dirs > 0:
            print(f'{indent}  [{n_dirs} subdirs not expanded]')

print('\n--- /kaggle/input contents (deep listing, depth=4) ---')
if os.path.exists('/kaggle/input'):
    for entry in sorted(os.listdir('/kaggle/input')):
        sub = os.path.join('/kaggle/input', entry)
        if os.path.isdir(sub):
            print(f'\n>>> {entry}')
            deep_list(sub, max_depth=4, max_entries_per_dir=8)
else:
    print('  /kaggle/input does not exist (running locally?)')

# === Locate the SEN12FLOOD root anywhere under /kaggle/input ===
SEN12_ROOT = None
for d_path, dirs, files in os.walk('/kaggle/input', topdown=True):
    # Heuristic: a dir that contains S1list.json + S2list.json IS the root
    if 'S1list.json' in files and 'S2list.json' in files:
        SEN12_ROOT = d_path
        print(f'\n[ROOT-FOUND] SEN12FLOOD root = {d_path}')
        break
    # Or: a dir literally named SEN12FLOOD (any case)
    for d in dirs:
        if d.upper() == 'SEN12FLOOD':
            cand = os.path.join(d_path, d)
            print(f'\n[ROOT-CAND-BY-NAME] {cand}')
            try:
                cand_files = os.listdir(cand)
                if 'S1list.json' in cand_files and 'S2list.json' in cand_files:
                    SEN12_ROOT = cand
                    print(f'[ROOT-FOUND-VIA-NAME] {cand}')
                    break
            except Exception as e:
                print(f'  could not enter: {e}')
    if SEN12_ROOT:
        break

# === Dump JSON metadata heads + 2 sample event subdirs (= the input we need to write B.2 label rule) ===
if SEN12_ROOT:
    for jname in ('S1list.json', 'S2list.json'):
        jpath = os.path.join(SEN12_ROOT, jname)
        if os.path.exists(jpath):
            try:
                with open(jpath) as f:
                    raw = f.read()
                size_kb = len(raw) / 1024
                print(f'\n--- HEAD of {jname} ({size_kb:.1f} KB total) ---')
                # Try to parse; if it's a list/dict, show first 3 entries
                try:
                    obj = _json.loads(raw)
                    if isinstance(obj, dict):
                        print(f'top-level: dict with {len(obj)} keys; first 3 keys: {list(obj.keys())[:3]}')
                        for k in list(obj.keys())[:3]:
                            v = obj[k]
                            print(f'  {k!r}: {repr(v)[:300]}')
                    elif isinstance(obj, list):
                        print(f'top-level: list of length {len(obj)}; first 3 items:')
                        for item in obj[:3]:
                            print(f'  {repr(item)[:300]}')
                    else:
                        print(f'top-level: {type(obj).__name__}, head: {repr(obj)[:500]}')
                except _json.JSONDecodeError:
                    print('  (not valid JSON; raw head):')
                    print('  ' + raw[:800].replace('\n', '\n  '))
            except Exception as e:
                print(f'  failed to read {jname}: {e}')
    # Sample 2 event subdirs at increasing depth
    sub_entries = sorted([e for e in os.listdir(SEN12_ROOT) if os.path.isdir(os.path.join(SEN12_ROOT, e))])
    print(f'\n--- {len(sub_entries)} subdirs under {SEN12_ROOT} ---')
    for evt_name in sub_entries[:2]:
        evt_path = os.path.join(SEN12_ROOT, evt_name)
        print(f'\n  >>> sample subdir: {evt_name}')
        for d_path, dirs, files in os.walk(evt_path):
            depth = d_path[len(evt_path):].count(os.sep)
            if depth > 3:
                dirs[:] = []
                continue
            rel = os.path.relpath(d_path, evt_path)
            print(f'    {rel}/  ({len(dirs)} subdirs, {len(files)} files)')
            for f in sorted(files)[:6]:
                print(f'      {f}')
            if len(files) > 6:
                print(f'      ... ({len(files) - 6} more)')
else:
    print('\n[ROOT-NOT-FOUND] No SEN12FLOOD root located (no dir with S1list.json + S2list.json).')

# === HALT-BEFORE-TRAINING for discovery-only runs ===
# v5 is a discovery push: stop here so we can read the dumps and write the right loader.
# Subsequent versions will set RAISE_AFTER_DISCOVERY=False (or remove this block).
RAISE_AFTER_DISCOVERY = True
if RAISE_AFTER_DISCOVERY:
    raise SystemExit('[DISCOVERY-ONLY-RUN] Halting after probe. '
                     'Inspect the dump above, then push v6 with the real loader.')
'''


with open(NB_PATH, encoding='utf-8') as f:
    nb = json.load(f)

# Only patch cell 3. Cells 5/6/13 already have v4 fail-fast/group-split scaffolding;
# they are downstream of the SystemExit so they won't execute on v5.
def src_to_lines(src):
    return src.splitlines(keepends=True)

if nb['cells'][3]['cell_type'] != 'code':
    raise SystemExit('cell 3 is not code — refusing to patch')
nb['cells'][3]['source'] = src_to_lines(CELL3_NEW)
nb['cells'][3]['outputs'] = []
nb['cells'][3]['execution_count'] = None

# Strip outputs from all cells
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = []
        c['execution_count'] = None

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f'Patched cell 3 in {NB_PATH} for v5 (discovery-only).')
